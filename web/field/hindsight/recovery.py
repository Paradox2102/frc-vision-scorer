"""Offline, two-sided estimates inside selected paths. Never alter measured rows."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from math import dist, isfinite


@dataclass(frozen=True)
class RecoveryConfig:
    max_gap_s: float = 0.8  # inclusive endpoint-to-endpoint duration
    max_speed_mps: float = 6.0
    min_spacing_m: float = 0.60
    name_clearance_m: float = 1.35
    motion_slack_m: float = 0.65
    max_robots: int = 6
    allow_static_names: bool = False


def boundaries(meta, updates):
    """Hard cuts include both calibration changes and holes in processing."""
    frames = [r for r in updates if not r["early"]]
    ranges = meta["summary"]["processing_ranges"]
    segments = meta["summary"].get("output_center_push", {}).get("segments", [])
    cuts = set()
    if len(frames) != len({r["frame"] for r in frames}):
        raise ValueError("duplicate update")
    for a, b in pairwise(frames):
        left, right = a["frame"], b["frame"]
        if (
            right - left != meta["skip"]
            or a["epochs"] != b["epochs"]
            or not any(lo <= left < right <= hi for lo, hi in ranges)
            or (
                segments
                and not any(
                    s["from_frame"] <= left < right <= s["until_frame"]
                    for s in segments
                )
            )
        ):
            cuts.add(right)
    return cuts


def estimate(frames, fps, cuts, cfg=RecoveryConfig()):
    """Return sparse additions. No forward coasts, final votes or truth enter here.

    Both endpoints have to belong to the same solved path. If two proposals
    compete for the same space, withhold both. Never recursively bridge a gap.
    """
    if not isfinite(fps) or fps <= 0 or not frames:
        raise ValueError("missing timeline")
    paths = defaultdict(list)
    times = []
    for i, f in enumerate(frames):
        t = f["frame_num"]
        if not isfinite(t) or (times and t <= times[-1]):
            raise ValueError("non-monotone time")
        times.append(t)
        for r in f["robots"]:
            key = r["slot"]
            if not key or not r.get("obs") or r.get("estimated") is not None:
                raise ValueError("expected measurements")
            if paths[key] and paths[key][-1][0] == i:
                raise ValueError("duplicate path at update")
            xy = r["field_pos"]
            if xy is None or len(xy) != 2 or not all(map(isfinite, xy)):
                raise ValueError("invalid position")
            paths[key].append((i, r))

    proposed = defaultdict(list)
    stats = Counter()
    for path in sorted(paths):
        series = paths[path]
        for j, ((lo, a), (hi, b)) in enumerate(pairwise(series)):
            if hi == lo + 1:
                continue
            dt = (times[hi] - times[lo]) / fps
            stats["gap_updates"] += hi - lo - 1
            if dt > cfg.max_gap_s or any(t in cuts for t in times[lo + 1 : hi + 1]):
                stats["boundary_or_duration"] += hi - lo - 1
                continue
            start, end = a["field_pos"], b["field_pos"]
            if dist(start, end) > cfg.max_speed_mps * dt:
                stats["speed"] += hi - lo - 1
                continue
            ta, tb = a.get("team_number"), b.get("team_number")
            team = ta if ta and ta == tb else None
            # Check the local velocity on either side independently. Both flanks
            # must be original measurements, never a previous estimate.
            flanks = []
            for n, idx, anchor in ((j - 1, lo, start), (j + 2, hi, end)):
                if 0 <= n < len(series):
                    k, other = series[n]
                    if (
                        abs(times[k] - times[idx]) / fps <= cfg.max_gap_s
                        and other.get("team_number") == team
                        and team
                        and not any(
                            t in cuts for t in times[min(idx, k) + 1 : max(idx, k) + 1]
                        )
                    ):
                        flanks.append((k, idx, anchor, other))
            for i in range(lo + 1, hi):
                u = (times[i] - times[lo]) / (times[hi] - times[lo])
                pos = [(1 - u) * x + u * y for x, y in zip(start, end)]
                errors = []
                for k, idx, anchor, other in flanks:
                    ratio = (times[i] - times[idx]) / (times[idx] - times[k])
                    prediction = [
                        x + ratio * (x - y) for x, y in zip(anchor, other["field_pos"])
                    ]
                    errors.append(dist(pos, prediction))
                proposed[i].append(
                    {
                        "flanks": [r["obs"] for *_, r in flanks],
                        "motion_errors_m": errors,
                        "static_support": len(flanks) == 2
                        and start == end
                        and all(other["field_pos"] == start for *_, other in flanks),
                        "slot": path,
                        "estimated": pos,
                        "support": [a["obs"], b["obs"]],
                        "bounds": [times[lo], times[hi]],
                        "n_missing": hi - lo - 1,
                        "agreement": team,
                    }
                )

    def clearance(i, row):
        others = frames[i]["robots"] + proposed.get(i, [])
        return min(
            (
                dist(row["estimated"], r.get("field_pos") or r["estimated"])
                for r in others
                if r["slot"] != row["slot"]
            ),
            default=float("inf"),
        )

    additions = []
    for i, rows in sorted(proposed.items()):
        current = frames[i]["robots"]
        votes = Counter(r["agreement"] for r in rows)
        named = {r.get("team_number") for r in current}
        valid = [r for r in rows if clearance(i, r) >= cfg.min_spacing_m]
        stats["overlap"] += len(rows) - len(valid)
        if len(valid) + len(current) > cfg.max_robots:
            stats["capacity"] += len(valid)
            continue
        for r in valid:
            team = r["agreement"]
            if not team or votes[team] != 1 or team in named:
                r["agreement"] = None
                reason = "no_unique_agreement"
            elif clearance(i, r) < cfg.name_clearance_m:
                reason = "near_robot"
            elif len(r["flanks"]) != 2:
                reason = "missing_flank"
            elif r["static_support"] and not cfg.allow_static_names:
                # Four identical points can be one stuck mask. Preserve the
                # position estimate, but there is no motion to corroborate a name.
                reason = "static_support"
            elif max(r["motion_errors_m"]) > cfg.motion_slack_m:
                reason = "motion_conflict"
            else:
                reason = "clear"
            stats[reason] += 1
            additions.append(
                dict(
                    r,
                    frame=times[i],
                    reason=reason,
                    team_number=team if reason == "clear" else None,
                )
            )
    return additions, stats


def overlay(arm, additions, *, policy="guarded", single=False):
    """Scoring view only. Record the estimate separately, with no fabricated observation ID."""
    if policy not in {"anonymous", "agreement", "clearance", "guarded"}:
        raise ValueError("invalid name policy")
    by_time = defaultdict(list)
    for r in additions:
        if single and r["n_missing"] != 1:
            continue
        team = None
        if policy == "guarded":
            team = r["team_number"]
        elif policy == "agreement" or (
            policy == "clearance" and r["reason"] != "near_robot"
        ):
            team = r["agreement"]
        by_time[r["frame"]].append(
            {
                "slot": r["slot"],
                "obs": None,
                "observed": None,
                "state": "estimated",
                "estimated": r["estimated"],
                "field_pos": r["estimated"],
                "team_number": team,
                "support": r["support"],
            }
        )
    result = []
    for f in arm["frames"]:
        added = by_time.pop(f["frame_num"], [])
        result.append(dict(f, robots=f["robots"] + added))
    if by_time:
        raise ValueError("estimate outside timeline")
    return dict(arm, frames=result)
