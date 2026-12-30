"""Detached multi-view evidence on the source clock. No evaluation labels or slot votes."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, pairwise
from math import dist, isfinite, ulp

from web.field.season import season_for_layout

from . import capture
from .recovery import boundaries


@dataclass(frozen=True)
class Policy:
    known_only: bool = False
    main_only: bool = False
    past_only: bool = False
    infer_last: bool = False
    spread: bool = True
    recover: bool = False
    bridge: bool = False
    suppress: bool = False


def same_fps(a, b):
    """Reconstructing source fps from tracker fps × stride can round by one ULP."""
    return (
        type(a) in (float, int)
        and type(b) in (float, int)
        and isfinite(a)
        and isfinite(b)
        and a > 0
        and b > 0
        and abs(a - b) <= max(ulp(a), ulp(b))
    )


def projection(meta, bundle, packet, cameras):
    """Verify fixed-camera captures. Each bumper box is local to its camera panel."""
    epochs = {v: capture.sha(capture.encode(c.to_json())) for v, c in cameras.items()}
    if any(u["epochs"] != epochs for u in bundle["update"] if not u["early"]):
        raise ValueError("camera epochs differ")
    return project_frames(meta, bundle["delivered"][0], packet, cameras)


def project_frames(meta, delivered, packet, cameras):
    """Project after the caller verifies the capture epochs or archive versions."""
    if any(list(c.crop_region) != packet["views"].get(v) for v, c in cameras.items()):
        raise ValueError("changed panel layout")
    if (
        packet["video"] != meta["video_sha256"]
        or set(cameras) != set(packet["views"])
        or not same_fps(packet["fps"], meta["fps"])
        or packet["step"] != meta["skip"]
        or packet["version"] != 1
        or {
            k: sorted(str(t) for t, a in meta["roster"].items() if a == k)
            for k in ("red", "blue")
        }
        != packet["roster"]
    ):
        raise ValueError("panel inputs differ")
    frames = {f["frame_num"] for f in delivered}
    grid = packet.get("sampled_frames")
    if grid is not None and grid != sorted(frames):
        raise ValueError("panel scan does not match the tracker frames")
    if not frames or max(frames) >= packet["frames"]:
        raise ValueError("incomplete video")
    out = defaultdict(list)
    for i, r in enumerate(packet["reads"]):
        t = r["frame"]
        if (
            type(t) is not int
            or not 0 <= t < packet["frames"]
            or (t not in frames if grid is not None else t % packet["step"])
            or r["view"] not in cameras
            or not 0 <= r["confidence"] <= 1
            or not 0 <= r["p"] <= 1
        ):
            raise ValueError("invalid panel observation")
        if t not in frames:
            continue
        view = r["view"]
        row = project_read(
            r,
            i,
            cameras[view],
            packet["views"][view][2:],
            meta["roster"],
            on_grid=grid is not None,
        )
        if row is not None:
            out[t].append(row)
    return out


def project_read(r, i, camera, size, roster, *, on_grid=True):
    """Project panel-local boxes with the pose active on the sampled frame."""
    x, y, X, Y = r["box"]
    width, height = size
    if not (0 <= x < X <= width and 0 <= y < Y <= height):
        raise ValueError("invalid panel bounds")
    # Use the bumper midpoint, or a point near the base of a full robot.
    body = r.get("body", False)
    if body and (not on_grid or r["team"] or r["color"] != "unknown"):
        raise ValueError("Expected anonymous body from a coverage scan")
    py = y + 0.9 * (Y - y) if body else (y + Y) * 0.5
    xy = camera.image_to_field(((x + X) * 0.5, py), z=0.10)
    season = season_for_layout(getattr(camera, "field_season", None))
    # Preserve the original projection limits for archives without a known layout.
    length_m, width_m = (season and season.field_m) or (16.55, 8.22)
    if (
        xy is None
        or not all(map(isfinite, xy))
        or not (0 <= xy[0] <= length_m and 0 <= xy[1] <= width_m)
    ):
        return None
    team = r["team"]
    if team and (
        team not in roster
        or roster[team] != r["color"]
        or (r["text"] != team and r["p"] < 0.95)
    ):
        team = None
    return {
        "xy": xy,
        "view": r["view"],
        "team": team,
        "color": r["color"],
        "ref": i,
        "exact": bool(team and r["text"] == team),
        **({"p": r["p"]} if "p" in r else {}),
        "confidence": r["confidence"],
        **({"body": r["box"]} if body else {}),
    }


def observations(available, main_only):
    """Deduplicate within a timestamp. Conflicting localizations cannot vote together."""
    result = defaultdict(dict)
    for t, rows in available.items():
        grouped = defaultdict(list)
        for r in rows:
            if r["team"] and (not main_only or r["view"] == "main"):
                grouped[r["team"]].append(r)
        for team, votes in grouped.items():
            if any(dist(a["xy"], b["xy"]) > 0.85 for a, b in combinations(votes, 2)):
                continue
            best = max(
                votes, key=lambda v: (v["view"] == "main", v["exact"], v["confidence"])
            )
            result[team][t] = {
                "xy": best["xy"],
                "refs": [v["ref"] for v in votes],
                "reason": "read",
            }
    return result


def close(a, b, cuts):
    return not any(min(a, b) < k <= max(a, b) for k in cuts)


def corroborate(tracks, fps, cuts, past_only):
    """Require two distinct source times. A later read may support an earlier observation."""
    out = defaultdict(dict)
    for team, rows in tracks.items():
        times = sorted(rows)
        for i, t in enumerate(times):
            ref = rows[t]
            neighbors = []
            for s in times[max(0, i - 2) : i + 3]:
                if (
                    s == t
                    or (past_only and s > t)
                    or abs(t - s) > 0.8 * fps
                    or not close(s, t, cuts)
                ):
                    continue
                if dist(ref["xy"], rows[s]["xy"]) <= 0.18 + 6 * abs(t - s) / fps:
                    neighbors.append(s)
            if neighbors:
                s = min(neighbors, key=lambda x: abs(t - x))
                out[t][team] = {**ref, "refs": ref["refs"] + rows[s]["refs"]}
    return out


def third(available, anchors, roster):
    """Test separately. Two explicit names elsewhere and a unique, separate bumper.

    Never assign a team from its alliance or a missing digit alone. Keep the
    reference to each spatial exclusion and require repeat support downstream.
    """
    proposals = defaultdict(dict)
    for t, known in anchors.items():
        for color in ("blue", "red"):
            teams = {team for team, a in roster.items() if a == color}
            seen = sorted(teams.intersection(known))
            if len(seen) != 2 or len(teams) != 3:
                continue
            a, b = [known[team] for team in seen]
            if dist(a["xy"], b["xy"]) < 1.15:
                continue
            unbound = [
                r
                for r in available[t]
                if r["color"] == color
                and r["team"] is None
                and r["view"] == "main"
                and r["confidence"] >= 0.65
                and min(dist(r["xy"], x["xy"]) for x in (a, b)) > 1.25
            ]
            if len(unbound) == 1:
                r = unbound[0]
                (team,) = teams.difference(seen)
                proposals[team][t] = {
                    "xy": r["xy"],
                    "refs": [r["ref"], *a["refs"], *b["refs"]],
                    "reason": "exclusion",
                }
    return proposals


def attach(frames, anchors):
    """Mutual spatial isolation, including competitors whose identity is unknown."""
    votes = {}
    for f in frames:
        t = f["frame_num"]
        known = anchors.get(t, {})
        rows = [r for r in f["robots"] if r.get("field_pos")]
        for team, a in known.items():
            options = sorted(
                (dist(r["field_pos"], a["xy"]), i) for i, r in enumerate(rows)
            )
            if not options or options[0][0] > 0.62:
                continue
            err, i = options[0]
            if len(options) > 1 and options[1][0] < err + 0.28:
                continue
            r = rows[i]
            if any(
                dist(r["field_pos"], b["xy"]) < err + 0.28
                for k, b in known.items()
                if k != team
            ):
                continue
            votes[t, r["slot"]] = {
                "team": team,
                "refs": a["refs"],
                "reason": a["reason"],
            }
    return votes


def propagate(frames, votes, fps, step, cuts, past_only):
    """Stop at motion breaks and reappearances. Never re-use a propagated name as evidence."""
    runs = defaultdict(list)
    out = dict(votes)
    for f in frames:
        t = f["frame_num"]
        for r in f["robots"]:
            if not r.get("field_pos") or protected(r):
                continue
            s = r["slot"]
            rows = runs[s]
            xy = r["field_pos"]
            if (
                not rows
                or t - rows[-1][-1][0] != step
                or t in cuts
                or dist(xy, rows[-1][-1][1]) > 6 * step / fps
            ):
                rows.append([])
            rows[-1].append((t, xy))
    for slot, parts in runs.items():
        for part in parts:
            evidence = [(t, p, votes[t, slot]) for t, p in part if (t, slot) in votes]
            for t, p in part:
                if (t, slot) in votes:
                    continue
                local = [
                    (s, x, v)
                    for s, x, v in evidence
                    if abs(t - s) <= 2 * fps and (s < t or not past_only)
                ]
                if not local or len({v["team"] for s, x, v in local}) > 1:
                    continue
                left = [z for z in local if z[0] < t]
                right = [z for z in local if z[0] > t]
                if left and right:
                    l, a, u = left[-1]
                    h, b, v = right[0]
                    if h - l > 2 * fps or dist(p, lerp(a, b, (t - l) / (h - l))) > 0.62:
                        continue
                    out[t, slot] = {
                        "team": u["team"],
                        "refs": sorted(set(u["refs"] + v["refs"])),
                        "reason": "between",
                    }
                elif len(local) >= 2:
                    s, x, v = min(local, key=lambda z: abs(t - z[0]))
                    # Longer reach for a stationary patch with consistent reads.
                    still = all(
                        dist(x, y) <= 0.4
                        for n, y in part
                        if min(t, s) <= n <= max(t, s)
                    )
                    # A slot can jump between close teammates without breaking
                    # the speed limit. Never extrapolate a moving name past a
                    # reversal in the measured path.
                    segment = [y for n, y in part if min(t, s) <= n <= max(t, s)]
                    if len(segment) >= 3 and any(
                        dist(b, lerp(a, c, 0.5)) > 0.35
                        for a, b, c in zip(segment, segment[1:], segment[2:])
                    ):
                        continue
                    if abs(t - s) <= (1.6 if still else 0.4) * fps:
                        out[t, slot] = {
                            "team": v["team"],
                            "refs": sorted({i for _, _, e in local for i in e["refs"]}),
                            "reason": "stationary" if still else "edge",
                        }
    return out


def protected(row):
    return row.get("reviewed") or row.get("manual_unknown")


def lerp(a, b, f):
    return [x + (y - x) * f for x, y in zip(a, b, strict=True)]


def interpolate(anchors, fps, step, cuts):
    """Fill short holes between same-team readings, without feeding the results back."""
    routes = defaultdict(list)
    out = {t: dict(row) for t, row in anchors.items()}
    for t in sorted(anchors):
        for team, a in anchors[t].items():
            if a["reason"] == "read":
                routes[team].append((t, a))
    for team, rows in routes.items():
        for (l, a), (h, b) in pairwise(rows):
            if (
                h - l > 0.8 * fps
                or not close(l, h, cuts)
                or dist(a["xy"], b["xy"]) > 6 * (h - l) / fps
            ):
                continue
            for t in range(l + step, h, step):
                out.setdefault(t, {}).setdefault(
                    team,
                    {
                        "xy": lerp(a["xy"], b["xy"], (t - l) / (h - l)),
                        "reason": "estimate",
                        "refs": sorted(set(a["refs"] + b["refs"])),
                    },
                )
    return out


def reconstruct(
    meta,
    bundle,
    available,
    policy=Policy(),
    *,
    uncertain_refs=frozenset(),
    veto_stationary=False,
    redundant_evidence=None,
):
    """Return a detached candidate and its evidence. Input labels are never evidence."""
    fps, step = meta["fps"], meta["skip"]
    frames = bundle["delivered"][0]
    if (
        not fps > 0
        or step < 1
        or any(
            len({r["slot"] for r in f["robots"]}) != len(f["robots"]) for f in frames
        )
    ):
        raise ValueError("invalid timeline or ambiguous slots")
    cuts = boundaries(meta, bundle["update"])
    for i, frame in enumerate(frames):
        if any(protected(r) for r in frame["robots"]):
            cuts.update(f["frame_num"] for f in frames[i : i + 2])
    anchors = corroborate(
        observations(available, policy.main_only), fps, cuts, policy.past_only
    )
    if policy.infer_last:
        for t, readings in corroborate(
            third(available, anchors, meta["roster"]), fps, cuts, policy.past_only
        ).items():
            anchors[t].update(readings)
    votes = attach(frames, anchors)
    if policy.spread:
        votes = propagate(frames, votes, fps, step, cuts, policy.past_only)
    if policy.bridge:
        if policy.past_only:
            raise ValueError("future endpoints disabled")
        anchors = interpolate(anchors, fps, step, cuts)
    result, decisions = [], []
    previous = {}
    for f in frames:
        t = f["frame_num"]
        targets = anchors.get(t, {})
        rows = [dict(r) for r in f["robots"]]
        result.append(dict(f, robots=rows))
        if any(protected(r) for r in rows):
            continue
        proposals = {}
        for i, r in enumerate(rows):
            v = votes.get((t, r["slot"]))
            before = r.get("team_number")
            # A stalled slot can outlive the robot. A current, corroborated
            # main-panel contradiction may veto extrapolation, never assign
            # the competitor (it might already own another slot).
            if (
                veto_stationary
                and v
                and v["reason"] == "stationary"
                and any(
                    p["view"] == "main"
                    and p["exact"]
                    and p["team"] != v["team"]
                    and p["team"] in targets
                    and targets[p["team"]]["reason"] == "read"
                    and dist(p["xy"], r["field_pos"]) <= 0.62
                    for p in available.get(t, ())
                )
            ):
                continue
            if policy.known_only and not before:
                continue
            if v and v["team"] != before and (not before or v["reason"] != "edge"):
                proposals[i] = v
            elif (
                policy.suppress
                and not v
                and before in targets
                and targets[before]["reason"] == "read"
                and r.get("field_pos")
                and dist(r["field_pos"], targets[before]["xy"]) > 1.4
            ):
                proposals[i] = {
                    "team": None,
                    "refs": targets[before]["refs"],
                    "reason": "contradiction",
                }
        # An uncertain corner may help recover an anonymous position, but
        # cannot by itself remove or overwrite an existing name.
        if uncertain_refs or redundant_evidence is not None:
            proposals = {
                i: v
                for i, v in proposals.items()
                if not rows[i].get("team_number")
                or not (
                    uncertain_refs.issuperset(v["refs"])
                    or (
                        redundant_evidence is not None and redundant_evidence(v["refs"])
                    )
                )
            }
        # Accept closed exchange cycles. Any other occupied destination blocks the chain.
        while proposals:
            names = Counter(read["team"] for read in proposals.values())
            taken = {
                r.get("team_number") for i, r in enumerate(rows) if i not in proposals
            }
            bad = [
                i
                for i, v in proposals.items()
                if v["team"] and (v["team"] in taken or names[v["team"]] > 1)
            ]
            if not bad:
                break
            for i in bad:
                del proposals[i]
        for i, v in proposals.items():
            row = rows[i]
            decisions.append(
                {"frame": t, "slot": row["slot"], "before": row.get("team_number"), **v}
            )
            row["team_number"] = v["team"]
        if not policy.recover:
            continue
        # Never synthesize a seventh robot or duplicate an occupied name or location.
        taken = {r.get("team_number") for r in rows}
        candidates = {}
        for team, a in targets.items():
            if team in taken or a["reason"] == "exclusion":
                continue
            if any(
                r.get("field_pos") and dist(a["xy"], r["field_pos"]) < 0.92
                for r in rows
            ):
                continue
            if any(
                dist(a["xy"], b["xy"]) < 0.92 for k, b in targets.items() if k != team
            ):
                continue
            candidates[team] = a
        if len(rows) + len(candidates) > 6:
            continue
        for team, a in sorted(candidates.items()):
            prior = previous.get(team)
            if (
                prior
                and t - prior[0] == step
                and t not in cuts
                and dist(a["xy"], prior[1]) <= 0.18 + 6 * step / fps
            ):
                slot = prior[2]
            else:
                slot = f"panel/{team}/{t}"
            previous[team] = (t, a["xy"], slot)
            estimated = a["reason"] == "estimate"
            rows.append(
                {
                    "slot": slot,
                    "team_number": team,
                    "field_pos": a["xy"],
                    "state": "estimated" if estimated else "visible",
                    "estimated": estimated,
                }
            )
            decisions.append(
                {
                    "frame": t,
                    "slot": slot,
                    "team": team,
                    "before": None,
                    "reason": "bridge" if estimated else "recovered",
                    "refs": a["refs"],
                }
            )
    return {"frames": result, "summary": meta["summary"]}, decisions
