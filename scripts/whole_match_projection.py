"""Opt-in, offline corner-camera identity evidence on main-view measurements."""

from collections import Counter, defaultdict
from copy import deepcopy
from math import dist, isfinite

import numpy as np

from scripts.hindsight_panel_archive import load_camera
from scripts.whole_match_digits import permitted
from web.field.hindsight.participation import MAX_SPEED, POSITION_TOLERANCE
from web.field.hindsight.weighted import links
from web.field.hindsight.whole_match import observations


def envelope(camera, box):
    """Depth sensitivity of a bumper midpoint, not a calibrated confidence interval."""
    a, b, c, d = box
    uv = ((a + c) / 2, (b + d) / 2)
    pts = [camera.image_to_field(uv, z=z) for z in (0, 0.05, 0.1, 0.15, 0.2)]
    if any(p is None or not all(map(isfinite, p)) for p in pts):
        return None
    low, _, center, _, high = map(np.asarray, pts)
    sensitivity = max(dist(center, p) for p in pts[1:4])
    if sensitivity < 0.20 or dist(low, high) < 0.01:
        return None
    direction = (low - high) / dist(low, high)
    return high, low + POSITION_TOLERANCE * direction, sensitivity


def residual(segment, xy):
    a, b, _ = segment
    v = b - a
    return dist(xy, a + min(1, max(0, (xy - a) @ v / (v @ v))) * v)


def unique(segment, nodes):
    ranked = sorted((residual(segment, n.xy), j) for j, n in enumerate(nodes))
    if (
        not ranked
        or ranked[0][0] > 0.30
        or (len(ranked) > 1 and ranked[1][0] - ranked[0][0] < 0.30)
    ):
        return None
    return ranked[0][1]


def bracket(grid, locked, team, i, periods, fps):
    """Frozen fused rows on either side are a consistency test only."""
    ends = []
    for step in (-1, 1):
        k = i + step
        while (
            0 <= k < len(grid)
            and periods[k] == periods[i]
            and abs(grid[k] - grid[i]) <= 1.5 * fps
        ):
            r = locked.get((k, team))
            if (
                r
                and (r["source"] or "").startswith("fused/")
                and r["state"] == "visible"
            ):
                ends.append((grid[k], np.asarray(r["field_pos"])))
                break
            k += step
        else:
            return None
    (a, x), (b, y) = ends
    if dist(x, y) > POSITION_TOLERANCE + MAX_SPEED * (b - a) / fps:
        return None
    return x + (y - x) * (grid[i] - a) / (b - a)


def reconcile(baseline, proposals, fps, uncertain=None):
    """Rollback changes until every new boundary passes against the final neighbors."""
    rejected = Counter()
    frames = baseline["frames"]
    ranges = baseline["summary"]["processing_ranges"]
    orig = {(f["frame_num"], r["team_number"]): r for f in frames for r in f["robots"]}
    pending = dict(proposals)
    for f in frames:
        g = f["frame_num"]
        group = [
            (t, pending[g, t])
            for t in baseline["participation"]["teams"]
            if (g, t) in pending
        ]
        for t, row in group:
            if (
                not permitted(baseline, t, g)
                or (g, t) in orig
                and not (orig[g, t]["source"] or "").startswith("panel/")
            ):
                rejected["locked"] += 1
                pending.pop((g, t))
            elif any(
                q["team_number"] != t
                and (
                    q["source"] == row["source"]
                    or dist(q["field_pos"], row["field_pos"]) <= POSITION_TOLERANCE
                )
                for q in f["robots"] + [v for _, v in group]
            ):
                rejected["occupied"] += 1
                pending.pop((g, t))
    grid = np.asarray([f["frame_num"] for f in frames])
    while True:
        invalid = set()
        withheld = {}
        for (g, t), row in pending.items():
            lo, hi = next((a, b) for a, b in ranges if a <= g <= b)
            for j in grid[
                np.searchsorted(grid, max(g - 0.4 * fps, lo)) : np.searchsorted(
                    grid, min(g + 0.4 * fps, hi), side="right"
                )
            ]:
                q = pending.get((j, t), orig.get((j, t)))
                if (
                    q
                    and dist(q["field_pos"], row["field_pos"])
                    > POSITION_TOLERANCE + MAX_SPEED * abs(g - j) / fps
                ):
                    # Keep the read alone if a neighboring replacement from the
                    # same camera contradicts an independently flagged panel point.
                    flag = (uncertain or {}).get((j, t))
                    if (
                        flag
                        and (j, t) not in pending
                        and (g, t) in orig
                        and flag["camera"] == row["position_evidence"]["camera"]
                        and abs(g - j) <= 0.21 * fps
                    ):
                        withheld[int(j), t] = flag
                    else:
                        invalid.add((g, t))
        if not invalid:
            break
        for key in invalid:
            pending.pop(key)
            rejected["motion"] += 1
    result = deepcopy(baseline)
    teams = result["participation"]["teams"]
    added = Counter()
    moved = Counter()
    for f in result["frames"]:
        g = f["frame_num"]
        rows = {r["team_number"]: r for r in f["robots"]}
        for t in teams:
            if (g, t) in withheld:
                removed = rows.pop(t)
                teams[t]["measured"] -= 1
                if removed.get("recovery"):
                    teams[t]["additional_measurements"] -= 1
                continue
            if (g, t) not in pending:
                continue
            if t in rows:
                moved[t] += 1
            else:
                added[t] += 1
                teams[t]["measured"] += 1
                teams[t]["additional_measurements"] += 1
            rows[t] = pending[g, t]
        f["robots"] = list(rows.values())
    result["projection"] = {
        "identity_only": [
            dict(flag, frame=g, team=t) for (g, t), flag in sorted(withheld.items())
        ],
        "added": dict(added),
        "replaced_panel": dict(moved),
        "rejected": dict(rejected),
    }
    return result


def recover(base, meta, trace, roster, fps, projected, packet, uploads, match):
    fn = np.array([f["frame_num"] for f in base["frames"]])
    clock = fn / fps
    periods = np.searchsorted([b for _, b in base["summary"]["processing_ranges"]], fn)
    offsets = [0]
    nodes = []
    votes = defaultdict(dict)
    local = defaultdict(set)
    blocked = set()
    conflicts = set()
    locked = {}
    geometry = {}
    cameras = {}
    sensitive = {}
    stats = Counter()
    for i, (frame, update, old) in enumerate(
        zip(meta["frames"], trace, base["frames"], strict=True)
    ):
        f = frame["frame_num"]
        if update["frame"] != f or old["frame_num"] != f:
            raise ValueError("Mismatched frame grid")
        ns = observations(frame, update, meta["summary"]["output_center_push"], [])
        start = len(nodes)
        nodes.extend(ns)
        offsets.append(len(nodes))
        for r in old["robots"]:
            locked[i, r["team_number"]] = r
        for j, n in enumerate(ns):
            if not update["fused"][j].get("has_main_box") or update["fused"][j][
                "color"
            ] not in ("red", "blue"):
                blocked.add(start + j)
        for r in projected.get(f, []):
            ref = r["ref"]
            raw = packet["reads"][ref]
            t = r["team"]
            # A conflicting free decode can veto but cannot create a vote.
            if raw["text"] in roster and raw["text"] != t and r["confidence"] >= 0.5:
                conflicts.add((i, raw["text"]))
                if t:
                    conflicts.add((i, t))
            if not t or r["confidence"] < 0.5:
                continue
            key = r["view"], r["epoch"]
            seg = None
            if key[0] != "main":
                if key not in cameras:
                    cameras[key] = load_camera(
                        match.split("_")[0],
                        *key,
                        packet["views"][key[0]],
                        uploads=uploads,
                    )
                seg = envelope(cameras[key], raw["box"])
            if seg is not None:
                if seg[2] > POSITION_TOLERANCE:
                    sensitive[ref] = (key, float(seg[2]))
                j = unique(seg, ns)
                if j is not None:
                    geometry[ref] = (
                        start + j,
                        round(float(seg[2]), 4),
                        round(residual(seg, ns[j].xy), 4),
                    )
            else:
                rank = sorted((dist(r["xy"], n.xy), j) for j, n in enumerate(ns))
                j = (
                    rank[0][1]
                    if rank
                    and rank[0][0] <= POSITION_TOLERANCE
                    and (len(rank) == 1 or rank[1][0] - rank[0][0] >= 0.30)
                    else None
                )
            exact = r["exact"] and raw["p"] >= 0.8 and raw["text"] == t
            if j is None or start + j in blocked or ns[j].color != roster[t]:
                if exact:
                    conflicts.add((i, t))
                continue
            h = start + j
            local[h].add(t)
            if exact:
                if (i, t) in votes and votes[i, t]["node"] != h:
                    conflicts.add((i, t))
                elif (i, t) not in votes or key[0] == "main":
                    votes[i, t] = {"node": h, "ref": ref, "key": key}
    ix = np.repeat(np.arange(len(fn)), np.diff(offsets))
    before, after = links(nodes, offsets, clock, periods)

    def clear(j, t):
        i = ix[j]
        old = locked.get((i, t))
        return (
            j not in blocked
            and (i, t) not in conflicts
            and nodes[j].color == roster[t]
            and not local[j] - {t}
            and permitted(base, t, fn[i])
            and votes.get((i, t), {}).get("node", j) == j
            and (
                not old
                or old["source"] == nodes[j].source
                or (
                    (old["source"] or "").startswith("panel/")
                    and geometry.get(int(old["source"].split("/")[1]), (None,))[0] == j
                )
            )
            and not any(
                q["team_number"] != t
                and (
                    q["source"] == nodes[j].source
                    or dist(q["field_pos"], nodes[j].xy) <= POSITION_TOLERANCE
                )
                for q in base["frames"][i]["robots"]
            )
        )

    uncertain = {}
    for (i, t), old in locked.items():
        if not (old["source"] or "").startswith("panel/") or not permitted(
            base, t, fn[i]
        ):
            continue
        ref = int(old["source"].split("/")[1])
        if ref not in sensitive or ref in geometry or packet["reads"][ref]["team"] != t:
            continue
        mid = bracket(fn, locked, t, i, periods, fps)
        if mid is not None and dist(mid, old["field_pos"]) > POSITION_TOLERANCE:
            key, sensitivity = sensitive[ref]
            uncertain[int(fn[i]), t] = {
                "camera": list(key),
                "ref": ref,
                "height_sensitivity_m": sensitivity,
                "bracket_error_m": dist(mid, old["field_pos"]),
            }
    candidates = defaultdict(list)
    for ref, (j, sens, error) in geometry.items():
        t = packet["reads"][ref]["team"]
        i = ix[j]
        if not t or not clear(j, t):
            continue
        old = locked.get((i, t))
        if old and (
            old["source"] != f"panel/{ref}"
            or sens <= POSITION_TOLERANCE
            or dist(old["field_pos"], nodes[j].xy) <= POSITION_TOLERANCE
        ):
            continue
        checks = {}
        if old:
            mid = bracket(fn, locked, t, i, periods, fps)
            if (
                mid is None
                or dist(mid, nodes[j].xy) > 0.75
                or dist(mid, old["field_pos"]) - dist(mid, nodes[j].xy) < 0.20
            ):
                stats["failed_bracket"] += 1
                continue
            checks = {
                "camera": list(sensitive[ref][0]),
                "prior_error_m": dist(mid, old["field_pos"]),
                "fused_error_m": dist(mid, nodes[j].xy),
            }
        # Same-view raw repeats or a main-view repeat independently identify this chain.
        support = defaultdict(dict)
        for edges in (before, after):
            k = j
            while (
                k is not None
                and abs(clock[ix[k]] - clock[i]) <= 0.6 + 1e-8
                and clear(k, t)
            ):
                v = votes.get((ix[k], t))
                if v:
                    support[v["key"]][int(fn[ix[k]])] = v["ref"]
                k = edges.get(k)
        groups = [
            group
            for group in support.values()
            if len(group) >= 2 and min(abs(g - fn[i]) / fps for g in group) <= 0.21
        ]
        if not groups:
            stats["insufficient_repeats"] += 1
            continue
        best = max(groups, key=len)
        candidates[int(fn[i]), t].append(
            {
                "team_number": t,
                "alliance": roster[t],
                "state": "visible",
                "source": nodes[j].source,
                "slot": f"projection/{t}/{fn[i]}",
                "field_pos": list(nodes[j].xy),
                "direct": int(fn[i]) in best,
                "recovery": True,
                "identity_evidence": {
                    "refs": [best[g] for g in sorted(best)],
                    "frames": sorted(best),
                },
                "position_evidence": {
                    **checks,
                    "corner_ref": ref,
                    "height_sensitivity_m": sens,
                    "ray_residual_m": error,
                    "source": "main_fused",
                },
            }
        )
    proposals = {
        k: rows[0]
        for k, rows in candidates.items()
        if len({r["source"] for r in rows}) == 1
    }
    # Keep one slot only along an uninterrupted, mutually linked run of measurements.
    result = reconcile(base, proposals, fps, uncertain)
    previous = {}
    for i, frame in enumerate(result["frames"]):
        for row in frame["robots"]:
            if "position_evidence" not in row:
                continue
            j = offsets[i] + int(row["source"].split("/")[1])
            t = row["team_number"]
            if t in previous and before.get(j) == previous[t][0]:
                row["slot"] = previous[t][1]
            previous[t] = j, row["slot"]
    result["projection"].update(
        stats, associated=len(geometry), proposed=len(proposals)
    )
    return result
