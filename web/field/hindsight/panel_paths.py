"""Optional offline path joins for isolated runs of recovered bumper positions."""

from collections import defaultdict
from math import dist

from .panels import protected
from .recovery import boundaries


def link(meta, updates, arm):
    """Only reuse an unoccupied legacy slot at an unambiguous adjacent handoff.

    A slot can stay occupied elsewhere after a physical robot disappears. In
    that case, or when opposite endpoints disagree, preserve the separate path.
    """
    cuts = boundaries(meta, updates)
    frames = []
    segments = defaultdict(list)
    for i, f in enumerate(arm["frames"]):
        rows = [dict(r) for r in f["robots"]]
        frames.append(dict(f, robots=rows))
        for r in rows:
            if r["slot"].startswith("panel/"):
                segments[r["slot"]].append((i, r))
    links = []
    for slot, path in sorted(segments.items()):
        first, last = path[0][0], path[-1][0]
        team = path[0][1]["team_number"]
        if (
            not team
            or last - first + 1 != len(path)
            or any(r["team_number"] != team for _, r in path)
            or any(frames[i]["frame_num"] in cuts for i in range(first + 1, last + 1))
        ):
            raise ValueError("invalid recovered segment")
        neighbors = []
        for i in (first - 1, last + 1):
            if i < 0 or i >= len(frames) or frames[max(i, first)]["frame_num"] in cuts:
                continue
            neighbors.append(i)
        if any(
            protected(r)
            for i in [*neighbors, *range(first, last + 1)]
            for r in frames[i]["robots"]
        ):
            continue
        endpoints = []
        for i in neighbors:
            for r in frames[i]["robots"]:
                if r.get("team_number") == team and not r["slot"].startswith("panel/"):
                    endpoints.append((i, r))
        if not endpoints or len({r["slot"] for i, r in endpoints}) != 1:
            continue
        target = endpoints[0][1]["slot"]
        if any(r["slot"] == target for i, _ in path for r in frames[i]["robots"]):
            continue
        if any(
            r["slot"] == target and r.get("team_number") != team
            for i in neighbors
            for r in frames[i]["robots"]
        ):
            continue
        for i, row in endpoints:
            j, edge = path[0 if i < first else -1]
            if not row.get("field_pos"):
                break
            error = dist(row["field_pos"], edge["field_pos"])
            if error > 0.12 + 5 * meta["skip"] / meta["fps"]:
                break
            if any(
                r is not point
                and r.get("field_pos")
                and dist(r["field_pos"], other["field_pos"]) < error + 0.25
                for n, point, other in [(i, row, edge), (j, edge, row)]
                for r in frames[n]["robots"]
            ):
                break
        else:
            links.append(
                {
                    "source": slot,
                    "slot": target,
                    "team": team,
                    "endpoints": [frames[i]["frame_num"] for i, _ in endpoints],
                }
            )
            for _, r in path:
                r["slot"] = target
                r["source_slot"] = slot
    return dict(arm, frames=frames), links


def replace_boundary(meta, updates, arm, available):
    """Test a conservative exception to the six-slot limit.

    An unnamed center repeatedly at the wall with no nearby bumper observation
    may be a false track. Only exchange one such row for one corroborated read.
    Keep the removed row in the audit. Never drop a name or a reviewed frame.
    """
    from .panels import close, corroborate, observations

    fps, step = meta["fps"], meta["skip"]
    cuts = boundaries(meta, updates)
    frames = arm["frames"]
    for i, f in enumerate(frames):
        if any(protected(r) for r in f["robots"]):
            cuts.update(q["frame_num"] for q in frames[i : i + 2])
    anchors = corroborate(observations(available, False), fps, cuts, False)
    at_wall = defaultdict(dict)
    for f in frames:
        t = f["frame_num"]
        for r in f["robots"]:
            if not r.get("field_pos") or r["slot"].startswith("panel/"):
                continue
            x, y = r["field_pos"]
            if min(x, 16.55 - x, y, 8.22 - y) < 0.2 and not any(
                dist((x, y), p["xy"]) < 0.8 for p in available.get(t, [])
            ):
                at_wall[r["slot"]][t] = (x, y)
    out, changes, previous = [], [], {}
    for f in frames:
        t = f["frame_num"]
        rows = list(f["robots"])
        out.append(dict(f, robots=rows))
        if len(rows) != 6 or any(protected(r) or not r.get("field_pos") for r in rows):
            continue
        replaceable = []
        for r in rows:
            times = at_wall[r["slot"]]
            if r.get("team_number") or t not in times:
                continue
            support = [
                s
                for s in range(t - 2 * step, t + 2 * step + 1, step)
                if s in times and close(s, t, cuts) and dist(times[s], times[t]) <= 0.4
            ]
            if len(support) >= 3:
                replaceable.append((r, support))
        if len(replaceable) != 1:
            continue
        removed, support = replaceable[0]
        candidates = [
            (team, a)
            for team, a in anchors[t].items()
            if all(
                r.get("team_number") != team and dist(r["field_pos"], a["xy"]) >= 0.92
                for r in rows
            )
            and all(
                k == team or dist(b["xy"], a["xy"]) >= 0.92
                for k, b in anchors[t].items()
            )
        ]
        if len(candidates) != 1:
            continue
        team, a = candidates[0]
        prior = previous.get(team)
        slot = f"panel/wall/{team}/{t}"
        if (
            prior
            and prior[0] == t - step
            and t not in cuts
            and dist(prior[1], a["xy"]) <= 6 * step / fps + 0.18
        ):
            slot = prior[2]
        previous[team] = (t, a["xy"], slot)
        rows[rows.index(removed)] = {
            "slot": slot,
            "field_pos": a["xy"],
            "team_number": team,
            "estimated": False,
            "state": "visible",
        }
        changes.append(
            {
                "frame": t,
                "removed": removed,
                "support": support,
                "slot": slot,
                "team": team,
                "refs": a["refs"],
                "reason": "wall",
            }
        )
    return dict(arm, frames=out), changes


def motion(meta, updates, arm):
    """Reassociate physical paths after naming. No new coordinates or names.

    Adjacent views of the same robot may come from a recovered bumper one
    moment and a legacy track the next. Give each path at most one successor.
    Permit one missed update, and keep every original slot for the audit.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    cuts = boundaries(meta, updates)
    fps, step = meta["fps"], meta["skip"]
    active = {}
    result, changes = [], []
    next_id = 0
    for f in arm["frames"]:
        t = f["frame_num"]
        rows = [dict(r) for r in f["robots"]]
        result.append(dict(f, robots=rows))
        if any(protected(r) for r in rows):
            active.clear()
            continue
        if t in cuts:
            active.clear()
        prior = [(key, *v) for key, v in active.items() if 0 < t - v[0] <= 2 * step]
        active = {key: v for key, v in active.items() if t - v[0] < 2 * step}
        points = [r for r in rows if r.get("field_pos")]
        # Each path also has a dummy destination so it can end in a crowd.
        cost = np.full((len(prior), len(points) + len(prior)), 1.23)
        cost[:, : len(points)] = 1e6
        for i, (_, previous, last, velocity) in enumerate(prior):
            elapsed = (t - previous) / fps
            x = last["field_pos"]
            predicted = [
                v + 0.6 * elapsed * w for v, w in zip(x, velocity, strict=True)
            ]
            for j, r in enumerate(points):
                y = r["field_pos"]
                same_slot = r["slot"] == last["slot"]
                old, new = last.get("team_number"), r.get("team_number")
                if dist(x, y) > 6 * elapsed + 0.25 or (
                    old and new and old != new and not same_slot
                ):
                    continue
                cost[i, j] = (
                    0.55 * dist(predicted, y)
                    + 0.45 * dist(x, y)
                    - 0.43 * bool(old and old == new)
                    - 0.42 * same_slot
                    + 0.26 * bool(old and new and old != new)
                    + 0.27 * (t - previous > step)
                )
        owners = {
            j: i
            for i, j in zip(*linear_sum_assignment(cost), strict=True)
            if j < len(points)
        }
        for j, r in enumerate(points):
            velocity = [0.0, 0.0]
            if j in owners:
                key, previous, last, _ = prior[owners[j]]
                elapsed = (t - previous) / fps
                x, y = last["field_pos"], r["field_pos"]
                if dist(x, y) < 5.5 * elapsed:
                    velocity = [(b - a) / elapsed for a, b in zip(x, y, strict=True)]
                if last["slot"] != r["slot"] or t - previous > step:
                    changes.append(
                        {
                            "frame": t,
                            "previous": previous,
                            "path": key,
                            "source": last["slot"],
                            "target": r["slot"],
                            "reason": "reconnect" if t - previous > step else "handoff",
                        }
                    )
            else:
                next_id += 1
                key = f"motion/{next_id}"
            active[key] = (t, dict(r), velocity)
            r["source_slot"], r["slot"] = r["slot"], key
    return dict(arm, frames=result), changes
