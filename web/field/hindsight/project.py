"""Separate physical paths from the scoring-only legacy rows."""

from copy import deepcopy


def project(meta, fragments, solution):
    shadow = deepcopy(meta)
    for frame in shadow["frames"]:
        for row in frame["robots"]:
            row["team_number"] = None
    predecessor = {b: a for a, b in solution.links}
    paths, owners, seen = {}, {}, set()
    for f in sorted(fragments, key=lambda f: f.first.key):
        for r in f.rows:
            frame = shadow["frames"][r.sample.index]
            row = frame["robots"][r.ordinal]
            if (
                r.key in seen
                or frame["frame_num"] != r.sample.frame
                or tuple(row["field_pos"]) != r.xy
                or row["slot"] != r.slot
            ):
                raise ValueError("changed geometry, time or row order")
            seen.add(r.key)
            row["team_number"] = solution.names[f.id]
        if f.id in solution.dropped:
            continue
        path_id = owners[predecessor[f.id]] if f.id in predecessor else f"p{f.id}"
        owners[f.id] = path_id
        path = paths.setdefault(path_id, {"intervals": [], "gaps": []})
        if path["intervals"]:
            prev = path["intervals"][-1]
            if (
                prev["end_index"] + 1 < f.first.sample.index
                or f.first.sample.frame - prev["end"]
                > 1.5 * f.first.sample.fps / meta["summary"]["fps"]
            ):
                path["gaps"].append(
                    {"after": prev["end"], "before": f.first.sample.frame, "reason": "no linked row"}
                )
        path["intervals"].append(
            {
                "fragment": f.id,
                "start": f.first.sample.frame,
                "end": f.last.sample.frame,
                "end_index": f.last.sample.index,
                "team": solution.names[f.id],
                "members": [r.key for r in f.rows],
            }
        )
    missing = [
        (frame["frame_num"], i)
        for frame in shadow["frames"]
        for i, row in enumerate(frame["robots"])
        if row.get("field_pos") is None
    ]
    if len(seen) + len(missing) != sum(len(frame["robots"]) for frame in shadow["frames"]):
        raise ValueError("lost replay rows")
    return shadow, {
        "paths": paths,
        "unpositioned": missing,
        "dropped": sorted(solution.dropped),
        "trace": solution.trace,
        "links": sorted(solution.links),
        "cost": solution.cost,
        "calls": solution.calls,
    }
