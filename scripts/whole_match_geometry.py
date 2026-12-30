"""Detached geometry and second-pass bumper experiments on saved match evidence."""

import re
from collections import Counter
from math import dist

from scripts.hindsight_panel_archive import load_camera
from web.field.calibration import push_from_camera
from web.field.hindsight.participation import POSITION_TOLERANCE
from web.field.hindsight.whole_match import observations


def corrected_point(read, node, nodes, camera, offset):
    """Resolve an edge-to-centre residual only on an isolated existing detection."""
    xy = read["xy"]
    if not read["exact"] or read["confidence"] < 0.5 or read["p"] < 0.8:
        return None, "weak"
    error = dist(node.xy, xy)
    if error <= POSITION_TOLERANCE:
        return None, "in_tolerance"
    if not node.source.startswith("fused/") or error > 0.67:
        return None, "unsupported"
    if node.color != read["color"] or any(
        q["team"] and q["team"] != read["team"] for q in node.reads
    ):
        return None, "conflict"
    # A bumper face sits closer to the observing camera than the footprint
    # centre. Use that camera's ray, never the nearest detection's direction.
    center = push_from_camera(camera, xy, offset)
    residual = dist(center, node.xy)
    if residual > POSITION_TOLERANCE or error - residual < 0.10:
        return None, "residual"
    if any(
        n is not node
        and (dist(n.xy, center) - residual < 0.30 or dist(n.xy, xy) - error < 0.30)
        for n in nodes
    ):
        return None, "ambiguous"
    return center, "adjusted"


def adjust(meta, trace, projected, packet, uploads, match):
    """Retain original refs, per-frame assignment and one read per observation."""
    event = match.split("_")[0]
    push = meta["summary"]["output_center_push"]
    offset = min(0.35, max(0.0, float(push.get("m", 0.0))))
    cams = {}
    audit = Counter()
    out = {}
    changes = []
    for frame, update in zip(meta["frames"], trace, strict=True):
        t = frame["frame_num"]
        group = projected.get(t, [])
        if not group:
            continue
        nodes = observations(frame, update, push, group)
        adjusted = {}
        for n in nodes:
            for r in n.reads:
                key = (r["view"], r["epoch"])
                if key not in cams:
                    cams[key] = load_camera(
                        event, *key, packet["views"][key[0]], uploads=uploads
                    )
                point, reason = corrected_point(r, n, nodes, cams[key], offset)
                audit[reason] += 1
                if point is not None:
                    adjusted[r["ref"]] = dict(r, xy=point)
                    changes.append(
                        {
                            "frame": t,
                            "team": r["team"],
                            "view": r["view"],
                            "ref": r["ref"],
                            "source": n.source,
                            "before": dist(n.xy, r["xy"]),
                            "after": dist(n.xy, point),
                        }
                    )
        out[t] = [adjusted.get(r["ref"], r) for r in group]
        if adjusted:
            # No two projected reads may change attachment through ordering.
            rebuilt = observations(frame, update, push, out[t])

            def owners(ns):
                return {q["ref"]: o.source for o in ns for q in o.reads}

            if owners(nodes) != owners(rebuilt):
                raise ValueError("Bumper correction changed a detection association")
    return out, dict(audit), changes


def with_epochs(meta, overlay, match, video_hash):
    """Only replace dropped views on the specified recording, never edit the capture."""
    if overlay["match"] != match or overlay["video"] != video_hash:
        raise ValueError("Camera overlay belongs to another recording")
    summary = meta["summary"]
    cameras = summary["corner_calibration"].copy()
    for view, source in overlay["cameras"].items():
        if (
            view not in ("corner_left", "corner_right")
            or cameras[view]["status"] != "dropped"
        ):
            raise ValueError("Expected a dropped corner")
        end = -1
        if not source["segments"]:
            raise ValueError("Empty calibration")
        for seg in source["segments"]:
            lo, hi = seg["from_frame"], seg["until_frame"]
            if (
                type(lo) is not int
                or type(hi) is not int
                or not end < lo <= hi
                or seg["status"] != "adopted"
                or not re.fullmatch(r"[a-zA-Z0-9_-]+", seg["version_id"])
            ):
                raise ValueError("Invalid calibration segment")
            end = hi
        cameras[view] = {"status": "adopted", "segments": source["segments"]}
    return dict(meta, summary=dict(summary, corner_calibration=cameras))


def guarded(base, trial, fps, restored_views=(), packet=None):
    """Admit additional measurements only. Do not feed them back to either solve."""
    from copy import deepcopy

    from web.field.hindsight.participation import MAX_SPEED

    result = deepcopy(base)
    teams = result["participation"]["teams"]
    other = trial["participation"]["teams"]
    ranges = base["summary"]["processing_ranges"]
    rejected = Counter()
    additions = Counter()
    pending = {}
    locked = {}
    for original, candidate in zip(result["frames"], trial["frames"], strict=True):
        f = original["frame_num"]
        if (
            f != candidate["frame_num"]
            or trial["summary"]["processing_ranges"] != ranges
        ):
            raise ValueError("Incompatible recovery grids")
        rows = original["robots"]
        locked[f] = {r["team_number"]: r for r in rows}
        for r in candidate["robots"]:
            t = r["team_number"]
            if t in locked[f]:
                continue
            if r["state"] != "visible" or not r["source"]:
                rejected["estimate"] += 1
                continue
            if any(
                stats[t]["state"] != "moving"
                or any(
                    iv["state"] == "stationary" and iv["start"] <= f <= iv["end"]
                    for iv in stats[t]["intervals"]
                )
                for stats in (teams, other)
            ):
                rejected["participation"] += 1
                continue
            if (
                restored_views
                and r["source"].startswith("panel/")
                and packet["reads"][int(r["source"].split("/")[1])]["view"]
                in restored_views
            ):
                rejected["restored_panel_only"] += 1
                continue
            if any(
                q["source"] == r["source"]
                or dist(q["field_pos"], r["field_pos"]) <= POSITION_TOLERANCE
                for q in rows
            ):
                rejected["occupied"] += 1
                continue
            pending[f, t] = r
    # Check candidate pairs symmetrically, including candidates vetoed later.
    from bisect import bisect_left, bisect_right

    fs = sorted(locked)
    for f, t in list(pending):
        r = pending[f, t]
        lo, hi = next((a, b) for a, b in ranges if a <= f <= b)
        near = fs[
            bisect_left(fs, max(lo, f - 0.4 * fps)) : bisect_right(
                fs, min(hi, f + 0.4 * fps)
            )
        ]
        if any(
            q
            and dist(q["field_pos"], r["field_pos"])
            > POSITION_TOLERANCE + MAX_SPEED * abs(f - g) / fps
            for g in near
            for q in [locked[g].get(t) or pending.get((g, t))]
        ):
            rejected["unreachable"] += 1
            continue
        if any(
            u != t
            and g == f
            and (
                q["source"] == r["source"]
                or dist(q["field_pos"], r["field_pos"]) <= POSITION_TOLERANCE
            )
            for (g, u), q in pending.items()
        ):
            rejected["contested"] += 1
            continue
        additions[t] += 1
        locked[f][t] = dict(r, slot="recovery/" + r["slot"], recovery=True)
    for frame in result["frames"]:
        frame["robots"] = list(locked[frame["frame_num"]].values())
    for t, stats in teams.items():
        stats["measured"] += additions[t]
        stats["additional_measurements"] = additions[t]
    result["recovery"] = {
        "added": sum(additions.values()),
        "rejected": dict(rejected),
        "trial_participation": trial["participation"],
    }
    return result
