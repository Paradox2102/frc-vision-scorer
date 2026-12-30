"""Turn solved one-pass paths into the rows, bindings and draw lines a replay needs."""

from collections import defaultdict
from math import dist

from web.hud_draw import slot_id_from_label, slot_label

NEAR_M = 0.8
MIN_EXACT = 2  # exact bumper reads that confirm a stretch of path
CORNER_CONF = 0.5


def stations(roster):
    """Team -> B1..R3 in roster order, the same rule as hindsight.delivery."""
    teams = [t for side in ("blue", "red") for t in roster if roster[t] == side]
    return {t: slot_label(i) for i, t in enumerate(teams)}


def confirmed_segments(paths, panels):
    """Path segments whose own bumper reads name their team, without the live tracker's word for it.

    A segment needs at least two exact reads of its team near its measured positions, and three times as many as
    exact reads of any other team.
    """
    votes = defaultdict(lambda: defaultdict(int))
    for frame in paths:
        reads = [r for r in panels.get(frame["frame_num"], ()) if r["exact"]]
        for row in frame["robots"] if reads else ():
            if row["state"] != "visible":
                continue
            for read in reads:
                if read["color"] == row["alliance"] and dist(read["xy"], anchor(row)) < NEAR_M:
                    votes[row["slot"], row["team_number"]][read["team"]] += 1
    out = set()
    for (segment, team), seen in votes.items():
        other = max((n for t, n in seen.items() if t != team), default=0)
        if seen[team] >= MIN_EXACT and seen[team] >= 3 * other:
            out.add(segment)
    return out


def anchor(row):
    """Where the robot was measured, before path refinement."""
    return row.get("attribution_field_pos") or row["field_pos"]


def live_rows(paths, trace, roster, panels, scores):
    """Frames shaped like the live tracker's output, plus detection bindings written into ``trace``.

    hindsight.delivery.build joins solved teams to live slots. Here every slot already is the solved team, so each
    row and each detection a path used is bound to that team's station.
    """
    names = stations(roster)
    sure = confirmed_segments(paths, panels)
    frames = []
    for i, (path, update) in enumerate(zip(paths, trace, strict=True)):
        rows = []
        for r in path["robots"]:
            if r.get("source") == "motion_estimate":
                continue
            label = names[r["team_number"]]
            source = r.get("source") or ""
            conf = None
            if source.startswith("fused/"):
                j = source.split("/")[1]
                update["det_to_slot"][j] = slot_id_from_label(label)
                conf = update["fused"][int(j)].get("conf")
            rows.append({"slot": label, "alliance": r["alliance"], "team_number": r["team_number"],
                         "confirmed": r["state"] == "visible" and r["slot"] in sure,
                         "field_pos": list(anchor(r)), "state": "visible" if r["state"] == "visible" else "coasting",
                         "det_conf": conf, "tracker_prob": None})
        frames.append({"frame_num": path["frame_num"], "scores": dict(scores[i]), "robots": rows})
    return frames


def draw_lines(paths, trace, roster, robots, thumbs):
    """What the HUD renderer draws: the box behind each path, per camera. Radar comes from the delivered rows."""
    names = stations(roster)
    for path, update, thumb in zip(paths, trace, thumbs, strict=True):
        line = {"frame_num": path["frame_num"], "main_thumb": thumb, "main": [], "corners": {}, "hubs": [],
                "hub_boxes": [], "radar": []}
        corner = [r for r in robots.get(path["frame_num"], ()) if r["view"] != "main" and r["conf"] >= CORNER_CONF]
        taken = set()
        for r in path["robots"]:
            if r["state"] != "visible":
                continue
            label = names[r["team_number"]]
            entry = {"slot": label, "slot_id": slot_id_from_label(label), "alliance": r["alliance"], "ghost": False,
                     "score": 0, "mask_poly": None}
            source = r.get("source") or ""
            if source.startswith("fused/") and (box := update["fused"][int(source.split("/")[1])]["main_box"]):
                line["main"].append({**entry, "box": [round(float(v), 1) for v in box]})
            for view in {c["view"] for c in corner}:
                near = min(((dist(c["pos"], anchor(r)), k) for k, c in enumerate(corner)
                            if c["view"] == view and k not in taken and c["color"] in (r["alliance"], "unknown")),
                           default=(9, None))
                if near[0] < 1.5:
                    taken.add(near[1])
                    line["corners"].setdefault(view, []).append(
                        {**entry, "box": [round(float(v), 1) for v in corner[near[1]]["box"]], "live_text": r["team_number"]})
        yield line
