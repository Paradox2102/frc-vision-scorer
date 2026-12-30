"""Convert named whole-match paths into six ordered tracks."""

import numpy as np


def arrays(snapshot):
    frames = snapshot["frames"]
    colors = {
        r["team_number"]: r["alliance"]
        for f in frames
        for r in f["robots"]
        if r.get("team_number")
    }
    teams = sorted(colors, key=lambda t: (colors[t], t))
    if len(teams) != 6 or [colors[t] for t in teams] != ["blue"] * 3 + ["red"] * 3:
        raise ValueError("Need three named robots per alliance")
    xy = np.full((len(frames), 6, 2), np.nan, np.float32)
    visible = np.zeros(xy.shape[:2], bool)
    segments = np.full(xy.shape[:2], -1, int)
    slots = {}
    for i, f in enumerate(frames):
        for r in f["robots"]:
            if not r.get("team_number"):
                continue
            j = teams.index(r["team_number"])
            if np.isfinite(xy[i, j]).any() or r["alliance"] != colors[teams[j]]:
                raise ValueError("Conflicting assignments in reference")
            if (
                np.shape(r["field_pos"]) != (2,)
                or not np.isfinite(r["field_pos"]).all()
            ):
                raise ValueError("Invalid position")
            xy[i, j] = r["field_pos"]
            visible[i, j] = r["state"] == "visible"
            segments[i, j] = slots.setdefault(r["slot"], len(slots))
    frames = np.array([f["frame_num"] for f in frames])
    return frames, teams, xy, visible, segments
