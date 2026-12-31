"""Which robot put each coral on the reef: the timed corals of reef_times, the robots' paths, and the solver that follows every
robot's cycles (web/field/reef_attribution.py). Corals count as the cameras saw them. The scoreboard plays no part."""

from web.field import reef_attribution as RA
from web.field import reef_geometry as RG

AUTO_ENDS = -133.0  # match clock seconds before zero


def rows(result, fps):
    """Robot sightings as the solver wants them: (second, track, alliance, team, x, y, state)."""
    for f in result["frames"]:
        for r in f["robots"]:
            if r["field_pos"] and r["team_number"]:
                yield f["frame_num"] / fps, r["slot"], r["alliance"], r["team_number"], *r["field_pos"], r["state"]


def credit(corals, result, fps, lineups, end, field):
    """Adds ``by``, ``sure`` (0 to 1), ``status`` (confident, guess, unknown), ``next_best`` and ``placed`` to every coral.

    ``corals`` is {side: reef_times.scored(...)} with times relative to the match clock's zero at video second ``end``. A coral whose
    moment nobody saw keeps its place but gets no robot."""
    faces = RG.reef_faces(field)
    tracks = RA.TeamTracks(rows(result, fps), lineups)
    out = {}
    for side, found in corals.items():
        reef = RA.Reef.from_faces(faces, side)
        exact = [c for c in found if c["exact"]]
        events = [{"t": c["t"] + end, "face": reef.face_of_branch(c["branch"]), "branch": c["branch"], "level": c["level"],
                   "slot": f"{side}_{c['branch']}_{c['level']}", "conf_level": "high", "back": False,
                   "period": "auto" if c["t"] <= AUTO_ENDS else "teleop"} for c in exact]
        answers = iter(RA.solve_alliance(events, lineups[side], tracks, reef)) if events else iter(())
        out[side] = []
        for c in found:
            if not c["exact"]:
                out[side].append({**c, "by": None, "sure": 0.0, "status": "moment unknown", "next_best": None, "placed": None})
                continue
            a = next(answers)
            out[side].append({**c, "by": a["team"], "sure": a["attr_conf"], "status": a["status"], "next_best": a["runner_up"],
                              "placed": None if a["tau"] is None else round(float(a["tau"]) - end, 2)})
    return out


def table(credited):
    """{team: {level: corals}} for a quick look."""
    out = {}
    for found in credited.values():
        for c in found:
            if c["by"]:
                out.setdefault(c["by"], dict.fromkeys(("L2", "L3", "L4"), 0))[c["level"]] += 1
    return out


def lineups_of(match):
    return {side: [str(t) for t in match[side]] for side in ("red", "blue")}
