"""Teams whose robot did not play, told apart from robots that only nobody saw."""

import json

import numpy as np
import pytest

from tests.field.test_onepass_lights import LAMPS, ROSTER, camera, dot, film, solid, told
from web.field.onepass import attendance, layers, lights

STEP = 6


def match(gone=(), *, count=600, third=0.25):
    """(detections, paths) of a match in which the teams of ``gone`` have no path. ``third``: how often the main camera sees all others at once."""
    rng, robots, frames = np.random.default_rng(1), {}, []
    for i in range(count):
        here = [(t, side, (2.0 + 2 * k + np.sin(i / 20), 1.0 + k)) for k, (t, side) in enumerate(ROSTER.items()) if t not in gone]
        shown = [h for side in ("red", "blue") for h in [q for q in here if q[1] == side][:None if rng.random() < third else 1]]
        robots[i * STEP] = [{"pos": p, "color": side, "conf": 0.9, "view": "main", "box": (0, 0, 9, 9)} for _, side, p in shown]
        frames.append({"frame_num": i * STEP, "robots": [{"team_number": t, "alliance": side, "state": "visible", "field_pos": p} for t, side, p in here]})
    return robots, frames


def verdicts(rows):
    return {r["team"]: r["verdict"] for r in rows}


def light(stations=(), dark=()):
    return {"stations": {s: {} for s in stations}, "dark": list(dark)}


def test_a_full_line_up_asks_for_nothing():
    def never(*_):
        raise AssertionError("looked for parked robots although everybody played")

    assert attendance.check(*match(), ROSTER, light(), (0, 3600), never) == []


@pytest.mark.parametrize("told_,parked,verdict", [
    (light(dark=["B2"]), [], attendance.MISSING),
    (light(stations=["B2"]), [], attendance.STOOD),  # connected, so it is out there somewhere
    (light(), [], attendance.UNSEEN),
    (None, [], attendance.UNSEEN),
    (light(), [["corner_left"]], attendance.STOOD),
    (light(dark=["B2"]), [["main"]], attendance.STOOD),  # on the field, but bypassed
])
def test_a_team_without_a_path_gets_the_strongest_word_there_is_evidence_for(told_, parked, verdict):
    rows = attendance.check(*match({"5"}), ROSTER, told_, (0, 3600), lambda side, teams: list(parked))
    assert verdicts(rows) == {"5": verdict} and rows[0]["station"] == "B2" and rows[0]["side"] == "blue"


def test_a_third_robot_without_a_number_did_play():
    robots, frames = match()
    for f in frames:
        f["robots"] = [r for r in f["robots"] if r["team_number"] != "5"]
    assert verdicts(attendance.check(robots, frames, ROSTER, light(dark=["B2"]), (0, 3600))) == {"5": attendance.UNNAMED}


def test_a_parked_robot_belongs_to_the_team_whose_light_was_on():
    rows = attendance.check(*match({"4", "5"}), ROSTER, light(stations=["B2"], dark=["B1"]), (0, 3600), lambda side, teams: [["main"]])
    assert verdicts(rows) == {"4": attendance.MISSING, "5": attendance.STOOD}


def test_robots_after_the_buzzer_do_not_count():
    robots, frames = match({"5"})
    for f in frames[500:]:
        f["robots"].append({"team_number": "5", "alliance": "blue", "state": "visible", "field_pos": (4.0, 4.0)})
    assert verdicts(attendance.check(robots, frames, ROSTER, light(), (0, 499 * STEP))) == {"5": attendance.UNSEEN}


class Net:
    """Finds the grey block that the test drew, and only if it is whole."""

    main_size = 960

    def boxes(self, pictures, corner):
        ys, xs = np.nonzero(pictures[0][..., 0] > 200)
        return [([((float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())), 0.8, "blue")] if len(xs) > 30 else [], [])]


def parked_match(team_there=None):
    cam = camera()
    u, v = cam.field_to_image((4.6, 6.0, 0.0))
    stills, rng = attendance.Stills({"main": cam}, 240), np.random.default_rng(0)
    for i in range(240):
        p = np.full((1080, 1920, 3), 60, np.uint8)
        p[int(v) - 40:int(v), int(u) - 30:int(u) + 30] = 230  # never moves
        a, b = rng.integers(100, 1700), rng.integers(300, 600)
        p[b:b + 60, a:a + 80] = 230  # drives around
        stills.tap(i, i * STEP, p)
    frames = [{"frame_num": i * STEP, "robots": [{"team_number": team_there, "state": "visible", "field_pos": (4.6, 6.0)}] if team_there else []} for i in range(240)]
    return attendance.standing(Net(), stills, {"main": cam}, frames, (0, 1440), "blue", [team_there] if team_there else [])


def test_what_never_moved_is_left_when_everything_else_is_taken_out():
    assert parked_match() == [["main"]]
    assert parked_match("4") == []  # somebody with a name stands there


def test_too_few_pictures_say_nothing():
    stills = attendance.Stills({"main": camera()}, 240)
    assert stills.picture("main", 0, 99) is None


def test_a_light_that_stays_dark_beside_a_lit_one():
    out = told([film(solid()), film(~solid())], ("B1", "B2"))
    assert out["dark"] == ["B2"] and "B2" not in out["unseen"]


def test_no_light_is_called_dark_without_a_lit_one_beside_it():
    assert told([film(~solid()), film(~solid())], ("B1", "B2"))["dark"] == []  # a graphic may cover the wall
    assert told([film(solid()), film(~solid())], ("R3", "B2"))["dark"] == []  # the other wall proves nothing


def test_a_lamp_anywhere_near_keeps_a_light_from_being_called_dark():
    def elsewhere(p, i, move):  # the camera was turned, or fits badly at the edge
        for q in LAMPS[:2]:
            dot(p, q + (33, 2), 250)

    assert told([film(~solid(), extra=elsewhere), film(solid()), film(solid())], ("B1", "B2", "B3"))["dark"] == []


def test_the_clock_beside_a_dark_light_is_not_its_lamp():
    def clock(p, i, move):
        for q in LAMPS[:2]:
            dot(p, q - (20, 0), 255)

    films = [film(solid()), film(~solid(), extra=clock)]
    watched = [lights.Light("B1", "main", 0, 0, LAMPS), lights.Light("B2", "main", 0, 0, LAMPS, LAMPS[0] - (46, 0))]
    n = len(films[0])
    assert lights.read(watched, [(f, np.ones(n, bool)) for f in films], np.arange(n) / 10, ROSTER)["dark"] == ["B2"]


def test_the_page_names_who_was_away(tmp_path):
    rows = attendance.check(*match({"5"}), ROSTER, light(dark=["B2"]), (0, 3600))
    attendance.save(tmp_path, rows)
    assert json.loads(json.dumps(layers.extras(tmp_path, ["4", "5"])))["away"] == [[1, "missing", rows[0]["why"]]]
    assert attendance.brief(rows) == [{"team": "5", "verdict": "missing", "why": rows[0]["why"]}]


def test_a_failing_check_never_costs_the_match(capsys):
    from web.field.onepass import job

    seen = {"roster": ROSTER, "robots": {}}
    assert job.who_played(None, None, {}, seen, [{"frame_num": 0, "robots": None}], None, 60) is None and "not checked" in capsys.readouterr().out
