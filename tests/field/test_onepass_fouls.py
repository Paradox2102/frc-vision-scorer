"""Foul calls from the scoreboard, and what the paths say about their cause."""

import json

import numpy as np
import pytest

from web.field.onepass import fouls, layers

ROSTER = {"254": "red", "1678": "red", "971": "red", "3128": "blue", "2910": "blue", "4414": "blue"}
FPS = 30.0
PERIODS = [{"label": "auto", "start_frame": 0, "end_frame": 600, "start_seconds": 20, "end_seconds": 0, "true_start_frame": 0},
           {"label": "teleop", "start_frame": 690, "end_frame": 4890, "start_seconds": 140, "end_seconds": 0, "true_start_frame": 690}]
HOME = {"254": (13, 1), "1678": (13, 3), "971": (13, 7), "3128": (3, 1), "2910": (3, 3), "4414": (3, 7)}


def frames(moves=None, seconds=166):
    """Ten pictures a second. ``moves`` {team: function of the video second -> (x, y), or None for its usual place}."""
    moves = moves or {}
    return [{"frame_num": i * 3, "robots": [{"team_number": t, "state": "visible", "field_pos": list(moves.get(t, lambda s: None)(i / 10) or p)}
                                           for t, p in HOME.items()]} for i in range(seconds * 10)]


def shown(*changes, seconds=166):
    """Two readings a second of a gap that takes each new value at its (second, value)."""
    return [(i, next((v for t, v in reversed(changes) if i / 10 >= t), 0)) for i in range(0, seconds * 10, 5)]


def result(red=0, blue=0, red_auto=0, blue_auto=0):
    return {s: {"foulPoints": p, "minorFoulCount": 0, "majorFoulCount": 0, "autoTowerPoints": a} for s, p, a in (("red", red, red_auto), ("blue", blue, blue_auto))}


def read(gaps, moves=None, breakdown=None):
    return fouls.read(gaps, frames(moves), ROSTER, PERIODS, FPS, breakdown)


def test_a_rise_counts_when_it_lasts():
    gaps = [(t / 2, v) for t, v in enumerate([0, 0, 3, 0, 5, 0, 0, 5, 5, 5, 5, 7, 5, 20, 20, 20, 20, 500, 20])]
    assert fouls.rises(gaps) == [(3.5, 5), (6.5, 15)]  # a rolling digit, one lone 5 and a misread are none


def test_the_other_alliance_committed_the_foul():
    doc = read({"red": shown((60, 5)), "blue": []})
    call, = doc["calls"]
    assert (call["alliance"], call["given_to"], call["points"], call["t"]) == ("blue", "red", 5, 60.0)
    assert call["period"] == "teleop" and call["cause"] is None
    assert doc["live"] == {"red": 5, "blue": 0} and doc["official"] is None


def test_a_call_the_referee_takes_back_is_kept_but_not_counted():
    doc = read({"red": shown((60, 15), (80, 0)), "blue": []})
    assert [(c["points"], c["withdrawn"]) for c in doc["calls"]] == [(15, 80.0)]
    assert doc["live"]["red"] == 0


def tower(team, start, end):
    """The team's robot stands at its own tower. Red's is the mirror of blue's."""
    x, y = (1.2, 3.96) if ROSTER[team] == "blue" else (fouls.LENGTH - 1.2, fouls.WIDTH - 3.96)
    return lambda s: (x, y) if start <= s < end else None


@pytest.mark.parametrize("victim, robot", [("3128", "254"), ("254", "3128")])
def test_touching_a_robot_at_its_tower_in_the_last_30_seconds(victim, robot):
    x, y = tower(victim, 0, 1)(0)
    near = lambda s: (x, y + 1.0) if 140 <= s < 142 else None  # noqa: E731
    given = ROSTER[victim]
    doc = read({given: shown((148, 15))}, {victim: tower(victim, 135, 160), robot: near})
    cause = doc["calls"][0]["cause"]
    assert (cause["rule"], cause["robot"], cause["other"], cause["from"]) == ("G420", robot, victim, 140.0)
    # The victim's own alliance is not to blame, a minor foul is another rule, and long afterwards it is no explanation.
    assert read({fouls.OTHER[given]: shown((148, 15))}, {victim: tower(victim, 135, 160), robot: near})["calls"][0]["cause"] is None
    assert read({given: shown((148, 5))}, {victim: tower(victim, 135, 160), robot: near})["calls"][0]["cause"] is None
    assert read({given: shown((163.5, 15))}, {victim: tower(victim, 135, 160), robot: near})["calls"][0]["cause"] is None


def test_the_same_touch_earlier_in_the_match_is_allowed():
    x, y = tower("3128", 0, 1)(0)
    doc = read({"blue": shown((90, 15))}, {"3128": tower("3128", 70, 100), "254": lambda s: (x, y + 1.0) if 80 <= s < 84 else None})
    assert doc["calls"][0]["cause"] is None


def test_over_the_centre_line_in_auto():
    doc = read({"red": shown((22, 15))}, {"3128": lambda s: (9.2, 4) if 10 <= s < 12 else None})
    assert doc["calls"][0]["cause"]["rule"] == "G403" and doc["calls"][0]["cause"]["robot"] == "3128"
    assert read({"red": shown((22, 15))}, {"3128": lambda s: (8.4, 4) if 10 <= s < 12 else None})["calls"][0]["cause"] is None  # bumpers still on the line
    assert read({"red": shown((60, 15))}, {"3128": lambda s: (9.2, 4) if 40 <= s < 50 else None})["calls"][0]["cause"] is None  # allowed in teleop


def test_a_climb_in_auto_is_not_a_foul():
    at_tower = {"2910": tower("2910", 14, 40)}
    assert read({"blue": shown((21, 15))}, breakdown=result(blue_auto=15))["calls"] == []  # the official result knows
    guessed = read({"blue": shown((21, 15))}, at_tower)
    assert guessed["calls"] == [] and guessed["climbs"] == [{"t": 21.0, "alliance": "blue", "points": 15}]
    assert len(read({"blue": shown((21, 15))})["calls"]) == 1  # hardly any robot climbs, so without one at the tower it is a foul
    assert len(read({"blue": shown((21, 15))}, at_tower, result(blue=15))["calls"]) == 1
    both = read({"blue": shown((21, 30))}, breakdown=result(blue=15, blue_auto=15))
    assert [c["points"] for c in both["calls"]] == [15] and len(both["climbs"]) == 1


def test_guessed_positions_blame_nobody():
    rows = frames({"3128": tower("3128", 135, 160), "254": lambda s: (1.2, 4.9) if 140 <= s < 142 else None})
    for f in rows:
        for r in f["robots"]:
            if r["team_number"] == "254":
                r["state"] = "coasting"
    assert fouls.read({"blue": shown((148, 15))}, rows, ROSTER, PERIODS, FPS)["calls"][0]["cause"] is None


def test_scoreboard_compares_two_numbers_of_the_same_picture():
    from web.field.onepass.job import Scoreboard

    board = Scoreboard({}, 1080, None, {}, 60)
    assert board.gaps() is None  # no ball counter in this broadcast
    board.bars = {"red": (0, 0, 1, 1), "blue": (0, 0, 1, 1)}
    now = lambda v: board.pool.submit(lambda: v)  # noqa: E731
    board.counts = [(10, "red", now(40)), (10, "blue", now(7)), (15, "red", now(None)), (15, "blue", now(9)), (16, "red", now(44))]
    board.totals = [(10, "red", now(45)), (10, "blue", now(7)), (15, "red", now(47)), (15, "blue", now(None))]
    assert board.gaps() == {"red": [(10, 5)], "blue": [(10, 0)]}
    board.close()


def test_the_page_gets_the_calls(tmp_path):
    x, y = tower("3128", 0, 1)(0)
    doc = read({"blue": shown((60, 5), (148, 20))}, {"3128": tower("3128", 135, 160), "254": lambda s: (x, y + 1) if 140 <= s < 142 else None}, result(blue=35))
    fouls.save(tmp_path, doc)
    stored = json.loads((tmp_path / fouls.FILENAME).read_text())
    assert stored == doc and [p.name for p in tmp_path.iterdir()] == [fouls.FILENAME]
    page = layers.called(stored, list(ROSTER))
    assert [f[3] for f in page["fouls"]] == [5, 15] and page["fouls"][0][5] is None
    assert page["fouls"][1][5][:3] == [0, 3, "G420"]
    assert page["foul_points"] == {"live": {"red": 0, "blue": 20}, "official": {"red": 0, "blue": 35}}
    assert not any(isinstance(v, np.generic) for c in doc["calls"] for v in c.values())


def test_no_official_result_is_no_error(monkeypatch):
    import asyncio

    from web import tba

    monkeypatch.setattr(tba, "load_local_event", lambda key: None)
    monkeypatch.setattr(tba, "get_api_key", lambda: "")
    assert asyncio.run(tba.get_breakdown("2026cur_qm84")) is None  # no key
    monkeypatch.setattr(tba, "load_local_event", lambda key: {"matches": [{"key": "2026sim_qm1", "score_breakdown": result(red=5)}]})
    assert fouls.official(asyncio.run(tba.get_breakdown("2026sim_qm1")))["red"]["points"] == 5
    assert fouls.official(asyncio.run(tba.get_breakdown("2026sim_qm2"))) is None
    assert fouls.official({"red": {"totalPoints": 80}, "blue": {}}) is None  # another year's breakdown


def sign(kind, a, b, strength=4.0, swings=0, box=(100, 50, 160, 200)):
    return {"kind": kind, "from": a, "to": b, "strength": strength, "swings": swings, "box": list(box)}


def joined(gaps, signs, moves=None, breakdown=None, told=None):
    return fouls.read(gaps, frames(moves), ROSTER, PERIODS, FPS, breakdown, signs, told)


def test_a_signal_right_before_the_points_confirms_the_call():
    doc = joined({"red": shown((60, 5))}, [sign("signal", 57.4, 58.4, 2.6), sign("signal", 57.9, 58.6, 3.5, box=(900, 50, 960, 200))])
    signal = doc["calls"][0]["signal"]
    assert signal["from"] == 57.4 and len(signal["boxes"]) == 2  # two officials, one signal
    assert doc["signals"] == []
    twice = joined({"red": shown((60, 5))}, [sign("signal", 57.4, 58.4), sign("signal", 57.6, 58.5, box=(95, 20, 170, 205))])
    assert len(twice["calls"][0]["signal"]["boxes"]) == 1  # the same official, found twice
    assert joined({"red": shown((60, 5))}, [sign("signal", 40, 41)])["calls"][0]["signal"] is None


def test_a_signal_without_points_must_be_strong():
    signs = [sign("signal", 40, 41, 2.6), sign("signal", 80, 81, 3.4), sign("signal", 120, 121, 4.5)]
    assert [e["from"] for e in joined({"red": []}, signs)["signals"]] == [120]
    doc = joined({"red": []}, signs[:2], breakdown=result(red=15))  # somebody must have signalled this one
    assert [e["from"] for e in doc["signals"]] == [80]
    assert doc["official"]["red"]["points"] - doc["live"]["red"] == 15  # entered after the match, so only the signal knows when


def test_a_counted_pin_names_the_two_robots_and_who_held():
    together = {"3128": lambda s: (5, 4) if 50 <= s < 62 else None, "254": lambda s: (5.9, 4) if 50 <= s < 62 else None}
    count = sign("count", 52, 57, swings=5)
    doc = joined({"red": shown((60, 5))}, [count], together)
    cause = doc["calls"][0]["cause"]
    assert (cause["rule"], cause["robot"], cause["other"]) == ("G418", "3128", "254")  # blue fouled, so blue held
    assert doc["counts"][0]["robots"]["metres"] == 0.9 and doc["counts"][0]["calls"] == [60.0]
    alone = joined({"red": []}, [count], together)
    assert alone["counts"][0]["robots"]["red"] == "254" and "calls" not in alone["counts"][0]
    assert joined({"red": shown((60, 5))}, [count])["calls"][0]["cause"]["robot"] is None  # counted, but nobody was close


def test_the_station_light_of_a_blamed_robot():
    x, y = tower("3128", 0, 1)(0)
    moves = {"3128": tower("3128", 135, 160), "254": lambda s: (x, y + 1.0) if 140 <= s < 142 else None}
    told = {"stations": {"R1": {"team": "254", "states": [(0.0, 130.0, "connected"), (130.0, 166.0, "lost connection")]}}, "events": []}
    assert joined({"blue": shown((148, 15))}, [], moves, told=told)["calls"][0]["cause"]["light"] == "lost connection"
    told["stations"]["R1"]["states"] = [(0.0, 166.0, "connected")]
    assert joined({"blue": shown((148, 15))}, [], moves, told=told)["calls"][0]["cause"]["light"] is None


def test_the_page_gets_signals_and_counts():
    doc = joined({"red": shown((60, 5))}, [sign("signal", 57, 58), sign("signal", 90, 91), sign("count", 30, 34, swings=4)])
    page = layers.called(json.loads(json.dumps(doc)), list(ROSTER))
    assert page["fouls"][0][6] == [57, 1] and page["flags"] == [[90, 91, 1]] and page["counted"] == [[30, 34, 4, -1, -1, 0]]
    assert sorted(o[2] for o in page["officials"]) == ["count", "signal", "signal"]
    old = {k: v for k, v in doc.items() if k not in ("signals", "counts")}
    assert layers.called({**old, "calls": [{k: v for k, v in c.items() if k != "signal"} for c in old["calls"]]}, list(ROSTER))["flags"] == []  # replays from before
