"""Shots a robot cannot have fired, and who gets their points."""

import gzip
import json

import numpy as np
import pytest

from web.field.onepass import attendance, credit, lights, points

TIMES = np.arange(600) / 10
ROSTER = {"1": "blue", "2": "blue", "3": "red"}


def firing(*spells):
    """[ticks, 2] with 3 balls a second at the hub during each (start, end) in seconds."""
    out = np.zeros((600, 2))
    for a, b in spells:
        out[a * 10:b * 10, 0] = 0.3
    return out


def event(team="1", kind=lights.LOST, t0=20.0, t1=40.0, verdict="agree"):
    return {"events": [{"team": team, "kind": kind, "t0": t0, "t1": t1, "verdict": verdict}]}


@pytest.mark.parametrize("kind", [lights.LOST, lights.ESTOP, lights.ASTOP])
def test_nobody_fires_without_a_connection_or_after_a_stop(kind):
    rates = {"1": firing((10, 15), (25, 30)), "2": firing((25, 30))}
    out, gone = credit.able(rates, TIMES, event(kind=kind))
    assert out["1"][:, 0].sum() == pytest.approx(15) and out["1"][200:400].sum() == 0
    assert gone == {"1": {"hub": 15.0, "elsewhere": 0.0}}
    assert np.array_equal(out["2"], rates["2"])
    assert rates["1"][250, 0] == 0.3  # the estimate itself is left alone


def test_two_losses_of_one_robot_add_up():
    told = {"events": [*event(t0=10.0, t1=20.0)["events"], *event(t0=30.0, t1=40.0)["events"]]}
    assert credit.able({"1": firing((0, 60))}, TIMES, told)[1] == {"1": {"hub": 60.0, "elsewhere": 0.0}}


def test_a_light_is_not_believed_while_the_robot_was_seen_driving():
    rates = {"1": firing((25, 30))}
    out, gone = credit.able(rates, TIMES, event(verdict="against"))
    assert np.array_equal(out["1"], rates["1"]) and gone == {}
    assert credit.able(rates, TIMES, event(verdict="open"))[1]  # nobody saw it, so the light decides


@pytest.mark.parametrize("verdict,fires", [(attendance.MISSING, False), (attendance.UNSEEN, False), (attendance.STOOD, False), (attendance.UNNAMED, True)])
def test_a_robot_that_did_not_play_fired_nothing(verdict, fires):
    out, _ = credit.able({"1": firing((5, 8))}, TIMES, None, [{"team": "1", "verdict": verdict}])
    assert (out["1"].sum() > 0) == fires


def test_without_lights_or_absences_nothing_changes():
    rates = {"1": firing((5, 8))}
    rates["1"][300:] = np.nan  # where nobody saw it
    for told, absent in ((None, None), ({"events": []}, []), (event("9"), [{"team": "9", "verdict": attendance.MISSING}])):
        out, gone = credit.able(rates, TIMES, told, absent)
        assert np.array_equal(out["1"], rates["1"], equal_nan=True) and gone == {}


def test_the_points_go_to_the_partner_who_did_fire():
    rates = {"1": firing((25, 30)), "2": firing((25, 30)), "3": firing()}  # one dead robot beside one that scores
    score, scores = 0, []
    for i in range(600):
        score += int(280 <= i < 330 and i % 4 == 0)
        scores.append({"blue": score, "red": 0})

    def shared(r):
        side = points.credit({t: v[:, 0] for t, v in r.items()}, scores, ROSTER, balls=scores)[0]["blue"]
        return dict(zip(side["teams"], side["given"].sum(1), strict=True)), side["uncredited"]

    before, _ = shared(rates)
    after, nobody = shared(credit.able(rates, TIMES, event())[0])
    assert before["1"] > 3 and after["1"] == 0 and after["2"] > before["2"] + 3 and nobody < 2


def test_the_document_says_what_was_left_out():
    frames = [{"frame_num": i * 6, "robots": [{"team_number": t, "alliance": s, "state": "visible", "field_pos": [4.0, 4.0]} for t, s in ROSTER.items()]} for i in range(600)]
    periods = [{"label": "auto", "start_frame": 0, "end_frame": 1200, "start_seconds": 20, "end_seconds": 0}, {"label": "teleop", "start_frame": 1200, "end_frame": 3600, "start_seconds": 140, "end_seconds": 100}]
    rates, gone = credit.able({t: firing((25, 30)) for t in ROSTER}, TIMES, event())
    doc = credit.document(rates, frames, [{"red": 0, "blue": 0}] * 600, ROSTER, periods, 60, ids={}, impossible=gone)
    assert json.loads(gzip.decompress(gzip.compress(json.dumps(doc).encode())))["impossible"] == gone
    assert sum(doc["shots"]["hub"]["1"]) == 0 and sum(doc["shots"]["hub"]["2"]) > 10
