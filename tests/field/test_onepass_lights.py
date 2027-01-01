"""The lights over the driver stations, on drawn pictures with the traps that real recordings had."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from web.field.onepass import calls, layers, lights

RATE = 10
ROSTER = {"1": "red", "2": "red", "3": "red", "4": "blue", "5": "blue", "6": "blue"}
LAMPS = np.array([[44.0, 38.0], [44.5, 45.0], [45.0, 52.0]])


def dot(picture, at, level, size=3):
    y, x = np.mgrid[:lights.SIZE, :lights.SIZE]
    picture[np.hypot(x - at[0], (y - at[1]) * 1.4) <= size] = level


def film(lit, amber=None, *, off=(0, 0), nudge=None, level=250, ground=70, extra=None, seed=0):
    """A match of cuts. ``lit`` and ``amber`` say per picture which lamps are on, ``off`` how wrong the camera is."""
    rng, out = np.random.default_rng(seed), []
    for i, on in enumerate(lit):
        level_now, ground_now = (v[i] if np.ndim(v) else v for v in (level, ground))
        p = np.full((lights.SIZE, lights.SIZE), ground_now, np.float32)
        move = np.array(off) + (nudge[1] if nudge and i >= nudge[0] else (0, 0))
        for q in LAMPS[:2] if on else ():
            dot(p, q + move, level_now)
        if amber is not None and amber[i]:
            dot(p, LAMPS[2] + move, level_now)
        if extra:
            extra(p, i, move)
        out.append(np.clip(p + rng.normal(0, 3, p.shape), 0, 255).astype(np.uint8))
    return np.stack(out)


def solid(seconds=160):
    return np.ones(seconds * RATE, bool)


def blink(lit, a, b):
    lit = lit.copy()
    for i in range(a * RATE, b * RATE):
        lit[i] = ((i - a * RATE) // RATE) % 2 == 1
    return lit


def told(films, stations=("B1", "B2", "B3")):
    watched = [lights.Light(s, "main", 0, 0, LAMPS) for s in stations]
    n = len(films[0])
    return lights.read(watched, [(f, np.ones(n, bool)) for f in films], np.arange(n) / RATE, ROSTER)


def test_a_lost_connection_has_a_start_an_end_and_a_team():
    out = told([film(solid()), film(blink(solid(), 60, 90))], ("B1", "B2"))
    assert out["stations"]["B1"]["states"] == [(0.0, 160.0, lights.FINE)]
    (e,) = out["events"]
    assert (e["team"], e["side"], e["kind"], e["lasted"]) == ("5", "blue", lights.LOST, False)
    assert abs(e["t0"] - 60) < 1.2 and abs(e["t1"] - 90) < 1.2
    assert out["unseen"] == ["B3", "R1", "R2", "R3"]


def test_a_loss_begins_with_its_first_dark_moment():
    lit = blink(solid(), 61, 91)
    lit[600:604] = False  # the field's beat was already running when the connection broke
    (e,) = told([film(lit)], ("B1",))["events"]
    assert abs(e["t0"] - 60) < 0.15


def test_an_emergency_stop_is_one_lamp_going_out_as_the_other_comes_on():
    lit = solid()
    lit[1000:] = False
    (e,) = told([film(lit, ~lit)], ("R3",))["events"]  # alone on its wall, where the lower lamp and the amber one also look like a pair
    assert (e["team"], e["kind"], e["lasted"]) == ("3", lights.ESTOP, True) and abs(e["t0"] - 100) < 0.5


def test_something_bright_below_a_covered_light_is_no_emergency_stop():
    lit, shirt = solid(), np.ones(1600, bool)
    lit[900:1100] = False
    shirt[:600] = False  # it was there long before the light went out of sight
    assert told([film(lit, shirt)], ("B1",))["events"] == []


def test_people_and_balls_in_front_of_a_light_are_not_a_lost_connection():
    lit = solid()
    for a, n in ((200, 3), (420, 4), (600, 25), (640, 60), (900, 7), (1300, 130)):
        lit[a:a + n] = False
    out = told([film(lit)], ("B1",))
    assert out["events"] == [] and any(what == lights.HIDDEN for *_, what in out["stations"]["B1"]["states"])


def test_somebody_in_front_does_not_split_a_lost_connection():
    lit = blink(solid(), 50, 120)
    lit[800:850] = False
    assert len(told([film(lit)], ("B1",))["events"]) == 1
    lit = blink(blink(solid(), 30, 50), 56, 80)  # but coming back for six seconds does
    assert len(told([film(lit)], ("B1",))["events"]) == 2


def test_a_covered_light_does_not_settle_on_the_clock_beside_it():
    def clock(p, i, move):  # the colon of 1:23 is a pair of dots too
        for q in LAMPS[:2]:
            dot(p, q + move - (20, 0), 255)

    out = told([film(solid(), off=(3, -2)), film(~solid(), off=(3, -2), extra=clock)], ("B1", "B2"))
    assert list(out["stations"]) == ["B1"] and "B2" in out["unseen"]


def test_a_light_is_found_although_the_camera_fits_badly_at_the_edge():
    out = told([film(blink(solid(), 60, 90), off=(-28, 2)), film(solid(), off=(-24, 2))], ("B1", "B2"))
    assert list(out["stations"]) == ["B1", "B2"] and [e["station"] for e in out["events"]] == ["B1"]


def test_a_nudged_camera_and_a_new_exposure_lose_nothing():
    level, ground = np.full(1600, 160.0), np.full(1600, 15.0)
    level[700:], ground[700:] = 245, 40
    out = told([film(blink(solid(), 130, 150), nudge=(900, (-4, 3)), level=level, ground=ground)], ("B1",))
    assert [what for *_, what in out["stations"]["B1"]["states"]] == [lights.FINE, lights.LOST, lights.FINE]


def test_a_picture_without_lamps_says_nothing():
    out = told([film(~solid()), film(~solid(), ground=200)], ("B1", "R1"))
    assert out["stations"] == {} and out["events"] == [] and len(out["unseen"]) == 6


def camera():
    from web.field.calibration import CameraCalibration

    eye, look = np.array([8.27, -6.0, 3.6]), np.array([8.27, 5.0, 0.6])
    z = (look - eye) / np.linalg.norm(look - eye)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    import cv2

    turn = np.stack([x, np.cross(z, x), z])
    return CameraCalibration(K=np.array([[900.0, 0, 960], [0, 900, 350], [0, 0, 1]]), D=np.zeros(5), rvec=cv2.Rodrigues(turn)[0], tvec=(-turn @ eye).reshape(3, 1),
                             image_size=(1920, 700), crop_region=(0, 0, 1920, 700), field_season="2026-rebuilt-welded", mode="pinhole")


def test_lights_are_looked_for_where_the_field_has_them():
    cam = camera()
    found = {q.station: q for q in lights.places({"main": cam})}
    assert {"B1", "R3"} <= set(found)  # both far ends. Red counts the other way round
    u, v = cam.field_to_image(lights.spots("B1", lights.ALONG["2026"], 16.541, 8.069)[0])
    q = found["B1"]
    assert np.allclose(q.lamps[0] + (q.x, q.y), (u, v))
    hidden = lights.places({"main": cam}, hide=[(int(u) - 40, int(v) - 20, 80, 40)])
    assert "B1" not in {q.station for q in hidden}
    cam.field_season = "2025-reefscape-welded"
    assert lights.places({"main": cam}) == []


def test_the_watch_cuts_during_the_pass_and_reads_afterwards():
    cam = camera()
    watch = lights.Watch({"main": cam})
    lit = blink(solid(60), 20, 40)
    for i in range(len(lit)):
        p = np.full((1080, 1920, 3), 60, np.uint8)
        for q in watch.lights:
            for lamp in q.lamps[:2] if lit[i] or q.station != "B1" else ():
                x, y = (lamp + (q.x, q.y)).round().astype(int)
                p[y - 2:y + 3, x - 2:x + 3] = (255, 200, 120)
        watch.tap(i, i * 6, p)
    out = watch.finish(60, ROSTER)
    assert [(e["station"], e["kind"]) for e in out["events"]] == [("B1", lights.LOST)] and abs(out["events"][0]["t0"] - 20) < 1.2
    assert not watch.rows


def test_the_lights_going_out_at_the_buzzer_do_not_end_a_lost_connection():
    watch = lights.Watch({"main": camera()})
    lit = blink(solid(60), 30, 55)
    for i in range(600):
        on, p = lit[i] and i < 550, np.full((1080, 1920, 3), 60, np.uint8)
        for q in watch.lights:
            for lamp in q.lamps[:2] if on else ():
                x, y = (lamp + (q.x, q.y)).round().astype(int)
                p[y - 2:y + 3, x - 2:x + 3] = 250
        watch.tap(i, i * 6, p)
    (e, *_) = watch.finish(60, ROSTER, (1.0, 55.0))["events"]
    assert e["lasted"] and e["t1"] <= 55.1


def told_by_hand():
    return {"version": 1, "unseen": [], "stations": {"B1": {"team": "4", "side": "blue", "camera": "main", "score": 130.0, "states": [(0.0, 20.0, lights.FINE), (20.0, 40.0, lights.LOST)]}},
            "events": [{"station": "B1", "team": "4", "side": "blue", "kind": lights.LOST, "t0": 20.0, "t1": 40.0, "lasted": True}]}


@pytest.mark.parametrize("where,verdict", [(lambda t: (5.0, 5.0), "agree"), (lambda t: (5.0 + 2 * min(max(t - 30, 0), 1), 5.0), "agree"), (lambda t: (2 + (t * 2) % 8, 5.0), "against"), (lambda t: None, "open")])
def test_events_are_checked_against_the_paths(where, verdict):
    frames = [{"frame_num": i * 6, "robots": [{"team_number": "4", "state": "visible", "field_pos": where(i / RATE)}] if where(i / RATE) else []} for i in range(400)]
    out = lights.compare(told_by_hand(), calls.Seen(frames, 60, {"4": "blue"}))
    assert out["events"][0]["verdict"] == verdict


def test_calls_and_the_page_get_the_lights(tmp_path):
    out = told_by_hand()
    assert lights.during(out, "4", 25, 30) == lights.LOST and lights.during(out, "4", 5, 10) == lights.FINE and lights.during(out, "9", 5, 10) is None
    heard = {"words": [], "sentences": [], "calls": [{"t0": 24.0, "t1": 26.0, "team": "4", "side": "blue", "type": "dead", "quote": "4 is not moving", "weak": False}]}
    frames = [{"frame_num": i * 6, "robots": [{"team_number": "4", "state": "visible", "field_pos": (5.0, 5.0)}]} for i in range(400)]
    assert calls.save(tmp_path, heard, frames, 60, {"4": "blue"}, lights=out)["calls"][0]["light"] == lights.LOST
    lights.save(tmp_path, lights.compare(out, calls.Seen(frames, 60, {"4": "blue"})))
    page = json.loads(json.dumps(layers.extras(tmp_path, ["4", "5"])))
    assert page["lights"] == [[0, 20.0, 40.0, lights.LOST, "agree", "robot did not drive", 1]] and page["lit"] == [0]
    assert page["calls"][0][-1] == lights.LOST


def test_a_failing_reader_never_costs_the_match(capsys):
    from web.field.onepass import job

    def broken(*_):
        raise ValueError("no")

    assert job.station_lights(SimpleNamespace(finish=broken), [], 60, ROSTER) is None and "not read" in capsys.readouterr().out
    assert job.station_lights(None, [], 60, ROSTER) is None
    assert job.watch_lights({}, None, {}, None) is None and "No station lights" in capsys.readouterr().out
