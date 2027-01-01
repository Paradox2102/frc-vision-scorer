"""The empty-carpet search, on a drawn field with a drawn robot whose place is known exactly."""
import cv2
import numpy as np
import pytest

from web.field.calibration import CameraCalibration
from web.field.field_model import FieldModel
from web.field.onepass import carpet

RED, BLUE, TEAL = (40, 40, 210), (200, 70, 30), (150, 140, 95)  # BGR, the last as 4322 wears it


@pytest.fixture(scope="module")
def field():
    return FieldModel.load("2026-rebuilt-welded")


@pytest.fixture(scope="module")
def camera():
    """Above the near wall at midfield, as at a real event."""
    eye, pitch = np.array([8.3, -5.0, 3.3]), -0.42
    look = np.array([0, np.cos(pitch), np.sin(pitch)])
    right = np.array([1.0, 0, 0])
    R = np.stack([right, np.cross(look, right), look])
    return CameraCalibration(K=np.array([[1250.0, 0, 960], [0, 1250, 400], [0, 0, 1]]), D=np.zeros(5), rvec=cv2.Rodrigues(R)[0],
                             tvec=(-R @ eye).reshape(3, 1), image_size=(1920, 723), field_season="2026-rebuilt-welded", mode="pinhole",
                             rms_error=0.0, crop_region=(0, 0, 1920, 723))


@pytest.fixture(scope="module")
def ground():
    noise = np.random.default_rng(1).normal(0, 3, (723, 1920, 1))
    return np.clip(np.full((723, 1920, 3), 110.0) + noise, 0, 255).astype(np.uint8)


def draw(picture, camera, xy, colour, bumper=True):
    """A robot as an upright block with a band of bumper colour around its foot. Returns its box."""
    def hull(low, high, half=0.42):
        pts = [(xy[0] + a, xy[1] + b, z) for a in (-half, half) for b in (-half, half) for z in (low, high)]
        uv, ok = camera.project_checked(pts, margin_px=None)
        assert ok.all()
        return cv2.convexHull(uv.astype(np.float32)).astype(np.int32)

    body = hull(0.02, 0.6)
    cv2.fillConvexPoly(picture, body, (60, 60, 60))
    if bumper:
        cv2.fillConvexPoly(picture, hull(0.03, 0.2, 0.46), colour)
        top = hull(0.2, 0.6, 0.38)
        cv2.fillConvexPoly(picture, top, (60, 60, 60))
    x, y, w, h = cv2.boundingRect(body)
    return [x, y, x + w, y + h]


def film(camera, field, ground, places, *, boxes, bumper=lambda i: True, colour=RED):
    """Evidence for a robot at ``places``. ``boxes(i)``: the detector saw it at tick i."""
    grey, found = [], []
    for i, xy in enumerate(places):
        picture = ground.copy()
        box = draw(picture, camera, xy, colour, bumper(i))
        grey.append(carpet.small(picture))
        found.append([box] if boxes(i) else [])
    return carpet.Evidence(carpet.Carpet(camera, field), np.stack(grey), found)


def rows(places, seen, team="1", side="red", source="fused/0"):
    frames = [{"frame_num": 6 * i, "robots": []} for i in range(len(places))]
    for i, xy in enumerate(places):
        if seen(i):
            frames[i]["robots"].append({"team_number": team, "alliance": side, "slot": team, "state": "visible", "source": source, "field_pos": list(map(float, xy))})
    return {"frames": frames, "summary": {}}


def detour(n=60):
    """Out to one side and back: a straight line between the ends misses the middle by 2 m."""
    t = np.linspace(0, 1, n)
    return np.c_[6.5 + 3.5 * t, 3.0 + 2.0 * np.sin(np.pi * t)]


def test_a_robot_is_never_empty_carpet_even_without_its_bumper(camera, field, ground):
    places = detour()
    e = film(camera, field, ground, places, boxes=lambda i: True, bumper=lambda i: False)
    for i in (5, 30, 55):
        empty = e.look(i)
        away = np.hypot(*(e.c.spots - places[i]).T)
        assert not empty[away < 0.3].any()
        assert empty[(away > 2.5) & e.c.open & e.c.free].mean() > 0.95


def test_a_robot_that_stands_still_all_match_does_not_become_the_empty_field(camera, field, ground):
    e = film(camera, field, ground, [(7.0, 3.5)] * 30, boxes=lambda i: True)
    empty = e.look(10)
    assert not empty[np.hypot(*(e.c.spots - (7.0, 3.5)).T) < 0.3].any()


@pytest.mark.parametrize("colour", [RED, BLUE, TEAL, None])
def test_a_missing_robot_is_followed_around_the_empty_carpet(camera, field, ground, colour):
    """Whatever its bumper looks like, or without any."""
    places = detour()
    def seen(i):
        return i < 10 or i >= 50
    e = film(camera, field, ground, places, boxes=seen, bumper=lambda i: colour is not None, colour=colour)
    result = rows(places, seen)
    done = carpet.fill(result, e)
    assert len(done) == 1 and done[0]["ticks"] == [10, 49]
    got = np.array([f["robots"][0]["field_pos"] for f in result["frames"]])
    assert np.hypot(*(got - places).T).max() < 0.6
    assert [f["robots"][0]["state"] for f in result["frames"]] == ["visible"] * 10 + ["estimated"] * 40 + ["visible"] * 10
    assert {f["robots"][0]["source"] for f in result["frames"][10:50]} == {"motion_estimate"}  # never a source of shot credit


def test_a_failure_leaves_the_solved_paths_as_they_were(capsys):
    from web.field.onepass import job

    class Broken:
        def finish(self, solved, seen, trace):
            solved["frames"][0]["robots"].clear()
            raise ValueError("no picture")

    solved = rows([(5.0, 3.0)] * 3, lambda i: True)
    job.fill_gaps(Broken(), solved, {}, [])
    assert [len(f["robots"]) for f in solved["frames"]] == [1, 1, 1]
    assert "Gaps not filled" in capsys.readouterr().out


def test_measured_places_stay_as_they_are(camera, field, ground):
    places = detour()
    e = film(camera, field, ground, places, boxes=lambda i: True)
    off = places + (1.5, 0)  # wrong, but the main camera measured it
    result = rows(off, lambda i: True)
    assert carpet.fill(result, e) == []
    assert np.allclose([f["robots"][0]["field_pos"] for f in result["frames"]], off)


def test_a_corner_place_on_empty_carpet_is_dropped(camera, field, ground):
    places = detour()
    e = film(camera, field, ground, places, boxes=lambda i: True)
    given = places.copy()
    given[20:40] += (1.5, -1.5)  # what a corner camera said
    result = rows(given, lambda i: True)
    done = carpet.fill(result, e, {(i, "1") for i in range(60)})
    assert done[0]["dropped"] == 20
    got = np.array([f["robots"][0]["field_pos"] for f in result["frames"]])
    assert np.hypot(*(got - places).T).max() < 0.6


def test_no_place_inside_a_hub(camera, field, ground):
    from web.field.occlusion import structure_prisms

    hub = structure_prisms(field)[0]
    middle = hub.footprint.mean(0)
    places = np.linspace(middle - (1.8, 0), middle + (1.8, 0), 40)
    e = film(camera, field, ground, [(13.0, 2.0)] * 40, boxes=lambda i: True, colour=BLUE)
    result = rows(places, lambda i: i < 2 or i > 37)
    carpet.fill(result, e)
    path = np.array([f["robots"][0]["field_pos"] for f in result["frames"]])[5:35]
    assert not any(cv2.pointPolygonTest(hub.footprint.astype(np.float32), tuple(map(float, p)), False) > 0 for p in path)


def test_a_place_behind_a_wall_is_not_empty_carpet(camera, field, ground):
    """A wall in front of the near side never changes either. A robot a corner camera sees there is not dropped."""
    far = np.linspace((4.0, 5.0), (13.0, 5.0), 60)
    near = (8.0, 2.0)
    (wall,) = camera.project_checked([(*near, 0.75)], margin_px=None)[0][:, 1]
    grey, boxes = [], []
    for i in range(60):
        picture = ground.copy()
        boxes.append([draw(picture, camera, far[i], BLUE)])
        draw(picture, camera, near, RED)
        picture[int(wall):] = 90
        grey.append(carpet.small(picture))
    assert max(b[0][3] for b in boxes) < wall  # the other robot is in plain view
    e = carpet.Evidence(carpet.Carpet(camera, field), np.stack(grey), boxes)
    result = rows([near] * 60, lambda i: True)
    assert carpet.fill(result, e, {(i, "1") for i in range(60)}) == []
    assert e.in_sight[np.hypot(*(e.c.spots - far[30]).T).argmin()]


def test_a_robot_just_behind_the_hub_stays_near_its_dropped_place(camera, field, ground):
    """The corner camera put it on bare carpet beside the hub for half the match. It is not sent across the field."""
    from web.field.occlusion import structure_prisms

    hub = structure_prisms(field)[0].footprint
    true = np.array([hub[:, 0].mean(), hub[:, 1].max() + 0.6])
    given = np.array([hub[:, 0].min() - 0.5, hub[:, 1].max() + 0.3])
    passing = np.linspace((2.0, 2.0), (7.0, 7.0), 12)  # others drive over that carpet, so it is known to be in view
    pictures, boxes = [], [[] for _ in range(80)]
    for i in range(80):
        picture = ground.copy()
        if 60 <= i < 72:
            boxes[i] = [draw(picture, camera, passing[i - 60], BLUE)]
        pictures.append(carpet.small(picture))
    e = carpet.Evidence(carpet.Carpet(camera, field), np.stack(pictures), boxes)
    result = rows([given] * 80, lambda i: 10 <= i < 50)
    carpet.fill(result, e, {(i, "1") for i in range(11, 49)})
    got = np.array([next(r for r in f["robots"])["field_pos"] for f in result["frames"]])[15:45]
    assert np.hypot(*(got - true).T).max() < 1.7


def test_it_is_on_unless_it_is_turned_off(monkeypatch):
    monkeypatch.delenv("ONEPASS_CARPET", raising=False)
    assert carpet.wanted()
    monkeypatch.setenv("ONEPASS_CARPET", "0")
    assert not carpet.wanted()
