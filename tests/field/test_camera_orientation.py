"""Broadcast orientation belongs to a recording and a panel, not an event."""

import json

import cv2
import numpy as np
import pytest

from web.field import camera_orientation as co
from web.field.composite_layout import CameraLayout
from web.field.field_model import FieldModel


@pytest.fixture(scope="module")
def field():
    return FieldModel.load("2026-rebuilt-welded")


def _marker(tid, size):
    family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    return cv2.aruco.generateImageMarker(family, tid, size)[::-1, ::-1, None]


def _composite():
    frame = np.full((300, 320, 3), 255, np.uint8)
    frame[:20, :77] = 46  # scoreboard
    frame[45:125, 90:170] = _marker(8, 80)
    frame[180:260, 30:110] = _marker(27, 80)
    frame[180:260, 200:280] = _marker(8, 80)
    # A manually ordered layout with both corners on opposite screen sides.
    layout = {
        name: CameraLayout(name, crop, ())
        for name, crop in (
            ("main", (0, 20, 320, 140)),
            ("corner_left", (160, 160, 160, 140)),
            ("corner_right", (0, 160, 160, 140)),
        )
    }
    return frame, layout


@pytest.mark.parametrize("flips", [(), ("main",), ("corner_left",), ("main", "corner_right")])
def test_independent_panels(field, flips):
    canonical, layout = _composite()
    frame = canonical.copy()
    for name in flips:
        x, y, w, h = layout[name].crop
        frame[y : y + h, x : x + w] = canonical[y : y + h, x : x + w][:, ::-1]
    raw = frame.copy()
    report = co.inspect_frames([frame, frame.copy()], layout, field)
    assert np.array_equal(frame, raw)
    for name in layout:
        assert report[name]["status"] == ("mirrored" if name in flips else "normal")
    video = co.oriented("test", json.loads(json.dumps(report)))
    if flips:
        np.testing.assert_array_equal(video.apply(frame), canonical)
    else:
        assert video == "test"


def test_guard_against_one_read_switch_and_graphics(field):
    frame, layout = _composite()
    main = layout["main"]
    mirrored = frame[:, ::-1]
    masked = CameraLayout("main", main.crop, ((130, 20, 120, 100),))
    for frames, view, status in (
        ([], main, "unknown"),
        ([mirrored], main, "unknown"),
        ([mirrored, mirrored, frame], main, "conflict"),
        ([mirrored, mirrored], masked, "unknown"),
    ):
        report = co.inspect_frames(frames, {"main": view}, field)
        assert report["main"]["status"] == status
        assert co.oriented("test", report) == "test"


@pytest.mark.parametrize("name", ["corner_left", "main"])
def test_recover_washed_out_or_soft_tags_without_double_voting(field, name):
    panel = CameraLayout(name, (0, 0, 128, 128), ())
    layout = {name: panel}
    frame = np.full((128, 128, 3), 255, np.uint8)
    frame[20:44, 24:48] = _marker(27, 24)
    if name == "main":
        weak = cv2.GaussianBlur(frame, (11, 11), 1.5)
    else:
        weak = np.maximum(frame, 251)
    mirrored = weak[:, ::-1]
    raw = mirrored.copy()
    single = co.inspect_frames([mirrored], layout, field)[name]
    assert single["status"] == "unknown"
    assert single["enhanced_frames"] == single["mirrored_votes"] == 1
    decision = co.inspect_frames([mirrored, mirrored.copy()], layout, field)[name]
    assert decision["status"] == "mirrored" and decision["tag_ids"] == [27]
    # Two confident reads later in the match must not hide a faint opposing read.
    mixed = co.inspect_frames([mirrored, frame, frame], layout, field)[name]
    assert mixed["status"] == "conflict"
    np.testing.assert_array_equal(mirrored, raw)


def _hubs(pairs):
    frame = np.zeros((160, 640, 3), np.uint8)
    for x, pair in zip((80, 480), pairs):
        for tid in pair:
            frame[57:79, x - 3 : x + 19] = 255
            frame[60:76, x : x + 16] = _marker(tid, 16)
            x += 34
    return cv2.GaussianBlur(frame, (7, 7), 1.3)


@pytest.mark.parametrize("pairs", [((27, 18), (5, 8)), ((11, 2), (21, 24))])
def test_undecodable_hubs_both_sidelines(field, pairs):
    main = {"main": CameraLayout("main", (0, 0, 640, 160), ())}
    frame = _hubs(pairs)
    for sample, status in ((frame, "normal"), (frame[:, ::-1], "mirrored")):
        decision = co.inspect_frames([sample, sample], main, field)["main"]
        assert decision["method"] == "hub_patterns"
        assert not decision["tag_ids"]
        assert decision["status"] == status
    for invalid in (_hubs(pairs[:1]), _hubs((pairs[1], pairs[0]))):
        assert co._hub_votes([invalid, invalid]) == [0, 0]


def test_replay_reads_and_sparse_retrieval_use_recorded_decision(tmp_path, field):
    canonical, layout = _composite()
    raw = canonical.copy()
    raw[20:160] = canonical[20:160, ::-1]
    path = tmp_path / "match.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 300))
    assert writer.isOpened()
    for _ in range(12):
        writer.write(raw)
    writer.release()
    report = co.inspect_video(path, layout, field.season)
    assert report["main"]["status"] == "mirrored"
    source = co.open_capture(co.oriented(path, None))
    replay = co.open_capture(co.oriented(path, report))
    try:
        for sparse in (False, True):
            ok, expected = source.read()
            assert ok
            expected[20:160] = expected[20:160, ::-1].copy()
            if sparse:
                assert replay.grab()
                ok, frame = replay.retrieve()
            else:
                ok, frame = replay.read()
            assert ok
            np.testing.assert_array_equal(frame, expected)
    finally:
        source.release()
        replay.release()


def test_broadcast_masks_and_overlapping_divider_do_not_move():
    raw = np.arange(12 * 8 * 3, dtype=np.uint8).reshape(8, 12, 3)
    expected = raw.copy()
    expected[:5] = raw[:5, ::-1]
    expected[1:3, :2] = raw[1:3, :2]
    expected[1:3, -2:] = 0
    report = {
        "main": {"status": "mirrored", "crop": [0, 0, 12, 6], "masks": [[0, 1, 2, 2]]},
        "corner_left": {"status": "normal", "crop": [0, 5, 6, 3]},
        "corner_right": {"status": "normal", "crop": [6, 5, 6, 3]},
    }
    assert co.oriented(None, report) is None
    np.testing.assert_array_equal(co.oriented("test", report).apply(raw), expected)
