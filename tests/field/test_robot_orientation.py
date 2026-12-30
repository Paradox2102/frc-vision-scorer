"""CPU checks for the optional scorer orientation pass. No weights or video downloads."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.heading import appearance
from scripts.heading.bumper_style import project
from web.field import robot_orientation as orientation
from web.field.calibration import CameraCalibration
from web.field.field_model import FieldModel
from web.job_config import JobConfig


def test_job_default_and_precedence(monkeypatch):
    monkeypatch.delenv("ROBOT_ORIENTATION", raising=False)
    assert JobConfig().robot_orientation is False
    assert JobConfig({"robot_orientation": "true"}).robot_orientation is True
    monkeypatch.setenv("ROBOT_ORIENTATION", "1")
    assert JobConfig().robot_orientation is True
    assert JobConfig({"robot_orientation": False}).robot_orientation is False


def test_pack_provenance(tmp_path):
    for source in ["2026cur_qm8", "2026cur_qm9", "2026hop_qm7", "2026cur_bad"]:
        assert not appearance.eligible("2026cur_qm8", ["2026cur_qm6", source])
    assert not appearance.eligible("2026cur_unknown", ["2026cur_qm1"])
    assert not appearance.eligible("2026cur_qm8", [])
    assert appearance.eligible("2026cur_sf13m1", ["2026cur_qm99", "2026cur_sf11m1"])
    assert not appearance.eligible("2026cur_sf9m1", ["2026cur_sf11m1"])
    source = tmp_path / "training"
    source.mkdir()
    for seed in appearance.SEEDS:
        (source / f"curie-{seed}.npz").touch()
    for match in ["qm7", "qm10"]:
        np.savez(source / "views.npz", match=[match], team=[0])
        appearance.install(source, "2026cur", ["3197"], tmp_path)
    assert appearance.select_pack("2026cur_qm7", tmp_path) is None
    assert appearance.select_pack("2026cur_qm10", tmp_path)[2] == ["2026cur_qm7"]
    assert appearance.select_pack("2026cur_qm11", tmp_path)[2] == ["2026cur_qm10"]
    assert appearance.select_pack("2026hop_qm11", tmp_path) is None


def camera():
    return CameraCalibration(
        K=np.array([[550.0, 0, 160], [0, 550, 80], [0, 0, 1]]),
        D=np.zeros(5),
        rvec=np.array([[2.24], [0.0], [0.0]]),
        tvec=np.array([[0.0], [0.0], [5.0]]),
        mode="pinhole",
        image_size=(320, 160),
    )


def bumper(cal, degrees):
    img = np.zeros((160, 320, 3), np.uint8)
    ring = project(cal, np.zeros(2), np.deg2rad(degrees))[0]
    for j in range(4):
        k = (j + 1) % 4
        if ring[0, j, 0] > ring[0, k, 0]:
            face = [ring[0, j], ring[0, k], ring[2, k], ring[2, j]]
            cv2.fillConvexPoly(img, np.int32(face), (180, 40, 40))
    return img


def test_square_and_corner_recovery_without_references():
    cal = camera()
    ctx = SimpleNamespace(
        views=[{"name": "corner", "crop": [0, 160, 320, 160]}],
        main_crop=[0, 0, 320, 160],
        camera_gaps={"main": [(18, 36)]},
        roster_alliance={},
        field_model=FieldModel.load("2026-rebuilt-welded"),
    )
    static = {
        "orientation_cameras": [
            {"name": "main", "calibration": cal.to_json()},
            {"name": "corner", "calibration": cal.to_json(), "start": 18, "end": 30},
        ]
    }
    tracker = orientation.Tracker(static, ctx, None, 60, [])
    frames = []
    row = {"slot": "B1", "team_number": "111", "alliance": "blue", "field_pos": [0, 0]}
    entries = [{"slot": "B1"}]
    line = {"main": entries, "corners": {"corner": entries}}
    for i in range(12):
        frame = {"frame_num": i * 6, "robots": [row]}
        frames.append(frame)
        img = bumper(cal, 25)
        tracker.observe(np.vstack((img, img)), frame, i, line, {})
    data, layers = tracker.finish(frames)
    assert [l[0][0] if l else None for l in layers] == ["main"] * 3 + ["corner"] * 2 + [
        None
    ] * 2 + ["main"] * 5
    assert not data[5]["robots"] and not data[6]["robots"]
    for frame in data:
        for report in frame["robots"]:
            assert report["heading_deg"] is None
            assert report["axis_deg"] == pytest.approx(25, abs=5)


def test_rotation_tracks_wrap_and_never_infers_a_front_from_a_square():
    samples = []
    angles = np.deg2rad(np.arange(310, 630, 16))
    for i, a in enumerate(angles):
        s = orientation.Sample(i, i * 6, "B1", "3197", False, np.zeros(2))
        view = orientation.View("main", None, 1, np.exp(4j * a), np.zeros(2), 0)
        s.views.append(view)
        samples.append(s)
    _, known = orientation.decode(samples, 60)
    assert not known.any()
    for s, a in zip(samples, angles, strict=True):
        s.views[0].appearance = np.exp(1j * a * np.array([1, 2, 4]))
    yaw, known = orientation.decode(samples, 60)
    assert known.all()
    assert np.max(abs(np.angle(np.exp(1j * (angles - yaw))))) < np.deg2rad(12)


def test_corrected_team_and_ambiguous_id():
    r = {"slot": "R1", "team_number": "111", "alliance": "red", "field_pos": [1.5, 2]}
    frame = {"frame_num": 13, "robots": [r]}
    fixes = {"R1": ("111", "3197")}
    roster = {"3197": "blue"}
    item = orientation.robots(frame, 0, fixes, roster)[0]
    assert item.team == "3197" and not item.red
    frame["robots"].append({**r, "slot": "B1", "team_number": "3197"})
    assert all(s.team is None for s in orientation.robots(frame, 0, fixes, roster))
    assert r["team_number"] == "111"
