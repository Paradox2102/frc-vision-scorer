"""Scripts that look at a finished replay must use the cameras it was solved with."""
import gzip
import json
from types import SimpleNamespace

import cv2
import numpy as np

from scripts.onepass import shots_audit
from web.field.calibration import CameraCalibration


def test_the_saved_cameras_come_first(monkeypatch):
    monkeypatch.setattr(CameraCalibration, "from_json", lambda doc: ("solved with", doc["K"]))
    monkeypatch.setattr(shots_audit, "views", lambda summary, key: ("stored", summary["calibration_version"], key))
    saved = {"cameras": {n: {"calibration": {"K": i}, "check": {}} for i, n in enumerate(("main", "corner_left"))}}
    assert shots_audit.cameras(saved, {}, "2026cur_qm8") == {"main": ("solved with", 0), "corner_left": ("solved with", 1)}
    assert shots_audit.cameras({}, {"calibration_version": "v1"}, "2026cur_qm8") == ("stored", "v1", "2026cur_qm8")


def replay(folder, whole):
    """The least of a replay that the blind review reads: one robot for two seconds, and no word about corner calibrations."""
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps({"summary": {"calibration_version": "v1"}, "frames": [{"frame_num": f, "robots": []} for f in range(20)]}))
    with gzip.open(folder / "floor_fuel.json.gz", "wt") as f:
        json.dump({"meta": {"match_key": "2026cur_qm8"}, "shots": {"hub": {}}}, f)
    if whole is not None:
        (folder / "whole_match.json").write_text(json.dumps(whole))


def strips(monkeypatch, tmp_path, whole):
    """The cameras each strip of a review was drawn with."""
    monkeypatch.chdir(tmp_path)
    replay(tmp_path / "web/replays/abc", whole)
    (tmp_path / "data/videos").mkdir(parents=True)
    (tmp_path / "data/videos/2026cur_qm8.mp4").touch()
    grid, used = np.array([[1, 0]]), []
    monkeypatch.setattr(shots_audit, "ours", lambda rid, gold: ("2026cur_qm8", {"fps": 10}, ["2102"], 0, grid, grid == 0, {"frames": []}))
    monkeypatch.setattr(shots_audit, "public", lambda *a: None)
    monkeypatch.setattr(shots_audit.random.Random, "sample", lambda self, rows, k: [])
    monkeypatch.setattr(CameraCalibration, "from_json", lambda doc: ("solved with", doc["K"]))
    monkeypatch.setattr(shots_audit, "views", lambda summary, key: {"main": ("stored", summary["calibration_version"])})
    monkeypatch.setattr(shots_audit, "picture", lambda cap, fps, meta, cams, *a: (used.append(cams), np.zeros((40, 60, 3), np.uint8))[1])
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: None)
    shots_audit.build(SimpleNamespace(replays=["abc"], gold=None, site=None, out=tmp_path / "out", count=False))
    return used


def test_a_review_of_a_new_replay_uses_its_saved_cameras(monkeypatch, tmp_path):
    assert strips(monkeypatch, tmp_path, {"cameras": {"main": {"calibration": {"K": 7}}}}) == [{"main": ("solved with", 7)}] * 2


def test_a_review_of_a_replay_without_whole_match_paths_still_works(monkeypatch, tmp_path):
    assert strips(monkeypatch, tmp_path, None) == [{"main": ("stored", "v1")}] * 2
