"""Whole-match evidence and the detector-only job path, without model weights."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from tests.field.test_hindsight_whole_match import ROSTER, fixture
from web.field.hindsight import job
from web.field.mask_tracker import DetectorFieldTracker
from web.field.selective_prop import SelectiveConfig
from web.job_config import JobConfig


def test_detector_skips_masks_and_propagates_errors(tmp_path, monkeypatch):
    assert JobConfig().whole_match is True
    assert JobConfig().tracking_backend == "detector"
    assert JobConfig({"tracking_backend": "sam3", "whole_match": False}).whole_match is False
    tracker = DetectorFieldTracker()
    for n in range(3):
        (tmp_path / f"{n}.jpg").touch()

    def fail(*args, **kwargs):
        raise RuntimeError("detection failed")

    monkeypatch.setattr("web.field.selective_prop.find_windows", fail)
    cfg = SelectiveConfig()
    box = (50, 50, 90, 90)

    def detect(i, path):
        return [(box, "blue", None, 0.85)]

    result = tracker.track_selective(str(tmp_path), detect, cfg)
    assert list(result) == [0, 1, 2]
    for entries in result.values():
        (row,) = entries.values()
        assert tuple(row["box"]) == box and row["mask"] is None
    assert (
        tracker.selective_stats["sam_frames"] == tracker.selective_stats["windows"] == 0
    )
    assert list(tracker.selective_obj_colors.values()) == ["blue"]
    with pytest.raises(RuntimeError, match="detection failed"):
        tracker.track_selective(str(tmp_path), fail, cfg)


def test_snapshot_detaches_and_keeps_unassigned_boxes():
    d = SimpleNamespace(pos=[1.5, 2.1], box=[1, 2, 3, 4], color="red")
    other = SimpleNamespace(pos=[0, 1], box=None, color="blue")
    rows = [SimpleNamespace(detection=x) for x in (d, other)]
    update = job.snapshot(5, rows, {0: 4})
    d.pos[0] = 12
    d.box.clear()
    assert update["det_to_slot"] == {"0": 4}
    assert update["fused"][0]["pos"] == (1.5, 2.1)
    assert update["fused"][0]["main_box"] == (1, 2, 3, 4)
    assert not update["fused"][1]["has_main_box"]


class Video:
    n = -1

    def grab(self):
        self.n += 1
        return self.n < 15

    def retrieve(self):
        return True, self.n


def test_exact_frames_and_active_calibration():
    trace = [{"frame": f} for f in (1, 4, 11)]
    first, second = [
        SimpleNamespace(name=name, calibration=object()) for name in ("main", "main~1")
    ]

    def views(t):
        return [first] if t < 4 else [] if t == 4 else [second]

    out = list(job.samples(Video(), trace, views))
    assert [(img, cams.get("main")) for _, img, cams in out] == [
        (1, first),
        (4, None),
        (11, second),
    ]
    with pytest.raises(ValueError, match="Overlapping"):
        list(job.samples(Video(), trace, lambda t: [first, second]))
    with pytest.raises(ValueError, match="Unordered"):
        list(job.samples(Video(), trace[::-1], views))
    with pytest.raises(ValueError, match="ends before"):
        list(job.samples(Video(), [{"frame": 15}], views))


def test_writes_separate_paths_with_real_solver(tmp_path, monkeypatch):
    meta, trace = fixture()
    meta["summary"]["tracking_backend_used"] = "detector"
    original = deepcopy(meta)

    def evidence(*args):
        return {"keys": np.array([[0, 0]]), "vectors": np.array([[1.0, 0.0]])}, {}

    monkeypatch.setattr(job, "evidence", evidence)
    kwargs = dict(
        job_id="job",
        match="test_qm1",
        trace=trace,
        roster=ROSTER,
        video=None,
        fps=10,
        views_at=None,
        **meta,
    )
    info = job.write(tmp_path, **kwargs)
    assert meta == original
    path = tmp_path / "whole_match.json"
    paths = json.loads(path.read_text())
    assert paths["summary"]["whole_match"] == info
    assert info["visible"] == 10 and info["estimated"] == 1
    assert paths["frames"][4]["robots"][0]["state"] == "estimated"
    assert paths["frames"][0]["robots"][0]["team_number"] == "1"
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(ValueError, match="six roster"):
        job.write(tmp_path, **{**kwargs, "roster": {}})
    with pytest.raises(ValueError, match="snapshots"):
        job.write(tmp_path, **{**kwargs, "trace": trace[1:]})
    with pytest.raises(ValueError, match="tracker"):
        job.write(
            tmp_path, **{**kwargs, "summary": {"tracking_backend_used": "kalman"}}
        )
    meta["summary"]["fps"] = float("nan")
    with pytest.raises(ValueError):
        job.write(tmp_path, **kwargs)
    assert list(tmp_path.iterdir()) == [path]
    assert json.loads(path.read_text()) == paths


def test_evidence_shares_decode_and_projects_each_slice(monkeypatch):
    class Cap(Video):
        released = False

        def __init__(self):
            self.decoded = []

        def get(self, prop):
            return 60.0

        def retrieve(self):
            self.decoded.append(self.n)
            image = np.zeros((64, 96, 3), dtype=np.uint8)
            image[:, 32:] = self.n
            return True, image

        def release(self):
            self.released = True

    class Reader:
        closed = False

        def detect(self, images, **kw):
            return [[((15, 15, 45, 45), 0.99, "blue")] for _ in images]

        def read(self, crops, rosters, colors):
            assert rosters[0]["blue"] == ["1", "2", "3"]
            return [{"read": "1", "team": "1", "p": 1.0} for _ in crops]

        def close(self):
            self.closed = True

    class Net:
        def embed_crops(self, crops):
            return np.array([[float(crop.mean())] for crop in crops])

    def views_at(n):
        if n == 8:
            return []
        x = 1 if n < 5 else 2
        calibration = SimpleNamespace(image_to_field=lambda px, z: (x, 3))
        return [
            SimpleNamespace(
                name=f"main~{x}", calibration=calibration, crop=(32, 0, 64, 64)
            )
        ]

    cap, reader = Cap(), Reader()
    monkeypatch.setattr(job.camera_orientation, "open_capture", lambda video: cap)
    monkeypatch.setattr("web.field.window_student.StudentReader", lambda **kw: reader)
    monkeypatch.setattr("web.students.s4_embedder.S4Embedder", Net)
    trace = [
        {"frame": n, "fused": [{"has_main_box": True, "main_box": (15, 15, 45, 45)}]}
        for n in range(1, 12)
    ]
    packed, projected = job.evidence(None, trace, ROSTER, 60, views_at)
    assert cap.released and reader.closed
    assert cap.decoded == list(range(1, 12))
    expected = [n for n in cap.decoded if n != 8]
    assert list(projected) == expected
    assert packed["keys"][:, 0].tolist() == expected
    assert packed["vectors"][:, 0].tolist() == expected
    assert projected[4][0]["xy"] == (1, 3)
    assert projected[5][0]["xy"] == (2, 3)
    assert projected[11][0]["exact"]
