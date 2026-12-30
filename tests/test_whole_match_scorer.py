"""Scorer integration checks with mock inference and temporary replay files."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from web import app
from web.field.hindsight import job
from web.field.mask_tracker import DetectorFieldTracker
from web.field.selective_prop import SelectiveConfig


def test_detector_mode_never_requires_sam_or_falls_back(tmp_path):
    scorer = app.InferenceJob.__new__(app.InferenceJob)
    scorer.config = SimpleNamespace(selective_mask_prop=False, selective_app_weight=0,
                                    detector_batch_size=1)
    scorer._selective_config = SelectiveConfig
    scorer.tracker_obj_color = {}
    scorer.timings = {}
    scorer._stopped = False
    scorer.tracker_tag = "DETECTOR"
    tracker = DetectorFieldTracker()
    view = SimpleNamespace(name="main")
    (tmp_path / "0.jpg").touch()

    def run(detect):
        return asyncio.run(
            scorer._run_view_tracking(
                tracker, view, {"frames_dir": str(tmp_path)}, detect, None
            )
        )

    result = run(lambda *args: [((20, 20, 40, 50), "blue")])
    assert result[0]
    assert scorer.timings.keys() == {"detector_tracking", "detector_tracking.main"}
    assert scorer.timings["detector_tracking"] == scorer.timings["detector_tracking.main"]
    assert list(scorer.tracker_obj_color["main"].values()) == ["blue"]

    def fail(*args):
        raise RuntimeError("test failed detector")

    with pytest.raises(RuntimeError, match="test failed detector"):
        run(fail)


@pytest.mark.parametrize(
    "status, expected", [("partial", "skipped"), ("complete", "failed")]
)
def test_partial_and_failed_jobs_preserve_replay(monkeypatch, status, expected):
    scorer = app.InferenceJob.__new__(app.InferenceJob)
    from web.job_config import JobConfig
    scorer.config = JobConfig()
    scorer._warn_degraded = AsyncMock()
    scorer._path_trace = [{}]
    scorer.job_id = "test"
    scorer.match_key = "test_qm1"
    scorer.video_path = "test.mp4"
    scorer.video_fps = 60.0
    scorer.match_red_teams = ["4", "5", "6"]
    scorer.match_blue_teams = ["1", "2", "3"]

    def fail(*args, **kw):
        raise ValueError("no model")

    monkeypatch.setattr(job, "write", fail)
    rec = SimpleNamespace(frames=[{"frame_num": 1, "robots": []}], fps=10.0,
                          events=[], close_video=lambda: None)
    summary, timings = {}, {}
    asyncio.run(scorer._save_whole_match(rec, summary, timings, status))
    assert rec.frames == [{"frame_num": 1, "robots": []}]
    assert scorer._path_trace is None
    assert summary["whole_match"]["status"] == expected
    if status == "partial":
        scorer._warn_degraded.assert_not_called()
    else:
        assert timings["whole_match"] >= 0
        assert summary["whole_match"]["error"] == "no model"
        scorer._warn_degraded.assert_awaited_once()


def test_download_paths_requires_complete_result(tmp_path, monkeypatch):
    meta = tmp_path / "meta.json"
    paths = tmp_path / job.FILENAME
    monkeypatch.setattr(
        app.database,
        "get_replay",
        AsyncMock(return_value={"meta_path": str(meta), "label": "test"}),
    )

    def download(whole=True):
        return asyncio.run(app.download_replay_data("test", whole))

    meta.write_text(json.dumps({"summary": {}}))
    assert download().status_code == 404
    paths.write_text("{}")
    assert download().status_code == 404
    meta.write_text(json.dumps({"summary": {"whole_match": {"status": "complete"}}}))
    assert str(download().path) == str(paths)
    assert str(download(False).path) == str(meta)


def test_finalize_uses_the_real_solution_in_every_replay_view(tmp_path, monkeypatch):
    import numpy as np
    from tests.field.test_hindsight_whole_match import fixture

    meta, trace = fixture()
    summary = meta["summary"]
    summary.update(tracking_backend_used="detector", periods=[dict(
        label="auto", start_frame=0, true_start_frame=0, end_frame=200,
        start_seconds=20, end_seconds=0,
    )])
    scorer = app.InferenceJob.__new__(app.InferenceJob)
    scorer.job_id, scorer.match_key = "test", "test_qm1"
    scorer.video_path, scorer.video_fps = "test.mp4", 10.0
    scorer.match_red_teams, scorer.match_blue_teams = ["4", "5", "6"], ["1", "2", "3"]
    scorer._path_trace = trace
    from web.job_config import JobConfig
    scorer.config = JobConfig()
    scorer._warn_degraded = AsyncMock()
    monkeypatch.setattr(app, "REPLAYS_DIR", tmp_path)
    directory = tmp_path / scorer.job_id
    directory.mkdir()
    monkeypatch.setattr(job, "evidence", lambda *a: (
        {"keys": np.array([[0, 0]]), "vectors": np.array([[1.0, 0.0]])}, {}))
    rec = SimpleNamespace(
        frames=meta["frames"], fps=10.0, close_video=lambda: None,
        events=[dict(frame_num=8, slot="B1", team_number="3", alliance="blue")],
    )
    delivered = asyncio.run(scorer._save_whole_match(rec, summary, {}, "complete"))
    scorer._warn_degraded.assert_not_awaited()
    assert delivered is not None and rec.frames is delivered.frames
    assert summary["path_source"] == "whole_match"
    assert summary["whole_match"]["visible"] == 10
    assert summary["whole_match"]["models"] == "refine"
    assert summary["slot_labels"][0]["team_number"] == "1"
    assert rec.frames[0]["robots"][0]["team_number"] == "1"
    assert rec.frames[4]["robots"][0]["state"] == "estimated"
    assert rec.events[0]["team_number"] == "1"
    assert summary["robots"][0]["scores"] == 1
    assert summary["autonomous_paths"] == scorer.autonomous_paths
    assert len(scorer.autonomous_paths["B1"]) == 11
    assert (directory / "whole_match.json").is_file()
