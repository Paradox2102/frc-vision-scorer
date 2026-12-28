"""Exercise the actual spawn/IPC boundary without loading CUDA models."""
import asyncio
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from web.field.mask_tracker import TrackStopped
from web.field.process_views import ViewProcess, ViewRequest
from web.job_config import JobConfig


class Detector:
    def make_frame_detect_fn(self, view, plan, scale, y_off):
        def detect():
            self.detection_archive.record(view.name, 0, plan, [((1, 2, 3, 4), "red", False)])
        return detect

    def make_embed_frame_fn(self):
        return None


class Tracker:
    selective_obj_colors = {1: "blue", 2: None}

    def track_selective(self, *, frames_dir, detect_frame_fn, cfg,
                        progress_cb, embed_frame_fn):
        if cfg == "error":
            raise RuntimeError("failed predictor")
        if cfg == "exit":
            os._exit(1)
        detect_frame_fn()
        self.selective_stats = {"frames": 1, "pid": os.getpid()}
        progress_cb(1, 1)
        return {0: {1: {"mask": np.eye(5, dtype=bool)[:, ::-1], "box": (1, 2, 3, 4)},
                    2: {"mask": None, "evidence": {"det_conf": 0.7}}}}


def build():
    return Detector(), Tracker()


def request(name="corner_left", cfg=None):
    return ViewRequest(SimpleNamespace(name=name), 123, 0.5, 0, "/unused", cfg)


def test_process_mode_opt_in(monkeypatch):
    monkeypatch.delenv("SAM3_VIEW_PROCESSES", raising=False)
    assert not JobConfig().sam3_view_processes
    monkeypatch.setenv("SAM3_VIEW_PROCESSES", "1")
    assert JobConfig().sam3_view_processes
    assert not JobConfig({"sam3_view_processes": False}).sam3_view_processes


def test_child_round_trip_reuse_and_cleanup():
    worker = ViewProcess(build=build)
    worker.start()
    try:
        for name in ("corner_left", "corner_right~1"):
            progress = Mock()
            result, archive = worker.run(request(name), progress, lambda: False)
            progress.assert_called_once_with(1, 1)
            assert worker.selective_stats["pid"] == worker.process.pid != os.getpid()
            assert worker.selective_obj_colors == Tracker.selective_obj_colors
            assert archive == [(name, 0, 123, [((1, 2, 3, 4), "red", False)])]
            assert result[0][1]["mask"].dtype == np.bool_
            np.testing.assert_array_equal(result[0][1]["mask"], np.eye(5)[:, ::-1])
            assert result[0][1]["box"] == (1, 2, 3, 4)
            assert result[0][2] == {"mask": None, "evidence": {"det_conf": 0.7}}
    finally:
        worker.close()
    worker.close()
    assert worker.conn.closed


def test_process_stop_does_not_retry():
    worker = ViewProcess(build=build)
    worker.start()
    try:
        with pytest.raises(TrackStopped):
            worker.run(request(), None, lambda: True)
        assert worker.conn.closed
    finally:
        worker.close()


def test_stop_while_waiting_for_primary():
    from web.app import InferenceJob

    async def run():
        job = SimpleNamespace(_stopped=False)
        primary = object()
        par = SimpleNamespace(primary=primary, primary_lock=asyncio.Lock())
        local = Mock()
        async with par.primary_lock:
            task = asyncio.create_task(InferenceJob._run_process_view(
                job, primary, par, request(), None, local))
            await asyncio.sleep(0)
            job._stopped = True
        with pytest.raises(TrackStopped):
            await task
        local.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["error", "exit"])
def test_failed_child_runs_on_primary_under_lock(failure):
    from web.app import InferenceJob
    job = SimpleNamespace(timings={}, _stopped=False, _raise_if_stopped=Mock())
    par = SimpleNamespace(primary=object(), primary_lock=asyncio.Lock())
    worker = ViewProcess(build=build)
    worker.start()

    async def run_local(tracker):
        assert tracker is par.primary and par.primary_lock.locked()
        return "retried"

    try:
        out = asyncio.run(InferenceJob._run_process_view(
            job, worker, par, request(cfg=failure), None, run_local))
        assert out == "retried"
        assert job.timings["sam_view_retries"] == 1
        assert worker.conn.closed
    finally:
        worker.close()


@pytest.mark.parametrize("cores,free,extras", [(4, 80, 0), (8, 80, 1),
                                               (24, 18, 0), (24, 40, 2)])
def test_process_plan_uses_quota_and_private_model_headroom(cores, free, extras):
    from web.app import InferenceJob
    job = SimpleNamespace(views=[1, 2, 3], config=JobConfig(), field_model=None,
                          embed_backend="s4")
    with patch("web.cpu_budget.effective_cpu_count", return_value=cores), \
            patch("web.cpu_budget.available_memory_bytes", return_value=60 * 2**30), \
            patch("torch.cuda.mem_get_info", return_value=(free * 1024**3, 80 * 1024**3)):
        workers = InferenceJob._build_parallel_view_trackers(
            job, None, "cuda", process_kwargs={"frame_load_workers": 16})
    assert len(workers) == extras
    for w in workers:
        assert w.conn is None
        assert w.args[0]["frame_load_workers"] <= cores // (extras + 1)


def test_host_memory_limits_process_count():
    from web.field.process_views import process_limit
    assert process_limit(3, 32, 10 * 2**30) == 1
    assert process_limit(3, 32, 19 * 2**30) == 2
    assert process_limit(3, 32, 24 * 2**30) == 3
    assert process_limit(3, 32, None) == 3


def test_sparse_decode_matches_dense_on_video(tmp_path):
    import cv2
    from web.analysis_prefetch import read_sampled_frame

    video = str(tmp_path / "sample.avi")
    writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 24, (64, 48))
    if not writer.isOpened():
        pytest.skip("Motion JPEG encoder unavailable")
    for i in range(32):
        writer.write(np.full((48, 64, 3), (i, 2*i, 7*i), dtype=np.uint8))
    writer.release()
    dense, sparse = cv2.VideoCapture(video), cv2.VideoCapture(video)
    try:
        for i in range(33):
            keep = i in (0, 2, 3, 23, 31)
            ok, expected = read_sampled_frame(dense, keep, False)
            got, actual = read_sampled_frame(sparse, keep, True)
            assert got == ok == (i < 32)
            if keep:
                np.testing.assert_array_equal(actual, expected)
            else:
                assert actual is None
    finally:
        dense.release()
        sparse.release()


def test_dispatch_merges_child_output_and_releases_worker():
    from web.app import InferenceJob
    from web.field.detection_archive import DetectionArchive
    from web.field.identity_diagnostics import IdentityDiagnosticRecorder

    job = InferenceJob.__new__(InferenceJob)
    job.config = JobConfig({"sam3_view_processes": True})
    job.views = [SimpleNamespace(name=name) for name in ("main", "corner_left")]
    job._stopped = False
    job.identity_diagnostics = IdentityDiagnosticRecorder()
    job.tracker_tag = "SAM3"
    job.timings = {}
    job.tracker_raw = {}
    job.tracker_obj_color = {}
    job._view_mine_info = {}
    job.detection_archive = DetectionArchive(None)
    worker = ViewProcess(build=build)
    primary = object()

    async def run_one(idx, view, tracker, par):
        async def local(t):
            assert idx == 0 and t is primary
            return {0: {}}

        job.tracker_raw[view.name] = await job._run_process_view(
            tracker, par, request(view.name), None, local)

    with patch("torch.cuda.is_available", return_value=False):
        asyncio.run(job._track_views_parallel(run_one, [primary, worker], 20))
    assert worker.conn.closed
    assert job.timings["sam_view_processes"] == 2
    assert "sam_view_retries" not in job.timings
    assert list(job.tracker_raw) == ["main", "corner_left"]
    assert job.tracker_obj_color["corner_left"] == Tracker.selective_obj_colors
    assert job.detection_archive._index["corner_left"][0] == [123]
