"""web/model_device.py: which GPU a model runs on (NVIDIA, Apple, or none)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from web import model_device as dev

REPO = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3


def _hosts(monkeypatch, *, cuda: bool, mps: bool):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


@pytest.mark.parametrize("cuda,mps,want", [
    (True, False, "cuda"),
    (True, True, "cuda"),
    (False, True, "mps"),
    (False, False, "cpu"),
])
def test_best_device_prefers_nvidia_then_apple(monkeypatch, cuda, mps, want):
    _hosts(monkeypatch, cuda=cuda, mps=mps)
    assert dev.best_device() == want


@pytest.mark.parametrize("device,want", [
    ("cuda", "cuda"), ("cuda:1", "cuda"), ("mps", "mps"), ("cpu", "cpu"),
])
def test_autocast_device_type(device, want):
    assert dev.autocast_device_type(device) == want


class _Detector:
    """The one attribute of an Ultralytics model the helper touches."""

    def __init__(self):
        self.overrides = {"task": "detect"}


def test_detector_goes_to_the_apple_gpu(monkeypatch):
    _hosts(monkeypatch, cuda=False, mps=True)
    m = _Detector()
    assert dev.place_detector(m) is m
    assert m.overrides == {"task": "detect", "device": "mps"}


@pytest.mark.parametrize("cuda", [True, False])
def test_detector_is_untouched_off_the_mac(monkeypatch, cuda):
    """Ultralytics already picks CUDA (or the CPU) itself."""
    _hosts(monkeypatch, cuda=cuda, mps=False)
    m = _Detector()
    dev.place_detector(m)
    assert m.overrides == {"task": "detect"}


def test_gpu_memory_reads_unified_memory_on_the_mac(monkeypatch):
    _hosts(monkeypatch, cuda=False, mps=True)
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 18 * GIB)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 5 * GIB)
    from web import device as legacy
    assert legacy.gpu_free_total_bytes("mps") == (13 * GIB, 18 * GIB)


def test_gpu_memory_reads_the_card_on_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i=0: (3 * GIB, 24 * GIB))
    from web import device as legacy
    assert legacy.gpu_free_total_bytes("cuda") == (3 * GIB, 24 * GIB)


def test_release_cache_empties_the_gpu_in_use(monkeypatch):
    from web import device as legacy
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: calls.append("cuda.sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("cuda.empty"))
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append("mps.sync"))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("mps.empty"))
    for cuda, mps in ((True, False), (False, True), (False, False)):
        _hosts(monkeypatch, cuda=cuda, mps=mps)
        legacy.release_gpu_cache()
    assert calls == ["cuda.sync", "cuda.empty", "mps.sync", "mps.empty"]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_a_real_detector_runs_on_the_apple_gpu():
    from ultralytics import YOLO
    m = dev.place_detector(YOLO(str(REPO / "yolo26n.pt")))
    m(np.zeros((320, 320, 3), np.uint8), verbose=False)
    assert m.predictor.device.type == "mps"


@pytest.mark.parametrize("device,free_gib,keep", [
    ("cuda", 20, True),
    ("cuda", 8, False),
    ("mps", 8, True),    # one shared memory: a "CPU" copy costs the same bytes
])
def test_tracker_state_placement(device, free_gib, keep):
    from web import device as legacy
    assert legacy.keep_tracker_state_on_gpu(device, free_gib * GIB, min_free_gib=16) is keep


# ── the app on a Mac ─────────────────────────────────────────────────────

class _Yolo(_Detector):
    names = {0: "robot"}

    def __init__(self, path):
        super().__init__()
        self.path = path


def test_every_job_detector_goes_to_the_apple_gpu(monkeypatch):
    import web.app as app
    _hosts(monkeypatch, cuda=False, mps=True)
    monkeypatch.setattr(app, "YOLO", _Yolo)
    job = app.InferenceJob("j", "/mock/video.mp4")
    for attr in job._GPU_MODEL_ATTRS:
        model = getattr(job, attr)
        assert model is None or model.overrides["device"] == "mps", attr


def test_job_end_releases_the_apple_gpu(monkeypatch, capsys):
    import web.app as app
    _hosts(monkeypatch, cuda=False, mps=True)
    emptied = []
    monkeypatch.setattr(torch.mps, "synchronize", lambda: None)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: emptied.append(True))
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 1 * GIB)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 2 * GIB)
    job = app.InferenceJob.__new__(app.InferenceJob)
    job.job_id = "jid"
    job._release_gpu()
    assert emptied
    assert "[gpu] job jid end: allocated=1.00GiB reserved=2.00GiB" in capsys.readouterr().out


def test_server_address_defaults_to_all_interfaces(monkeypatch):
    import web.app as app
    monkeypatch.delenv("FRC_HOST", raising=False)
    monkeypatch.delenv("FRC_PORT", raising=False)
    assert app._server_address() == ("0.0.0.0", 8004)


def test_server_address_from_the_environment(monkeypatch):
    import web.app as app
    monkeypatch.setenv("FRC_HOST", "127.0.0.1")
    monkeypatch.setenv("FRC_PORT", "8005")
    assert app._server_address() == ("127.0.0.1", 8005)


@pytest.mark.parametrize("cuda,mps,released", [(False, True, True), (True, False, False)])
def test_tracking_end_returns_shared_memory_on_a_mac(monkeypatch, capsys, cuda, mps, released):
    """SAM 3 leaves gigabytes of cached blocks. A Mac's CPU-heavy analysis needs
    that memory; a CUDA card keeps its cache, as before."""
    import web.app as app
    _hosts(monkeypatch, cuda=cuda, mps=mps)
    calls = []
    monkeypatch.setattr(app, "release_gpu_cache", lambda: calls.append(True))
    monkeypatch.setattr(app, "gpu_memory_used_gib", lambda: (0.0, 0.0 if calls else 5.0))
    job = app.InferenceJob.__new__(app.InferenceJob)
    job._release_tracker_memory()
    assert bool(calls) is released
    assert ("5.00 -> 0.00 GiB" in capsys.readouterr().out) is released
