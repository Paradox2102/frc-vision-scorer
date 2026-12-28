"""Every learned model runs on the Apple GPU of a Mac and gives the CPU's answers.

The tests that load weights skip when this clone has only the git-lfs pointers."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from web import embedder as E
from web.field import mask_tracker, window_student
from web.students import digit_reader, s4_embedder

REPO = Path(__file__).resolve().parents[1]
MODELS = REPO / "data/teacher/models"
apple_gpu = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")


def _weights(path: Path) -> Path:
    if not path.is_file() or path.stat().st_size < 10_000:
        pytest.skip(f"weights not downloaded: {path.name}")
    return path


def _frame(seed=0, size=(720, 1280)) -> np.ndarray:
    """Smooth random colour blobs: real gradients for a network to react to."""
    small = np.random.default_rng(seed).integers(0, 255, (12, 20, 3), dtype=np.uint8)
    return cv2.resize(small, size[::-1], interpolation=cv2.INTER_CUBIC)


def _apple_host(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)


# ── choices that need no GPU to check ────────────────────────────────────

def test_s4_embedder_is_allowed_on_an_apple_gpu(monkeypatch, tmp_path):
    ck = tmp_path / "s4.pt"
    ck.write_bytes(b"x")
    monkeypatch.setattr(s4_embedder, "DEFAULT_CKPT", ck)
    _apple_host(monkeypatch)
    assert E.resolve_embedder_backend("s4") == ("s4", "")


def test_tracker_autocast_runs_on_the_trackers_own_device(monkeypatch):
    """"mps" used to open a CPU autocast, so SAM ran its bf16 weights in fp32."""
    import contextlib
    seen = []

    def record(device_type, dtype=None):
        seen.append((device_type, dtype))
        return contextlib.nullcontext()

    monkeypatch.setattr(torch, "autocast", record)
    for device in ("cuda", "mps", "cpu"):
        with mask_tracker._maybe_autocast(device):
            pass
    assert seen == [("cuda", torch.bfloat16), ("mps", torch.bfloat16), ("cpu", torch.bfloat16)]


# ── real weights on a real Apple GPU ─────────────────────────────────────

@apple_gpu
def test_digit_reader_reads_the_same_on_the_apple_gpu():
    ck = _weights(MODELS / "s1_digits.pt")
    crops = [_frame(i, (54, 120)) for i in range(6)]
    rosters = [{"red": ["254", "1678", "2102"], "blue": ["4414", "971", "5507"]}] * 6
    mac = digit_reader.DigitReader(ck)
    assert mac.device == "mps"
    cpu = digit_reader.DigitReader(ck, device="cpu")
    for a, b in zip(mac.read(crops, rosters), cpu.read(crops, rosters)):
        assert (a["team"], a["read"]) == (b["team"], b["read"])
        assert a["probs"] == pytest.approx(b["probs"], abs=1e-3)


@apple_gpu
def test_s4_embedder_matches_the_cpu():
    ck = _weights(MODELS / "s4_embedder.pt")
    crops = [_frame(i, (160, 140)) for i in range(4)]
    mac = s4_embedder.S4Embedder(ck)
    assert mac.device == "mps"
    cos = (mac.embed_crops(crops) * s4_embedder.S4Embedder(ck, device="cpu").embed_crops(crops)).sum(1)
    assert cos.min() > 0.9999


@apple_gpu
def test_field_keypoints_match_the_cpu():
    from scripts.training.field_keypoints import FieldKeypointDetector
    ck = _weights(MODELS / "field_keypoints_2026.pt")
    mac = FieldKeypointDetector(ck)
    assert mac.device.type == "mps"
    a, b = mac.predict(_frame()), FieldKeypointDetector(ck, device="cpu").predict(_frame())
    assert np.abs(a.vis_prob - b.vis_prob).max() < 1e-3
    sure = b.peak_prob > 0.05
    assert np.abs(a.uv - b.uv)[sure].max(initial=0.0) < 0.5


@apple_gpu
def test_launch_net_loads_on_the_apple_gpu():
    from web.field.fuel_launch import FuelLaunchConfig, FuelLaunchDetector
    _weights(REPO / FuelLaunchConfig().net_weights)
    det = FuelLaunchDetector.__new__(FuelLaunchDetector)
    det.cfg = FuelLaunchConfig()
    det._net_model = det._net_device = None
    det._load_net_if_available()
    assert str(det._net_device) == "mps"
    assert next(det._net_model.parameters()).device.type == "mps"


@apple_gpu
def test_window_student_detects_on_the_apple_gpu():
    from web.students.paths import BUMPER_WEIGHTS
    _weights(BUMPER_WEIGHTS)
    _weights(MODELS / "s1_digits.pt")
    r = window_student.StudentReader()
    assert r.device == "mps"
    r.detect([_frame()])
    assert r.detector.predictor.device.type == "mps"


@apple_gpu
def test_piece_detector_runs_on_the_apple_gpu():
    from web.field.yolo_piece_detector import YOLOPieceConfig, YOLOPieceDetector
    _weights(REPO / YOLOPieceConfig().weights)
    det = YOLOPieceDetector((16.5, 8.0), [])
    det._model(_frame(), verbose=False)
    assert det._model.predictor.device.type == "mps"


@apple_gpu
def test_reid_embedder_uses_the_apple_gpu(monkeypatch):
    """A tiny stand-in for the DINOv3 download: only the device choice is checked."""
    import timm
    monkeypatch.setattr(timm, "create_model", lambda *a, **k: torch.nn.Linear(2, 2))
    monkeypatch.setattr(timm.data, "resolve_model_data_config", lambda m: {})
    monkeypatch.setattr(timm.data, "create_transform", lambda **k: None)
    e = E.RobotEmbedder("timm/stand-in")
    assert e._ensure_model()
    assert next(e._model.parameters()).device.type == "mps"
