"""Which GPU the models run on: NVIDIA/AMD ("cuda"), Apple ("mps"), or "cpu".

torch is imported inside the functions, so a caller can set allocator
environment variables before the first torch import.
"""
from __future__ import annotations


def best_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def autocast_device_type(device: str) -> str:
    """The ``torch.autocast`` device type for a torch device string."""
    kind = str(device).split(":")[0]
    return kind if kind in ("cuda", "mps") else "cpu"


def place_detector(model):
    """Send an Ultralytics model's inference to the Apple GPU; returns the model.

    Ultralytics picks CUDA by itself but never picks "mps", so on a Mac every
    detector ran on the CPU. No-op on every other host."""
    if best_device() == "mps":
        model.overrides["device"] = "mps"
    return model
