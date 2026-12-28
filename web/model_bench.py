"""Torch synchronization, allocation counters and SAM input tensor checks."""

from __future__ import annotations


def tensor_probe(models, op, options):
    import sys

    import torch

    from web.model_device import best_device

    device = best_device()
    if op == "bench_device":
        backend = device.upper()
        if device == "cuda" and torch.version.hip:
            backend = "ROCm"
        return {"backend": backend, "torch": str(torch.__version__)}
    if op == "bench_load":
        if sys.platform == "darwin":
            from web.field import sam3_mps

            sam3_mps.install()
        from sam3.model.io_utils import load_video_frames_from_image_folder as load

        from web.field.sam3_bindings import _make_threaded_loader

        workers = int(options["workers"])
        if not 1 <= workers <= 16:
            raise ValueError("Invalid SAM loader count")
        if workers > 1:
            load = _make_threaded_loader(load, workers)
        frames, _, _ = load(options["path"], 512, True, [0.5] * 3, [0.5] * 3, False)
        if workers == 1:
            models.serial_frames = frames
        models.loaded_frames = frames
        return len(frames)
    if op == "bench_equal":
        return torch.equal(models.serial_frames, models.loaded_frames)
    if op not in {"bench_reset", "bench_peak"}:
        raise ValueError("Unknown tensor measurement")
    if device == "cuda":
        torch.cuda.synchronize()
        if op == "bench_reset":
            torch.cuda.reset_peak_memory_stats()
        return torch.cuda.max_memory_allocated()
    if device == "mps":
        torch.mps.synchronize()
        return None
    raise RuntimeError("No supported GPU available")
