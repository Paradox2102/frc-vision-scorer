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


def _loader_jpeg():
    """Keep the original deterministic Pillow input for cross-host comparisons."""
    import io
    import random

    from PIL import Image

    size = (960, 540)
    rng = random.Random(1234)
    coarse = Image.frombytes("RGB", (96, 54), rng.randbytes(96 * 54 * 3))
    image = coarse.resize(size, Image.BICUBIC)
    gradient = Image.linear_gradient("L").resize(size).convert("RGB")
    image = Image.blend(image, gradient, 0.35)
    fine = Image.frombytes("RGB", (480, 270), rng.randbytes(480 * 270 * 3))
    image = Image.blend(image, fine.resize(size, Image.NEAREST), 0.12)
    stream = io.BytesIO()
    image.save(stream, "JPEG", quality=90)
    return stream.getvalue()


def _loader_op(pil_op):
    try:
        import io

        import torch
        import torchvision.transforms.functional as transforms
        from PIL import Image

        torch.set_num_threads(1)

        def tensors(data):
            rgb = Image.open(io.BytesIO(data)).convert("RGB")
            return transforms.to_tensor(transforms.resize(rgb, size=(1008, 1008)))

        return tensors, "torchvision"
    except ImportError:
        try:
            import numpy as np
        except ImportError:
            return pil_op, "pil"

        def arrays(data):
            x = np.asarray(pil_op(data), dtype=np.uint8).transpose(2, 0, 1).astype(np.float32)
            x /= 255.0
            return x

        return arrays, "numpy"


def _loader_timings(loop_s, pil_s, load_s, threads):
    """Measure CPython and the actual SAM loader libraries. Return raw counts and seconds."""
    import io
    import platform
    import time
    from concurrent.futures import ThreadPoolExecutor

    result = {"python": platform.python_version(), "pil": None}
    start = time.perf_counter()
    done = 0
    while True:
        total = 0
        for i in range(200_000):
            total += i * i % 7
        done += 200_000
        elapsed = time.perf_counter() - start
        if elapsed >= loop_s:
            break
    result.update(iterations=done, loop_s=elapsed)
    try:
        import PIL
        from PIL import Image
    except ImportError:
        return result
    result["pil"] = PIL.__version__
    data = _loader_jpeg()
    result["jpeg_bytes"] = len(data)

    def resize(raw):
        return Image.open(io.BytesIO(raw)).convert("RGB").resize((1008, 1008), Image.BILINEAR)

    def single(load, seconds):
        load(data)
        start = time.perf_counter()
        n = 0
        while True:
            load(data)
            n += 1
            elapsed = time.perf_counter() - start
            if elapsed >= seconds and n >= 5:
                return elapsed, n

    result["pil_s"], result["pil_n"] = single(resize, pil_s)
    load, result["load_op"] = _loader_op(resize)
    result["single_s"], result["single_n"] = single(load, load_s)
    batch = max(threads * 4, 16)
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(load, [data] * threads))
        start = time.perf_counter()
        n = 0
        while True:
            list(pool.map(load, [data] * batch))
            n += batch
            elapsed = time.perf_counter() - start
            if elapsed >= load_s:
                break
    result.update(parallel_s=elapsed, parallel_n=n)
    return result


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) != 6 or sys.argv[1] != "--host-loader":
        raise SystemExit("Expected the pod-hardware timing request")
    print(json.dumps(_loader_timings(*map(float, sys.argv[2:5]), int(sys.argv[5]))))
