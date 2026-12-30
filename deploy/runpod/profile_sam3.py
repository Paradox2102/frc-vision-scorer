"""Bounded, single-worker GPU probe before the timed wave."""

import json
import os
import tempfile
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from .shared_sam3 import AdaptiveClient, PredictiveClient, features


class Counts:
    def __init__(self):
        self.batches = Counter()

    def send(self, size):
        if size:
            self.batches[size] += 1


class Probe:
    """Inclusive elapsed intervals on the stream that actually launched the work."""

    def __init__(self):
        self.samples = []

    def wrap(self, stack, obj, attr, name):
        fn = getattr(obj, attr)

        def timed(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            t = time.perf_counter()
            result = fn(*args, **kwargs)
            end.record()
            self.samples.append((name, start, end, (time.perf_counter() - t) * 1000))
            return result

        stack.enter_context(patch.object(obj, attr, timed))

    def totals(self):
        totals = {}
        for name, start, end, host in self.samples:
            row = totals.setdefault(
                name, {"calls": 0, "stream_ms": 0.0, "host_ms": 0.0}
            )
            row["calls"] += 1
            row["stream_ms"] += start.elapsed_time(end)
            row["host_ms"] += host
        return totals


def clip(folder, count):
    video = cv2.VideoCapture("data/videos/2026cur_qm8.mp4")
    try:
        video.set(cv2.CAP_PROP_POS_FRAMES, 2202)
        for i in range(count):
            ok, image = video.read()
            if not ok or not cv2.imwrite(
                str(folder / f"{i:06d}.jpg"), cv2.resize(image, (960, 540))
            ):
                raise RuntimeError("QM8 probe frame unavailable")
            for _ in range(5):
                video.grab()
    finally:
        video.release()


def track(predictor, folder):
    from web.field.sam3_tracker import Sam3FieldTracker

    tracker = Sam3FieldTracker(
        predictor=predictor,
        device=str(predictor.model.device).split(":")[0],
        chunk_frames=200,
        frame_load_workers=4,
        skip_detector_heads=True,
    )
    adapter = tracker._predictor
    state = adapter.init_state(
        video_path=str(folder), offload_video_to_cpu=True, offload_state_to_cpu=False
    )
    try:
        for oid, box in enumerate(
            ([112, 200, 179, 245], [295, 183, 365, 256], [382, 181, 477, 256]), 1
        ):
            adapter.add_new_points_or_box(state, frame_idx=0, obj_id=oid, box=box)
        return [
            (idx, ids.tolist(), masks.cpu().numpy())
            for idx, ids, masks, _ in adapter.propagate_in_video(
                state, start_frame_idx=0
            )
        ]
    finally:
        adapter.reset_state(state)


def measure(predictor, folder, client):
    model = predictor.model
    model._frc_shared_encoder = client
    tracker = model.tracker
    probe = Probe()
    with ExitStack() as stack:
        for obj, method, label in [
            (model.detector.backbone, "forward_image", "image_encoder"),
            (model, "_propogate_tracker_one_frame_local_gpu", "tracker"),
            (tracker, "_prepare_memory_conditioned_features", "temporal_fusion"),
            (tracker, "frame_filter", "memory_selection"),
            (tracker.transformer.encoder, "forward", "attention_encoder"),
            (tracker, "_encode_new_memory", "memory_write"),
            (tracker, "_forward_sam_heads", "mask_heads"),
            (model, "_postprocess_output", "output"),
        ]:
            probe.wrap(stack, obj, method, label)
        torch.cuda.synchronize()
        start = time.perf_counter()
        frames = track(predictor, folder)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    return {
        "elapsed_s": elapsed,
        "frames": len(frames),
        "batches": dict(client.pipe.batches),
        "stages": probe.totals(),
    }, frames


def main():
    # The adapter installs the platform compatibility shims before SAM imports.
    from web.field.sam3_tracker import build_on_fresh_thread
    # isort: split

    from sam3.model_builder import build_sam3_video_predictor

    start = time.monotonic()
    torch.set_num_threads(1)
    predictor = build_on_fresh_thread(
        build_sam3_video_predictor,
        checkpoint_path=os.environ["SAM3_CHECKPOINT"],
        compile=False,
    )
    model = predictor.model.eval().requires_grad_(False)
    with (
        tempfile.TemporaryDirectory() as path,
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        folder = Path(path)
        _, pos = features(
            model, torch.zeros(1, 3, model.image_size, model.image_size, device="cuda")
        )
        clip(folder, 8)
        track(predictor, folder)
        clip(folder, 48)
        client = AdaptiveClient(Counts(), {}, None, (), pos)
        attention = None
        decisions = None
        if os.environ.get("FRC_SCHEDULED_MEMORY") == "1":
            from deploy.runpod.attention_sam3 import install_attention

            client.optimize(model)
            attention = install_attention(model.tracker)
            baseline, ref = measure(predictor, folder, client)
            client.pipe = Counts()
            attention.update(calls=0, fallbacks=0)
            decisions = client.schedule(model)
        elif os.environ.get("FRC_CONTINUITY") == "1":
            from deploy.runpod.attention_sam3 import install_attention

            client.optimize(model)
            baseline, ref = measure(predictor, folder, client)
            attention = install_attention(model.tracker)
            client.pipe = Counts()
        else:
            baseline, ref = measure(
                predictor, folder, PredictiveClient(Counts(), {}, None, (), pos)
            )
            client.optimize(model)
        candidate, test = measure(predictor, folder, client)
        equal = sum(
            x[:2] == y[:2] and np.array_equal(x[2], y[2])
            for x, y in zip(ref, test, strict=True)
        )
        if len(test) != 48 or not candidate["stages"].get("temporal_fusion"):
            raise RuntimeError("Incomplete temporal probe")
        modes = ("adaptive", "continuity") if attention else ("predictive", "adaptive")
        if decisions is not None:
            modes = ("pipeline", "scheduled_memory")
            if equal != len(test):
                raise RuntimeError("Scheduled SAM 3 probe changed masks or IDs")
        profile = {
            modes[0]: baseline,
            modes[1]: candidate,
            "decisions": decisions,
            "attention": attention,
            "identical_frames": equal,
            "cache": model.tracker._frc_cache_counts(),
            "probe_s": time.monotonic() - start,
        }
        (Path(os.environ["FRC_LOGS"]) / "sam3-profile.json").write_text(
            json.dumps(profile)
        )
        print(
            "GPU probe completed",
            equal,
            "of",
            len(test),
            "identical frames",
            flush=True,
        )


if __name__ == "__main__":
    main()
