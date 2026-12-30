"""One SAM 3 weight owner and batched image encoder for isolated GPU scorers.

Use only on a dedicated single-GPU host. Spawn passes GPU storages once via
PyTorch CUDA IPC. Each scorer then owns one input slot and three output
slots. In predictive mode the scorers instead encode their own future frames
on side streams with the same shared weights. Only counts cross their pipes.
"""

from __future__ import annotations

import json
import os
import runpy
import sys
import threading
import time
from collections import Counter
from contextlib import nullcontext
from multiprocessing.connection import wait
from pathlib import Path

import torch

# Set in each spawned scorer, before loading web.app.
client = None


def sync(tensor):
    if tensor.is_cuda:
        torch.cuda.current_stream(tensor.device).synchronize()


class Client:
    def __init__(self, pipe, weights, image, outputs, positions):
        self.pipe = pipe
        self.weights = weights
        self.image = image
        self.outputs = outputs
        self.positions = positions
        self.lock = threading.Lock()
        self.seq = 0

    def bind(self, model):
        # Only read-only parameters/buffers are shared. Each scorer has its
        # own Python model, inference sessions, object IDs and temporal memory.
        model.load_state_dict(self.weights, strict=True, assign=True)
        model.requires_grad_(False)
        if any(
            p.data_ptr() != self.weights[k].data_ptr()
            for k, p in model.named_parameters()
        ):
            raise RuntimeError("SAM 3 parameter sharing failed")
        model._frc_shared_encoder = self
        print("[SAM3] bound shared weights and batched encoder", flush=True)

    def predictor(self):
        """Construct a private single-GPU session manager without reading weights."""
        from sam3.model.sam3_base_predictor import Sam3BasePredictor
        from sam3.model.sam3_video_predictor import Sam3VideoPredictor
        from sam3.model_builder import build_sam3_video_model

        class LanePredictor(Sam3VideoPredictor):
            def __init__(lane):
                Sam3BasePredictor.__init__(lane)
                lane.async_loading_frames = False
                lane.video_loader_type = "cv2"
                lane.model = build_sam3_video_model(load_from_HF=False, device="cpu")
                self.bind(lane.model)
                # Move non-persistent buffers only. Parameters already live on CUDA.
                lane.model.cuda().eval()

        return LanePredictor()

    def __call__(self, image):
        if image.shape != self.image.shape or image.dtype != self.image.dtype:
            raise ValueError("Unexpected SAM 3 image shape or dtype")
        with self.lock:
            self.image.copy_(image)
            sync(self.image)
            self.seq += 1
            self.pipe.send(self.seq)
            if not self.pipe.poll(90) or self.pipe.recv() != self.seq:
                raise RuntimeError("Shared SAM 3 encoder failed or timed out")
            # The next request can overwrite the slots. Tracker caches must
            # hold independent features, even after the current session ends.
            features = [x.clone() for x in self.outputs]
            sync(self.image)
            return features, list(self.positions)

    def frame(self, model, state, index, reverse):
        image = state["input_batch"].img_batch[index]
        return self(image.unsqueeze(0).to(dtype=torch.float32, device=model.device))


class PredictiveClient(Client):
    """Encode immutable frames only. Tracking memory stays on the consumer stream."""

    stream = None

    def _enqueue(self, model, images, start, step, pending, size=4):
        indices = range(start, start + size * step, step)
        indices = [i for i in indices if 0 <= i < len(images)]
        if not indices:
            return
        device = torch.device(model.device)
        if device.type == "cuda":
            if self.stream is None:
                self.stream = torch.cuda.Stream(device=device)
                print("[SAM3] predictive batches on CUDA side stream", flush=True)
            # The chunk may still be uploading. Keep its storage alive even if
            # a seek or early stop immediately discards this session.
            self.stream.wait_stream(torch.cuda.current_stream(device))
            if images.is_cuda:
                images.record_stream(self.stream)
        with (
            torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
        ):
            batch = images[min(indices) : max(indices) + 1]
            if step < 0:
                batch = batch.flip(0)
            batch = batch.to(device=device, dtype=torch.float32, non_blocking=True)
            levels, _ = features(model, batch)
            ready = self.stream.record_event() if self.stream is not None else None
        for offset, index in enumerate(indices):
            pending[index] = ([x[offset : offset + 1] for x in levels], ready)
        self.pipe.send(len(indices))

    def frame(self, model, state, index, reverse):
        images = state["input_batch"].img_batch
        step = -1 if reverse else 1
        with self.lock:
            # Each inference state owns exactly one immutable camera chunk.
            # Discard speculation after a seek, re-prompt or direction change.
            expected, direction, pending = state.get("_frc_lookahead", (None, None, {}))
            if expected != index or direction != step:
                pending.clear()
            if index not in pending:
                self._enqueue(model, images, index, step, pending)
            levels, ready = pending.pop(index)
            if ready is not None:
                consumer = torch.cuda.current_stream(model.device)
                consumer.wait_event(ready)
                for x in levels:
                    x.record_stream(consumer)
            # Leave two frames of tracking work to overlap the next batch.
            # At most six future features are retained per active session.
            if len(pending) == 2:
                self._enqueue(model, images, index + 3 * step, step, pending)
            state["_frc_lookahead"] = (index + step, step, pending)
            return levels, list(self.positions)


class AdaptiveClient(PredictiveClient):
    """Bound prefetch by the actual propagation span and recent continuity."""

    lead = 1

    def schedule(self, model):
        from .temporal_sam3 import schedule_memory

        stats = schedule_memory(model.tracker)
        self.lead = 2
        print("[SAM3] early memory readback, two-frame lead", flush=True)
        return stats

    def predictor(self):
        predictor = super().predictor()
        self.optimize(predictor.model)
        if os.environ.get("FRC_CONTINUITY") == "1":
            from .attention_sam3 import install_attention

            install_attention(predictor.model.tracker)
        if os.environ.get("FRC_SCHEDULED_MEMORY") == "1":
            self.schedule(predictor.model)
        return predictor

    def optimize(self, model):
        from .temporal_sam3 import install_temporal_cache, install_window

        install_temporal_cache(model.tracker)
        install_window(model)

    def frame(self, model, state, index, reverse):
        images = state["input_batch"].img_batch
        step = -1 if reverse else 1
        order = state.get("_frc_window", range(0))
        in_window = index in order and order.step == step
        with self.lock:
            pending = state.setdefault("_frc_future", {})
            expected, streak = state.get("_frc_sequence", (None, 0))
            streak = streak + 1 if expected == (index, step) else 1
            state["_frc_sequence"] = ((index + step, step), streak)
            # Keep usable speculative frames through a short re-prompt.
            # Drop everything outside the new window on a discontinuity.
            if in_window:
                for i in list(pending):
                    if i not in order or not 0 <= (i - index) * step < 4 + self.lead:
                        del pending[i]

            def fill(start):
                if not in_window:
                    size = 1
                else:
                    size = min(4 if streak >= 3 else 2, (order.stop - start) * step)
                    for offset in range(size):
                        if start + offset * step in pending:
                            size = offset
                            break
                if size > 0:
                    self._enqueue(model, images, start, step, pending, size)

            if index not in pending:
                fill(index)
            levels, ready = pending.pop(index)
            if ready is not None:
                consumer = torch.cuda.current_stream(model.device)
                consumer.wait_event(ready)
                for x in levels:
                    x.record_stream(consumer)
            if in_window and len(pending) <= self.lead:
                # Keep the first two warmup batches unchanged. Once a run is
                # established, give the side stream two tracker steps of lead.
                start = index + step
                while start in pending:
                    start += step
                fill(start)
            # Zero is telemetry for one consumed feature, never an encoder batch.
            self.pipe.send(0)
            return levels, list(self.positions)


def collect(pipes, window_s):
    """Block for the first request. Bound the wait even if a lane is idle."""
    ready = wait(pipes)
    end = time.monotonic() + window_s
    while len(ready) < len(pipes):
        remaining = end - time.monotonic()
        if remaining <= 0:
            break
        more = wait([p for p in pipes if p not in ready], timeout=remaining)
        if not more:
            break
        ready.extend(more)
    return ready


def dispatch(slots, encode, window_s=0.006):
    ready = collect(list(slots), window_s)
    requests = [(pipe, pipe.recv()) for pipe in ready]
    batch = torch.cat([slots[p][0] for p in ready], dim=0)
    outputs = encode(batch)
    if any(out.shape[0] != len(ready) for out in outputs):
        raise ValueError("Shared encoder output batch size mismatch")
    for i, pipe in enumerate(ready):
        for dst, src in zip(slots[pipe][1], outputs, strict=True):
            dst.copy_(src[i : i + 1])
    # A pipe acknowledgement is sent only after CUDA completed all writes.
    sync(batch)
    for pipe, seq in requests:
        pipe.send(seq)
    return len(ready)


def worker(lane, root, logs, pipe, weights, image, outputs, positions):
    base = root if lane == 0 else Path(f"{root}-{lane}")
    os.chdir(base)
    # run_path doesn't add the script directory like "python web/app.py".
    # Startup imports database from the lane's own web/ directory.
    sys.path[:0] = [str(base), str(base / "web")]
    port = 8004 + lane
    name = f"server-{port}" if lane else "server"
    os.environ.update(FRC_APP=str(base), FRC_PORT=str(port), FRC_HOST="127.0.0.1")
    with (logs / f"{name}.log").open("a") as f:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
    (logs / f"{name}.pid").write_text(str(os.getpid()))
    # When launched with -m, __mp_main__ and the imported module differ.
    from deploy.runpod import shared_sam3

    cls = PredictiveClient if os.environ.get("FRC_SAM3_PREDICTIVE") == "1" else Client
    if os.environ.get("FRC_SAM3_ADAPTIVE") == "1":
        cls = AdaptiveClient
    shared_sam3.client = cls(pipe, weights, image, outputs, positions)
    runpy.run_path(str(base / "web/app.py"), run_name="__main__")


def features(model, images):
    raw = model.detector.backbone.forward_image(images)["sam2_backbone_out"]
    fpn = [level.to(torch.bfloat16) for level in raw["backbone_fpn"]]
    decoder = model.tracker.sam_mask_decoder
    return (decoder.conv_s0(fpn[0]), decoder.conv_s1(fpn[1]), fpn[2]), raw[
        "vision_pos_enc"
    ]


def main():
    from sam3.model_builder import build_sam3_video_predictor

    from web.field.sam3_tracker import build_on_fresh_thread

    torch.set_num_threads(1)
    ctx = torch.multiprocessing.get_context("spawn")
    root = Path.cwd()
    logs = Path(os.environ["FRC_LOGS"])
    predictor = build_on_fresh_thread(
        build_sam3_video_predictor,
        checkpoint_path=os.environ["SAM3_CHECKPOINT"],
        compile=False,
    )
    model = predictor.model.eval().requires_grad_(False)
    weights = model.state_dict()
    shape = (1, 3, model.image_size, model.image_size)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        proto, pos = features(model, torch.zeros(shape, device="cuda"))
        # Base SAM 3 caches sine positions by spatial size alone. Every
        # request here uses the same 1008-square encoder input.
        positions = tuple(x.contiguous() for x in pos)
    torch.cuda.synchronize()
    slots = {}
    predictive = os.environ.get("FRC_SAM3_PREDICTIVE") == "1"
    children = []
    try:
        lanes = int(os.environ.get("FRC_SAM3_LANES", "4"))
        if lanes not in (4, 5, 6):
            raise ValueError("Expected four, five or six shared scorers")
        for lane in range(lanes):
            parent, child = ctx.Pipe()
            image = None if predictive else torch.empty(shape, device="cuda")
            outputs = () if predictive else tuple(torch.empty_like(x) for x in proto)
            slots[parent] = image, outputs
            proc = ctx.Process(
                target=worker,
                args=(lane, root, logs, child, weights, image, outputs, positions),
            )
            proc.start()
            children.append(proc)
            child.close()
        histogram = Counter()
        batches = 0
        consumed = 0
        path = logs / "sam3-batches.json"
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            while True:
                if predictive:
                    for pipe in wait(list(slots)):
                        size = pipe.recv()
                        if size == 0:
                            consumed += 1
                            continue
                        histogram[size] += 1
                        batches += 1
                else:
                    size = dispatch(slots, lambda x: features(model, x)[0])
                    histogram[size] += 1
                    batches += 1
                if batches == 1 or batches % 100 == 0:
                    print("SAM 3 encoder batches", dict(histogram), flush=True)
                # Keep an exact count for the benchmark even if workers finish
                # at different times. Use an atomic replace for SSH readers.
                tmp = path.with_suffix(".tmp")
                counts = dict(histogram)
                if consumed:
                    counts["consumed"] = consumed
                tmp.write_text(json.dumps(counts))
                tmp.replace(path)
    finally:
        for proc in children:
            proc.terminate()
        for proc in children:
            proc.join(timeout=5)


if __name__ == "__main__":
    main()
