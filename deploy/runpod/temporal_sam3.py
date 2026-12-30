"""Inference-only temporal caches and window-aware batching for base SAM 3."""

from collections import OrderedDict
from functools import lru_cache, wraps

import torch


class MemoryDecisions:
    """Start CUDA score readback before the next frame needs the decision."""

    def __init__(self):
        self.pending = OrderedDict()
        self.stats = {"submitted": 0, "consumed": 0, "waited": 0, "evicted": 0}

    def submit(self, score, threshold):
        if not score.is_cuda or score.numel() != 1:
            return
        # Compare at the original precision on the producer's stream.
        # Hold the immutable score itself, so a correction is always a miss.
        host = torch.empty((), dtype=torch.bool, pin_memory=True)
        host.copy_((score > threshold).reshape(()), non_blocking=True)
        ready = torch.cuda.current_stream(score.device).record_event()
        self.pending[score, threshold] = host, ready
        self.stats["submitted"] += 1
        if len(self.pending) > 128:
            self.pending.popitem(last=False)
            self.stats["evicted"] += 1

    def read(self, score, threshold):
        pair = self.pending.pop((score, threshold), None)
        if pair is None:
            return bool(score > threshold)
        host, ready = pair
        self.stats["consumed"] += 1
        if not ready.query():
            self.stats["waited"] += 1
            ready.synchronize()
        return bool(host.item())


def schedule_memory(tracker):
    if not getattr(tracker, "_frc_temporal", False) or not tracker.use_memory_selection:
        raise ValueError("Expected the cached base SAM 3 memory selector")
    if getattr(tracker, "_frc_decisions", None) is not None:
        return tracker._frc_decisions.stats
    decisions = tracker._frc_decisions = MemoryDecisions()
    original = tracker.cal_mem_score

    @wraps(original)
    def calculate(*args, **kwargs):
        score = original(*args, **kwargs)
        decisions.submit(score, tracker.mf_threshold)
        return score

    tracker.cal_mem_score = calculate
    return decisions.stats


def install_temporal_cache(tracker):
    """Reuse read-only results on one frozen tracker, never its recurrent state."""
    if tracker.training:
        raise ValueError("Temporal cache requires eval mode")
    if getattr(tracker, "_frc_temporal", False):
        return
    tracker._frc_temporal = True

    # SAM 3 produces a new immutable scalar for every frame/refinement.
    # Keep the GPU comparison (including bf16 rounding) but read it back once.
    @lru_cache(maxsize=512)
    def eligible(score, threshold):
        decisions = getattr(tracker, "_frc_decisions", None)
        if decisions is not None:
            return decisions.read(score, threshold)
        return bool(score > threshold)

    # Same ordering as the pinned base tracker. The previous frame is always
    # included, even if unscored. Never cache chosen indices across corrections.
    def select(output_dict, track_in_reverse, frame_idx, num_frames, r):
        if frame_idx == (num_frames - 1 if track_in_reverse else 0):
            return []
        direction = 1 if track_in_reverse else -1
        previous = frame_idx + direction
        stop = num_frames if track_in_reverse else 0
        limit = min(num_frames, tracker.max_obj_ptrs_in_encoder) - 1
        frames = output_dict["non_cond_frame_outputs"]
        selected = []
        for i in range(previous, stop, r * direction):
            score = frames.get(i, {}).get("eff_iou_score")
            if score is None:
                continue
            if eligible(score, tracker.mf_threshold):
                selected.append(i)
            if len(selected) >= limit:
                break
        selected.reverse()
        if previous not in selected:
            selected.append(previous)
        return selected

    if tracker.use_memory_selection:
        tracker.frame_filter = select

    # All workers use one inference device and precision. Include stream and
    # autocast in the keys so a cached tensor never crosses unsynchronized streams.
    def context():
        device = torch.device(tracker.device)
        stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        return (
            stream,
            torch.is_autocast_enabled(device.type),
            torch.get_autocast_dtype(device.type),
        )

    prompt = tracker.sam_prompt_encoder
    dense = prompt.get_dense_pe
    temporal = tracker._get_tpos_enc

    @lru_cache(maxsize=4)
    def grid(key):
        return dense()

    @lru_cache(maxsize=256)
    def position(key, relative, device, maximum, dummy):
        return temporal(relative, device, maximum, dummy)

    prompt.get_dense_pe = lambda: grid(context())

    def encode(rel_pos_list, device, max_abs_pos=None, dummy=False):
        return position(context(), tuple(rel_pos_list), device, max_abs_pos, dummy)

    tracker._get_tpos_enc = encode
    tracker._frc_cache_counts = lambda: {
        k: f.cache_info()._asdict()
        for k, f in (
            ("selection", eligible),
            ("grid", grid),
            ("relative_position", position),
        )
    }


def install_window(model):
    """Expose the actual propagation range only while the iterator runs."""
    original = model.propagate_in_video

    @wraps(original)
    def propagate(
        inference_state,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
    ):
        order, _ = model._get_processing_order(
            inference_state, start_frame_idx, max_frame_num_to_track, reverse
        )
        iterator = original(
            inference_state,
            start_frame_idx=start_frame_idx,
            max_frame_num_to_track=max_frame_num_to_track,
            reverse=reverse,
        )
        # A consumer may pause propagation to refine a different frame. A
        # stand-alone prompt must never be treated as a request for a full batch.
        try:
            while True:
                inference_state["_frc_window"] = order
                try:
                    output = next(iterator)
                except StopIteration:
                    return
                finally:
                    inference_state.pop("_frc_window", None)
                yield output
        finally:
            iterator.close()

    model.propagate_in_video = propagate
