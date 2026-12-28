"""Torch predictor construction, tensor memory and version compatibility for SAM 3."""

from __future__ import annotations

import concurrent.futures
import os
import threading
from typing import Any

import numpy as np
from web.model_device import best_device


def build_on_fresh_thread(fn, *args, **kwargs):
    """Run ``fn(*args, **kwargs)`` on a new short-lived thread and return its
    result (re-raising its exception), so the caller's thread-local torch
    state comes back exactly as it was.

    Why: upstream SAM3 predictors do ``self.bf16_context =
    torch.autocast("cuda", bfloat16); self.bf16_context.__enter__()`` in
    ``__init__`` and never exit it (``Sam3TrackerPredictor``,
    ``Sam3MultiplexVideoPredictor``, the multiplex base classes). Autocast
    state and its weight-cast cache are thread-local, so building per job on
    a pooled ``asyncio.to_thread`` worker left that worker at autocast nesting
    >= 1 forever: ``torch.autocast.__exit__`` never reached nesting 0, never
    called ``clear_autocast_cache()``, and every bf16 weight cast later made
    on that thread (~550 MB of SAM3 ViT casts per job) stayed cached for the
    life of the process; any other work landing on the poisoned worker (YOLO,
    embedder) silently ran under bf16 autocast. Built here, the leaked
    contexts die with the build thread. All SAM3 compute already runs under
    an explicit autocast (``mask_tracker._propagate`` /
    ``_selective_propagate``; upstream ``Sam3BasePredictor.add_prompt``).

    The caller's current CUDA device (thread-local in the CUDA runtime) is
    carried over when CUDA is already initialised, so device-defaulting
    builders (``torch.cuda.current_device()``) see the same device."""
    device = None
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            device = torch.cuda.current_device()
    except Exception:
        device = None

    out: dict = {}

    def _target() -> None:
        try:
            if device is not None:
                import torch
                torch.cuda.set_device(device)
            out["value"] = fn(*args, **kwargs)
        except BaseException as exc:  # re-raised on the caller's thread
            out["error"] = exc

    t = threading.Thread(target=_target, name="sam3-build", daemon=True)
    t.start()
    t.join()
    if "error" in out:
        raise out["error"]
    return out.get("value")


def _shim_init_state_drop_state_offload(model: Any) -> None:
    """Sam3BasePredictor.start_session unconditionally forwards
    offload_state_to_cpu into model.init_state(**kwargs), but the 3.1
    multiplex model's init_state doesn't accept it — every session raised
    TypeError and all views fell to the no-SAM3 fallback (qm11 2026-07-20
    A/B). Shim the built model's init_state to accept-and-drop the kwarg,
    signature-guarded so a fixed upstream disables it."""
    import functools
    import inspect

    init_state = getattr(model, "init_state", None)
    if init_state is None:
        return
    try:
        params = inspect.signature(init_state).parameters
    except (TypeError, ValueError):
        params = {}
    accepts = "offload_state_to_cpu" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts:
        return

    @functools.wraps(init_state)
    def _drop_state_offload(*a, offload_state_to_cpu=False,
                            _orig=init_state, **kw):
        return _orig(*a, **kw)

    model.init_state = _drop_state_offload


def _shim_fetch_tolerate_uncached_frame(model: Any) -> None:
    """When no add/refine was accepted since the previous propagate, the
    multiplex model routes the request to ``propagation_fetch``, whose
    ``fetch_and_process_single_frame_results`` indexes
    ``cached_frame_outputs[frame_idx]`` unguarded — any frame never
    propagated raises a bare ``KeyError: <frame_idx>``. Base SAM3 does
    ``cached_frame_outputs.get(frame_idx, {})`` and yields an empty frame;
    mirror that by inserting an empty placeholder for the duration of the
    call only (no cached state is left behind)."""
    import functools

    fetch = getattr(model, "fetch_and_process_single_frame_results", None)
    if fetch is None or getattr(fetch, "_frc_uncached_frame_shim", False):
        return

    @functools.wraps(fetch)
    def _fetch_tolerating_uncached(inference_state, frame_idx, *a,
                                   _orig=fetch, **kw):
        cache = inference_state.get("cached_frame_outputs") \
            if isinstance(inference_state, dict) else None
        if not isinstance(cache, dict) or frame_idx in cache:
            return _orig(inference_state, frame_idx, *a, **kw)
        placeholder: dict = {}
        cache[frame_idx] = placeholder
        try:
            return _orig(inference_state, frame_idx, *a, **kw)
        finally:
            if cache.get(frame_idx) is placeholder:
                del cache[frame_idx]

    _fetch_tolerating_uncached._frc_uncached_frame_shim = True
    model.fetch_and_process_single_frame_results = _fetch_tolerating_uncached


def _shim_build_output_keep_refined(model: Any) -> None:
    """The multiplex ``_build_sam2_output(state, frame_idx, refined)`` opens
    with ``if frame_idx not in cached_frame_outputs: return {}`` — it DROPS
    the freshly propagated (refined) masks on any frame without a cached
    entry. Meta's demo flow always runs a text-prompt ``propagation_full``
    first, which caches every frame; pure instance-prompt tracking never
    does, so every propagated frame came back empty and masks survived only
    on prompt frames (2026-11-06 offline A/B: SAM2 produced masks for all
    objects, output was ``{}``). Base SAM3 starts from
    ``cached.get(frame_idx, {})`` and overlays the refined masks; mirror that
    with a call-scoped empty placeholder so the upstream overlay (and its
    non-None assert) still runs and no cached state is left behind."""
    import functools

    build = getattr(model, "_build_sam2_output", None)
    if build is None or getattr(build, "_frc_keep_refined_shim", False):
        return

    @functools.wraps(build)
    def _build_keeping_refined(inference_state, frame_idx, *a, _orig=build, **kw):
        cache = inference_state.get("cached_frame_outputs") \
            if isinstance(inference_state, dict) else None
        if not isinstance(cache, dict) or frame_idx in cache:
            return _orig(inference_state, frame_idx, *a, **kw)
        placeholder: dict = {}
        cache[frame_idx] = placeholder
        try:
            return _orig(inference_state, frame_idx, *a, **kw)
        finally:
            if cache.get(frame_idx) is placeholder:
                del cache[frame_idx]

    _build_keeping_refined._frc_keep_refined_shim = True
    model._build_sam2_output = _build_keeping_refined


# Conditioning frames (prompt/refine frames) whose heavy memory tensors the
# multiplex memory bound keeps per object state: the first (initial prompt)
# plus this many temporally closest to the frame being tracked.
SAM3_MULTIPLEX_COND_MEM_FRAMES = 6
# Heavy per-frame tensors dropped from out-of-window frame outputs; the small
# ones (pred_masks, object_score_logits, obj_ptr, ...) stay so every upstream
# lookup still finds its frame entry.
_MUX_HEAVY_KEYS = ("maskmem_features", "maskmem_pos_enc", "image_features",
                   "image_pos_enc", "pred_masks_high_res")


def _trim_cond_memory(output_dict: dict, frame_idx: int, keep: int) -> int:
    """Drop heavy tensors from conditioning-frame outputs outside {first} ∪
    {``keep`` temporally closest to ``frame_idx``}. Entries are replaced by
    trimmed copies, never deleted (preflight asserts consolidated cond frame
    indices exist in output_dict; the memory gather skips an entry whose
    ``maskmem_features`` is None). Returns how many entries were trimmed."""
    cond = output_dict.get("cond_frame_outputs") if isinstance(output_dict, dict) else None
    if not isinstance(cond, dict) or len(cond) <= keep + 1:
        return 0
    keys = sorted(cond)
    keepers = {keys[0]} | set(sorted(keys, key=lambda t: abs(t - frame_idx))[:keep])
    n = 0
    for t in keys:
        out = cond[t]
        if t in keepers or not isinstance(out, dict):
            continue
        if any(out.get(k) is not None for k in _MUX_HEAVY_KEYS):
            cond[t] = {k: v for k, v in out.items() if k not in _MUX_HEAVY_KEYS}
            n += 1
    return n


def _trim_non_cond_memory(output_dict: dict, frame_idx: int, window: int) -> int:
    """Drop heavy tensors from non-conditioning frame outputs more than
    ``window`` frames from ``frame_idx`` (entries kept, trimmed in place of
    deletion, same contract as _trim_cond_memory). Returns entries trimmed."""
    nc = output_dict.get("non_cond_frame_outputs") if isinstance(output_dict, dict) else None
    if not isinstance(nc, dict):
        return 0
    n = 0
    for t in list(nc):
        out = nc[t]
        if abs(t - frame_idx) <= window or not isinstance(out, dict):
            continue
        if any(out.get(k) is not None for k in _MUX_HEAVY_KEYS):
            nc[t] = {k: v for k, v in out.items() if k not in _MUX_HEAVY_KEYS}
            n += 1
    return n


def _shim_bound_tracker_memory(model: Any) -> None:
    """Instance-prompted objects each get a singleton SAM2 state whose
    per-frame memory is laid out in multiplex ("mux") space -- ~19 MB of
    maskmem per object per frame, ~30x SAM2's -- and the multiplex tracker
    keeps EVERY propagated (non-cond) and prompted (cond) frame's memory (its
    ``trim_past_non_cond_mem_for_eval`` path is never reached by the
    interactive per-frame step). Offline, VRAM grew ~0.27 GB/frame with 3
    objects and the qm11 auto-only job OOM'd every view ~20 frames in
    (2026-11-06). After each propagated frame, trim heavy tensors outside
    what memory attention can read:
    - non-cond: frames > r * num_maskmem away (attention reads the previous
      num_maskmem - 1 frames when use_memory_selection is off);
    - cond: all but the first and the ``SAM3_MULTIPLEX_COND_MEM_FRAMES``
      closest (attention reads max_cond_frames_in_attn=4 closest, plus any
      unselected cond frame inside the num_maskmem window)."""
    import functools

    step = getattr(model, "_propogate_tracker_one_frame_local_gpu", None)
    if step is None or getattr(step, "_frc_bound_memory_shim", False):
        return
    tracker = getattr(model, "tracker", None)
    if getattr(tracker, "use_memory_selection", False):
        return  # memory selection may read far frames; don't trim under it
    window = int(getattr(tracker, "memory_temporal_stride_for_eval", 1) or 1) * \
        int(getattr(tracker, "num_maskmem", 7) or 7)

    @functools.wraps(step)
    def _step_bounding_memory(inference_states, frame_idx, *a, _orig=step, **kw):
        result = _orig(inference_states, frame_idx, *a, **kw)
        for s in inference_states or ():
            if isinstance(s, dict):
                od = s.get("output_dict")
                _trim_non_cond_memory(od, int(frame_idx), window)
                _trim_cond_memory(od, int(frame_idx),
                                  SAM3_MULTIPLEX_COND_MEM_FRAMES)
        return result

    _step_bounding_memory._frc_bound_memory_shim = True
    model._propogate_tracker_one_frame_local_gpu = _step_bounding_memory


def _tracker_probs_for(obj_ids: Any, scores: Any) -> np.ndarray:
    """``out_tracker_probs`` aligned with ``obj_ids`` from upstream's
    ``obj_id_to_tracker_score`` ({obj_id: float | 0-d tensor}). An id with no
    score, or a score outside [0, 1] (upstream marks removed objects -1e4),
    gets NaN; the adapter then drops the whole frame's probs."""
    if hasattr(obj_ids, "detach"):
        obj_ids = obj_ids.detach().cpu().numpy()
    ids = np.asarray(obj_ids if obj_ids is not None else [],
                     dtype=np.int64).reshape(-1)
    table: dict[int, float] = {}
    if isinstance(scores, dict):
        for k, v in scores.items():
            try:
                table[int(k)] = float(v.item() if hasattr(v, "item") else v)
            except (TypeError, ValueError):
                continue
    probs = np.full(ids.shape[0], np.nan, dtype=np.float64)
    for i, oid in enumerate(ids.tolist()):
        p = table.get(int(oid))
        if p is not None and 0.0 <= p <= 1.0:
            probs[i] = p
    return probs


def _shim_postprocess_tracker_probs(model: Any) -> None:
    """Base SAM3 ``_postprocess_output`` computes ``out_tracker_probs`` (the
    per-object tracker score, sigmoid of the object-score logit; 1.0 on a
    prompt/refine frame) for its non-overlap constraint and then DROPS it:
    the returned dict carries only ``out_probs`` (the first-frame DETECTION
    score, pinned to 1.0 for box-prompted objects). Re-attach it, aligned
    with ``out_obj_ids``, so the adapter's ``tracker_prob`` stops being
    always-None. Payload only: the prob-conditioned gates default off.
    Instance-level wrap like the multiplex shims; idempotent; a fixed
    upstream (key already present) is left untouched."""
    import functools

    post = getattr(model, "_postprocess_output", None)
    if post is None or getattr(post, "_frc_tracker_probs_shim", False):
        return

    @functools.wraps(post)
    def _postprocess_with_tracker_probs(inference_state, out, *a,
                                        _orig=post, **kw):
        outputs = _orig(inference_state, out, *a, **kw)
        if (isinstance(outputs, dict) and isinstance(out, dict)
                and "out_tracker_probs" not in outputs):
            outputs["out_tracker_probs"] = _tracker_probs_for(
                outputs.get("out_obj_ids"), out.get("obj_id_to_tracker_score"))
        return outputs

    _postprocess_with_tracker_probs._frc_tracker_probs_shim = True
    model._postprocess_output = _postprocess_with_tracker_probs


def _install_multiplex_shims(model: Any) -> None:
    """Compat shims for the SAM 3.1 multiplex model (no-op without a model)."""
    if model is None:
        return
    _shim_init_state_drop_state_offload(model)
    _shim_fetch_tolerate_uncached_frame(model)
    _shim_build_output_keep_refined(model)
    _shim_bound_tracker_memory(model)


def _is_multiplex_model(model: Any) -> bool:
    """True for SAM 3.1 multiplex model classes (their
    ``_prepare_backbone_feats`` has the same signature but different state
    layout, so the base-SAM3 skip-detector replacement must never land there)."""
    return any("multiplex" in cls.__name__.lower()
               for cls in type(model).__mro__)


def install_skip_detector_heads(model: Any) -> bool:
    """Replace base SAM3's ``_prepare_backbone_feats`` with a backbone-only
    version (the ``sam3_skip_detector_heads`` knob).

    On the instance-prompt (``propagation_partial``) path, and for every
    instance add/refine, upstream ``_prepare_backbone_feats`` calls
    ``run_backbone_and_detection`` and DISCARDS the detections: only
    ``feature_cache[frame_idx]`` (tracker backbone features) is consumed. The
    DETR encoder/decoder/seg heads/NMS cost ~33-38 ms/frame. This computes just
    ``detector.backbone.forward_image`` + the tracker neck convs, matching the
    upstream cache entry exactly (bf16 cast of the 3 FPN levels as upstream's
    all-gather does, ``vision_pos_enc`` passed through as the list, previous
    frame popped). Offline 2026-11-06: byte-identical masks, -36 ms/frame.

    ``propagation_full`` (text/VG propagation) calls
    ``run_backbone_and_detection`` directly and is untouched.

    Guarded like the multiplex shims: returns False (and logs) without
    touching the model unless it has the expected shape; idempotent.
    """
    import functools
    import inspect

    if model is None:
        return False
    orig = getattr(model, "_prepare_backbone_feats", None)
    if orig is None:
        print("  [SAM3] skip_detector_heads: model has no _prepare_backbone_feats "
              "— not installed")
        return False
    if getattr(orig, "_frc_skip_detector_shim", False):
        return True
    if _is_multiplex_model(model):
        print("  [SAM3] skip_detector_heads: multiplex model — not installed")
        return False
    detector = getattr(model, "detector", None)
    backbone = getattr(detector, "backbone", None)
    decoder = getattr(getattr(model, "tracker", None), "sam_mask_decoder", None)
    if not callable(getattr(backbone, "forward_image", None)) or decoder is None \
            or not callable(getattr(decoder, "conv_s0", None)) \
            or not callable(getattr(decoder, "conv_s1", None)):
        print("  [SAM3] skip_detector_heads: missing detector.backbone.forward_image "
              "or tracker.sam_mask_decoder.conv_s0/conv_s1 — not installed")
        return False
    try:
        params = list(inspect.signature(orig).parameters)
    except (TypeError, ValueError):
        params = []
    if params != ["inference_state", "frame_idx", "reverse"]:
        print(f"  [SAM3] skip_detector_heads: unexpected _prepare_backbone_feats "
              f"signature {params} — not installed")
        return False

    import torch

    fallback_logged = [False]

    @functools.wraps(orig)
    def _prepare_backbone_feats(inference_state, frame_idx, reverse, _orig=orig):
        input_batch = inference_state["input_batch"]
        feature_cache = inference_state["feature_cache"]
        if frame_idx in feature_cache:
            return
        img = input_batch.img_batch[frame_idx]
        image = img.unsqueeze(0).to(dtype=torch.float32, device=model.device)
        bb = model.detector.backbone.forward_image(image)
        sam2_out = bb.get("sam2_backbone_out") if isinstance(bb, dict) else None
        if not isinstance(sam2_out, dict) or "backbone_fpn" not in sam2_out \
                or "vision_pos_enc" not in sam2_out:
            # Unknown backbone layout: never break tracking, run upstream.
            if not fallback_logged[0]:
                fallback_logged[0] = True
                keys = list(bb) if isinstance(bb, dict) else type(bb).__name__
                print(f"  [SAM3] skip_detector_heads: unexpected backbone output "
                      f"{keys} — falling back to the full detector path")
            return _orig(inference_state, frame_idx, reverse)
        # Upstream casts these to bf16 for its all-gather; keep parity.
        fpn = [x.to(torch.bfloat16) for x in sam2_out["backbone_fpn"]]
        sam_mask_decoder = model.tracker.sam_mask_decoder
        tracker_backbone_fpn = [
            sam_mask_decoder.conv_s0(fpn[0]),
            sam_mask_decoder.conv_s1(fpn[1]),
            fpn[2],  # fpn_2 doesn't need conv (upstream)
        ]
        feature_cache[frame_idx] = (
            input_batch.img_batch[frame_idx],
            {"tracker_backbone_out": {
                "vision_features": tracker_backbone_fpn[-1],
                "vision_pos_enc": sam2_out["vision_pos_enc"],
                "backbone_fpn": tracker_backbone_fpn,
            }},
        )
        # remove old features to save GPU memory (upstream)
        feature_cache.pop(frame_idx - 1 if not reverse else frame_idx + 1, None)

    _prepare_backbone_feats._frc_skip_detector_shim = True
    model._prepare_backbone_feats = _prepare_backbone_feats
    return True


# ── sam3_frame_load_workers: threaded chunk-session frame loader ──────────
#
# Every chunk session open (start_session -> io_utils.load_resource_as_video_
# frames -> load_video_frames -> load_video_frames_from_image_folder, all
# resolved through io_utils module globals at call time) decodes + resizes the
# chunk's JPEGs one at a time with PIL. PIL decode/resize release the GIL, so
# fanning upstream's own per-frame ``_load_img_as_tensor`` over a thread pool
# is byte-identical and much faster on many-core hosts (Nov 12 RunPod
# microbench: session open 8.3 s -> 1.2 s at 16 threads).

_FRAME_LOAD_POOL: Any = None
_FRAME_LOAD_POOL_WORKERS = 0
_FRAME_LOAD_POOL_LOCK = threading.Lock()
_ORIG_LOAD_FROM_IMAGE_FOLDER: Any = None


def _frame_load_pool(workers: int) -> Any:
    """Module-shared executor, created lazily and reused across sessions;
    recreated only when a larger worker count is requested.

    The replaced pool is NOT shut down: under sam3_parallel_views several
    views open chunk sessions concurrently, and another thread may hold the
    old pool between fetching it and (or during) ``pool.map``'s submit loop
    — ``shutdown`` there raises "cannot schedule new futures after
    shutdown" and loses that view. Dropping the reference is enough: once
    the last in-flight map releases it, the executor is garbage-collected
    and its weakref callback wakes the idle workers to exit."""
    global _FRAME_LOAD_POOL, _FRAME_LOAD_POOL_WORKERS
    with _FRAME_LOAD_POOL_LOCK:
        if _FRAME_LOAD_POOL is None or workers > _FRAME_LOAD_POOL_WORKERS:
            _FRAME_LOAD_POOL = concurrent.futures.ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="sam3-frame-load")
            _FRAME_LOAD_POOL_WORKERS = workers
        return _FRAME_LOAD_POOL


def _make_threaded_loader(orig: Any, workers: int) -> Any:
    from sam3.model import io_utils

    def load_video_frames_from_image_folder(
        image_folder,
        image_size,
        offload_video_to_cpu,
        img_mean,
        img_std,
        async_loading_frames,
    ):
        # Lazy (async) loader: upstream path unchanged.
        if async_loading_frames:
            return orig(
                image_folder=image_folder,
                image_size=image_size,
                offload_video_to_cpu=offload_video_to_cpu,
                img_mean=img_mean,
                img_std=img_std,
                async_loading_frames=async_loading_frames,
            )
        import torch

        # Below mirrors upstream exactly except the per-frame map.
        frame_names = [
            p
            for p in os.listdir(image_folder)
            if os.path.splitext(p)[-1].lower() in io_utils.IMAGE_EXTS
        ]
        try:
            frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))
        except ValueError:
            io_utils.logger.warning(
                f'frame names are not in "<frame_index>.<img_ext>" format: '
                f"{frame_names[:5]=}, falling back to lexicographic sort."
            )
            frame_names.sort()
        num_frames = len(frame_names)
        if num_frames == 0:
            raise RuntimeError(f"no images found in {image_folder}")
        img_paths = [os.path.join(image_folder, n) for n in frame_names]
        img_mean = torch.tensor(img_mean, dtype=torch.float16)[:, None, None]
        img_std = torch.tensor(img_std, dtype=torch.float16)[:, None, None]

        images = torch.zeros(num_frames, 3, image_size, image_size,
                             dtype=torch.float16)
        video_height, video_width = None, None
        pool = _frame_load_pool(workers)
        load_one = io_utils._load_img_as_tensor
        for n, (img, video_height, video_width) in enumerate(
            pool.map(lambda p: load_one(p, image_size), img_paths)
        ):
            images[n] = img
        if not offload_video_to_cpu:
            gpu = best_device()
            images = images.to(gpu)
            img_mean = img_mean.to(gpu)
            img_std = img_std.to(gpu)
        images -= img_mean
        images /= img_std
        return images, video_height, video_width

    load_video_frames_from_image_folder._frc_threaded_loader = True
    load_video_frames_from_image_folder._frc_workers = workers
    return load_video_frames_from_image_folder


def install_threaded_frame_loader(workers: int) -> bool:
    """Monkeypatch ``sam3.model.io_utils.load_video_frames_from_image_folder``
    with a byte-identical thread-pooled version (the
    ``sam3_frame_load_workers`` knob). Idempotent; a later call with more
    workers re-installs with the larger pool. ``workers <= 1`` = no install.
    Returns True when the threaded loader is in place."""
    global _ORIG_LOAD_FROM_IMAGE_FOLDER
    workers = int(workers or 0)
    if workers <= 1:
        return False
    try:
        from sam3.model import io_utils
    except Exception as exc:
        print(f"  [SAM3] threaded frame loader: sam3 not importable ({exc!r}) "
              "— not installed")
        return False
    current = io_utils.load_video_frames_from_image_folder
    if getattr(current, "_frc_threaded_loader", False):
        if int(getattr(current, "_frc_workers", 0)) >= workers:
            return True
    else:
        _ORIG_LOAD_FROM_IMAGE_FOLDER = current
    io_utils.load_video_frames_from_image_folder = _make_threaded_loader(
        _ORIG_LOAD_FROM_IMAGE_FOLDER, workers)
    return True


def _uninstall_threaded_frame_loader() -> None:
    """Test helper: restore upstream's loader and drop the shared pool."""
    global _ORIG_LOAD_FROM_IMAGE_FOLDER, _FRAME_LOAD_POOL, _FRAME_LOAD_POOL_WORKERS
    try:
        from sam3.model import io_utils
    except Exception:
        return
    if _ORIG_LOAD_FROM_IMAGE_FOLDER is not None:
        io_utils.load_video_frames_from_image_folder = _ORIG_LOAD_FROM_IMAGE_FOLDER
        _ORIG_LOAD_FROM_IMAGE_FOLDER = None
    with _FRAME_LOAD_POOL_LOCK:
        if _FRAME_LOAD_POOL is not None:
            _FRAME_LOAD_POOL.shutdown(wait=True)
        _FRAME_LOAD_POOL = None
        _FRAME_LOAD_POOL_WORKERS = 0
