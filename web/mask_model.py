"""SAM tensor bindings for a single private model process.

The caller owns frame numbering, seeds, propagation ranges and object lifetime.
Only the predictor's current session and output iterator live here.
"""

from __future__ import annotations

import base64
import sys

import numpy as np
import torch

from web.model_device import autocast_device_type, best_device


def _numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _packed(ids, masks, probs, frame):
    """Serialize boolean tensor planes without converting each pixel to JSON."""
    keys = _numpy(ids).reshape(-1).tolist()
    if not keys:
        return {"index": frame}
    planes = _numpy(masks)
    height, width = planes.shape[-2:]
    planes = planes.reshape(len(keys), height * width)
    data = np.packbits(planes > 0, axis=-1)
    scores = _numpy(probs).reshape(-1) if probs is not None else []
    return {
        "index": frame,
        "height": height,
        "width": width,
        "masks": [
            {
                "id": int(key),
                "bits": base64.b64encode(plane).decode("ascii"),
                "prob": float(scores[i])
                if i < len(scores) and np.isfinite(scores[i])
                else None,
            }
            for i, (key, plane) in enumerate(zip(keys, data))
        ],
    }


def _prepare_sam3():
    if sys.platform == "darwin":
        from web.field import sam3_mps

        sam3_mps.install()
    else:
        from web.field import sam3_rocm

        sam3_rocm.install()


class MaskModel:
    def __init__(self, path, options):
        self.device = best_device()
        if torch.version.hip:
            from web.rocm_attention import install

            install()
        self.cuda_stream = None
        self.session = None
        self.iterator = None
        self.sam2 = options["backend"] == "sam2"
        if self.sam2:
            from sam2.build_sam import build_sam2_video_predictor

            self.model = build_sam2_video_predictor(
                options["config"],
                path,
                device=self.device,
                vos_optimized=bool(options.get("vos_optimized")) and self.device == "cuda",
            )
            return
        if self.device not in ("cuda", "mps"):
            raise RuntimeError("SAM 3 requires a CUDA or Apple GPU")
        _prepare_sam3()

        from web.field import sam3_bindings as sam
        from web.field.sam3_checkpoint import resolve_sam3_checkpoint

        multiplex = options["multiplex"]
        path = path or resolve_sam3_checkpoint(multiplex=multiplex)
        if multiplex:
            from sam3.model_builder import build_sam3_predictor

            self.model = sam.build_on_fresh_thread(
                build_sam3_predictor,
                version="sam3.1",
                checkpoint_path=path,
                compile=options["compile"],
                use_fa3=False,
                max_num_objects=options["capacity"],
            )
            sam._install_multiplex_shims(self.model.model)
        else:
            from sam3.model_builder import build_sam3_video_predictor

            self.model = sam.build_on_fresh_thread(
                build_sam3_video_predictor,
                checkpoint_path=path,
                compile=options["compile"],
            )
            model = self.model.model
            if hasattr(model, "max_num_objects"):
                model.max_num_objects = max(
                    int(model.max_num_objects or 0), options["capacity"]
                )
            sam._shim_postprocess_tracker_probs(model)
            if options["skip_heads"]:
                sam.install_skip_detector_heads(model)
        if options["workers"] > 1:
            sam.install_threaded_frame_loader(options["workers"])
        if self.device == "cuda" and options.get("parallel_stream"):
            self.cuda_stream = torch.cuda.Stream()
            self.cuda_stream.wait_stream(torch.cuda.current_stream())

    def _end_iterator(self):
        if self.iterator is not None:
            self.iterator.close()
            self.iterator = None

    def _stream(self, opts):
        with (
            torch.inference_mode(),
            torch.autocast(autocast_device_type(self.device), dtype=torch.bfloat16),
        ):
            if self.sam2:
                yield from self.model.propagate_in_video(
                    self.session,
                    start_frame_idx=opts["start"],
                    max_frame_num_to_track=opts["span"],
                    reverse=opts["reverse"],
                )
            else:
                yield from self.model.handle_stream_request(
                    {
                        "type": "propagate_in_video",
                        "session_id": self.session,
                        "start_frame_index": opts["start"],
                        "max_frame_num_to_track": opts["span"],
                        "propagation_direction": "backward"
                        if opts["reverse"]
                        else "forward",
                    }
                )

    def _active_ids(self):
        """Actual SAM 3 membership can change during propagation."""
        lookup = getattr(self.model, "_get_session", None)
        if lookup is None or self.session is None:
            return None
        state = lookup(self.session)["state"]
        ids = (state.get("tracker_metadata") or {}).get("obj_ids_per_gpu")
        return (
            set()
            if ids is None
            else {int(i) for gpu in ids for i in _numpy(gpu).reshape(-1)}
        )

    def dispatch(self, op, opts):
        if self.cuda_stream is None:
            return self._request(op, opts)
        with torch.cuda.stream(self.cuda_stream):
            return self._request(op, opts)

    def _request(self, op, opts):
        if op == "sam_next":
            item = next(self.iterator, None)
            if item is None:
                self._end_iterator()
                return {"eof": True}
            if self.sam2:
                index, ids, logits = item[:3]
                return _packed(ids, logits > 0, None, int(index))
            out = item.get("outputs") or {}
            return _packed(
                out.get("out_obj_ids", []),
                out.get("out_binary_masks", []),
                out.get("out_tracker_probs"),
                int(item["frame_index"]),
            )

        self._end_iterator()
        if op == "sam_stream":
            self.iterator = self._stream(opts)
            return {}
        with (
            torch.inference_mode(),
            torch.autocast(autocast_device_type(self.device), dtype=torch.bfloat16),
        ):
            if op == "sam_open":
                if self.session is not None:
                    raise RuntimeError("session already active")
                if self.sam2:
                    self.session = self.model.init_state(
                        video_path=opts["path"],
                        offload_video_to_cpu=opts["offload_video"],
                        offload_state_to_cpu=opts["offload_state"],
                    )
                else:
                    self.session = self.model.handle_request(
                        {
                            "type": "start_session",
                            "resource_path": opts["path"],
                            "offload_video_to_cpu": opts["offload_video"],
                            "offload_state_to_cpu": opts["offload_state"],
                        }
                    )["session_id"]
            elif op == "sam_prompt":
                if self.sam2:
                    self.model.add_new_points_or_box(
                        self.session,
                        frame_idx=opts["index"],
                        obj_id=opts["id"],
                        points=np.asarray(opts["points"], dtype=np.float32),
                        labels=np.asarray(opts["labels"], dtype=np.int32),
                    )
                else:
                    result = self.model.handle_request(
                        {
                            "type": "add_prompt",
                            "session_id": self.session,
                            "frame_index": opts["index"],
                            "obj_id": opts["id"],
                            "points": opts["points"],
                            "point_labels": opts["labels"],
                            "rel_coordinates": True,
                        }
                    )
                    return {"refused": result.get("outputs", {}) is None}
            elif op == "sam_state":
                current = self._active_ids()
                model = getattr(self.model, "model", None)
                if current is None or not hasattr(model, "add_action_history"):
                    return {}
                state = self.model._get_session(self.session)["state"]
                actions = reversed(state.get("action_history") or [])
                last = next(
                    (a for a in actions if "propagation" in a.get("type", "")), {}
                )
                return {
                    "active_ids": sorted(current),
                    "propagated": [int(i) for i in (last.get("obj_ids") or [])],
                }
            elif op == "sam_refine":
                state = self.model._get_session(self.session)["state"]
                self.model.model.add_action_history(
                    state,
                    action_type="refine",
                    frame_idx=opts["index"],
                    obj_ids=[opts["id"]],
                )
            elif op == "sam_retire":
                if self.sam2:
                    self.model.remove_object(self.session, opts["id"])
                else:
                    active = self._active_ids()
                    if active is not None and opts["id"] not in active:
                        return {"refused": True}
                    self.model.handle_request(
                        {
                            "type": "remove_object",
                            "session_id": self.session,
                            "obj_id": opts["id"],
                        }
                    )
            elif op == "sam_close":
                if self.session is not None:
                    if self.sam2:
                        self.model.reset_state(self.session)
                    else:
                        self.model.handle_request(
                            {"type": "close_session", "session_id": self.session}
                        )
                    self.session = None
            else:
                raise ValueError("invalid SAM operation")
        return {}


class ImageMasks:
    """Batched SAM 3 image prompts. Callers own box selection and contours."""

    def __init__(self, checkpoint):
        self.device = best_device()
        if self.device not in ("cuda", "mps"):
            raise RuntimeError("SAM 3 overlays require a supported GPU")
        if torch.version.hip:
            from web.rocm_attention import install

            install()
        _prepare_sam3()
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        from web.field.sam3_bindings import build_on_fresh_thread
        from web.field.sam3_checkpoint import resolve_sam3_checkpoint

        self.model = build_on_fresh_thread(
            build_sam3_image_model,
            device=self.device,
            enable_inst_interactivity=True,
            checkpoint_path=checkpoint or resolve_sam3_checkpoint(multiplex=False),
        )
        self.processor = Sam3Processor(self.model, device=self.device)

    def predict(self, frame, boxes):
        from contextlib import nullcontext

        from PIL import Image

        precision = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.device == "cuda" else nullcontext()
        )
        with torch.inference_mode(), precision:
            state = self.processor.set_image(Image.fromarray(frame[:, :, ::-1].copy()))
            masks, _, _ = self.model.predict_inst(
                state, box=np.asarray(boxes, np.float32), multimask_output=False,
            )
            if torch.is_tensor(masks):
                masks = masks.float()
            planes = _numpy(masks).reshape(len(boxes), *frame.shape[:2]) > 0.5
            return _packed(range(len(boxes)), planes, None, 0)
