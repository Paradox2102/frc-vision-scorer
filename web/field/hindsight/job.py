"""Collect evidence and save the whole-match solution before replay finalization."""

import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from web.field import camera_orientation
from web.field.view_names import camera_of

from . import FILENAME
from .panel_reader import scan
from .panels import project_read, same_fps
from .whole_match import solve


PANEL_BATCH = 8


def snapshot(frame, fused, assigned):
    """Keep only the input needed by the solver, independent of debug tracing."""
    return {
        "frame": int(frame),
        "det_to_slot": {str(i): int(slot) for i, slot in assigned.items()},
        "fused": [
            {
                "pos": tuple(map(float, d.pos)),
                "color": d.color,
                "main_box": tuple(d.box) if d.box is not None else None,
                "has_main_box": d.box is not None,
            }
            for d in (o.detection for o in fused)
        ],
    }


def samples(cap, trace, views_at):
    """Decode exactly the analysis frames, including periods with an offset stride."""
    last = -1
    for update in trace:
        fn = update["frame"]
        if fn <= last:
            raise ValueError("Unordered detector snapshots")
        while last < fn:
            if not cap.grab():
                raise ValueError(f"Video ends before frame {fn}")
            last += 1
        ok, image = cap.retrieve()
        if not ok:
            raise ValueError(f"Cannot decode frame {fn}")
        yield update, image, active_views(views_at, fn)


def active_views(views_at, fn):
    active = {}
    for view in views_at(fn):
        name = camera_of(view)
        if view.calibration is None:
            continue
        if name in active:
            raise ValueError(f"Overlapping camera slices for {name}")
        active[name] = view
    return active


class Evidence:
    """Drain synchronously at eight native frames or 128 detached robot crops."""

    def __init__(self, roster, models="standard"):
        from web.field.window_student import StudentReader
        from web.students.s4_embedder import S4Embedder

        self.roster = roster
        self.teams = {
            side: sorted(t for t, v in roster.items() if v == side)
            for side in ("blue", "red")
        }
        self.projected = defaultdict(list)
        self.crops, self.vectors, self.keys = [], [], []
        self.batches = defaultdict(list)
        self.ref = self.count = 0
        if models in ("standard", "refine"):
            self.net = S4Embedder()
        else:
            from .learned import Appearance
            self.net = Appearance()
        self.reader = StudentReader(require_gpu=False)

    def flush_reads(self):
        for (name, crop), group in self.batches.items():
            frames = [(n, img) for n, img, _ in group]
            cameras = {n: cam for n, _, cam in group}
            for read in scan(self.reader, frames, self.teams, {name: crop}):
                n = read["frame"]
                obs = project_read(read, self.ref, cameras[n], crop[2:], self.roster)
                if obs is not None:
                    self.projected[n].append(obs)
                self.ref += 1
        self.batches.clear()

    def add(self, update, image, active):
        from web.students.s4_embedder import field_deinterlace, robot_crop

        fn = update["frame"]
        for name, view in active.items():
            self.batches[name, tuple(view.crop)].append((fn, image, view.calibration))
        self.count += 1
        if self.count % PANEL_BATCH == 0:
            self.flush_reads()
        if "main" not in active:
            return
        x, y, w, h = active["main"].crop
        main = image[y : y + h, x : x + w]
        for j, d in enumerate(update["fused"]):
            if not d["has_main_box"]:
                continue
            crop = robot_crop(main, d["main_box"])
            if crop is not None:
                self.keys.append((fn, j))
                self.crops.append(field_deinterlace(crop).copy())
                if len(self.crops) >= 128:
                    self.vectors.extend(self.net.embed_crops(self.crops))
                    self.crops.clear()

    def finish(self):
        self.flush_reads()
        if self.crops:
            self.vectors.extend(self.net.embed_crops(self.crops))
        if not self.keys or not self.projected:
            raise ValueError("Missing main-camera embeddings or projected bumper detections")
        return {"keys": np.asarray(self.keys), "vectors": np.asarray(self.vectors)}, self.projected

    def close(self):
        self.batches.clear()
        self.crops.clear()
        self.net = None
        self.reader.close()


def evidence(video, trace, roster, fps, views_at, models="standard"):
    import cv2

    cap = camera_orientation.open_capture(video)
    try:
        if not same_fps(cap.get(cv2.CAP_PROP_FPS), fps):
            raise ValueError("Source video clock changed")
        collector = Evidence(roster, models)
        try:
            for sample in samples(cap, trace, views_at):
                collector.add(*sample)
            return collector.finish()
        finally:
            collector.close()
    finally:
        cap.release()


class AnalysisEvidence:
    """One batch in flight, one filling. Only the worker runs the models."""

    def __init__(self, roster, shape, models="standard"):
        self.models = models
        self.roster, self.shape = dict(roster), shape
        self.collector = self.result = None
        self.frames = []
        self.batch = []
        self.pool = self.pending = None
        self.error = None
        self.seconds = self.worker_seconds = self.copy_seconds = 0.0

    def _collect(self, batch, final):
        start = time.monotonic()
        try:
            if self.collector is None:
                self.collector = Evidence(self.roster, self.models)
            for sample in batch:
                self.collector.add(*sample)
            if final:
                return self.collector.finish()
        finally:
            self.worker_seconds += time.monotonic() - start

    def _submit(self, final=False):
        if self.pending is not None:
            # Propagate the last batch's error before scheduling more work.
            self.pending.result()
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whole-match")
        self.pending = self.pool.submit(self._collect, self.batch, final)
        self.batch = []

    def add(self, update, image, position, views_at):
        if self.error:
            return
        start = time.monotonic()
        try:
            fn = update["frame"]
            if position != fn + 1 or (self.frames and fn <= self.frames[-1]):
                raise ValueError("Unexpected analysis frame")
            if image.shape != self.shape:
                raise ValueError("Expected native analysis pixels")
            active = active_views(views_at, fn)
            before = time.monotonic()
            self.batch.append((update, image.copy(), active))
            self.copy_seconds += time.monotonic() - before
            self.frames.append(fn)
            if len(self.batch) == PANEL_BATCH:
                self._submit()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            self.close()
        finally:
            self.seconds += time.monotonic() - start

    def finish(self):
        if self.error or not (self.batch or self.pending):
            return
        start = time.monotonic()
        try:
            self._submit(final=True)
            self.result = self.pending.result()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
        finally:
            self.close()
            self.seconds += time.monotonic() - start

    def close(self):
        self.batch.clear()
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = self.pending = None
        collector, self.collector = self.collector, None
        if collector is not None:
            try:
                collector.close()
            except Exception as exc:
                self.result = None
                self.error = self.error or str(exc) or type(exc).__name__

    def matches(self, trace, roster):
        return (self.result is not None and self.roster == roster
                and self.frames == [u["frame"] for u in trace])


def write(
    directory, *, job_id, match, frames, summary, trace, roster, video, fps, views_at,
    events=None, analysis=None, motion_fill=True, models="standard",
):
    """Write the independent evidence file. With events, prepare the final replay too."""
    start = time.monotonic()
    if (
        not match
        or Counter(roster.values()) != {"red": 3, "blue": 3}
        or any(not team.isdigit() for team in roster)
    ):
        raise ValueError("Whole-match tracking requires six roster teams")
    if not frames or [f["frame_num"] for f in frames] != [u["frame"] for u in trace]:
        raise ValueError("Detector snapshots do not match the replay")
    if summary.get("tracking_backend_used") not in ("sam3", "sam2", "detector"):
        raise ValueError("No usable view tracker")
    # An omitted push means the replay is already in the tracker's coordinates.
    meta = {"frames": frames, "summary": {"output_center_push": {}, **summary}}
    if models not in ("standard", "appearance", "learned", "refine"):
        raise ValueError("Unknown whole-match model selection")
    requested = models
    model_error = None
    # A missing experimental checkpoint must not discard the whole-match
    # solver or reuse evidence from an incompatible appearance encoder.
    while True:
        reuse = (analysis is not None and getattr(analysis, "models", "standard") == models
                 and analysis.matches(trace, roster))
        try:
            packed, projected = (analysis.result if reuse else
                                 evidence(video, trace, roster, fps, views_at, models))
            ready = time.monotonic()
            result = solve(meta, trace, roster, fps, packed, projected, smooth=models != "learned")
            solved = time.monotonic()
            result["summary"]["source_fps"] = fps
            if models == "learned":
                from .learned import replace_positions
                result, motion_info = replace_positions(result, packed, motion_fill)
            else:
                from .motion_fill import fill_missing
                result, motion_info = fill_missing(result, motion_fill)
            counts = Counter(r["state"] for f in result["frames"] for r in f["robots"])
            if not counts["visible"]:
                raise ValueError("Whole-match solver found no paths")
            break
        except Exception as exc:
            if models in ("standard", "refine"):
                raise
            model_error = str(exc) or type(exc).__name__
            models = "standard"
    if models == "refine":
        # The standard solution is already complete. Keep it on failure
        # without decoding the video or running the solver a second time.
        try:
            from .learned import refine_paths
            result, motion_info = refine_paths(result, motion_info)
        except Exception as exc:
            model_error = str(exc) or type(exc).__name__
            models = "standard"
    info = {
        "status": "complete",
        "file": FILENAME,
        "frames": len(frames),
        "roster": roster,
        "visible": counts["visible"],
        "estimated": counts["estimated"],
        "embeddings": len(packed["keys"]),
        "panels": sum(map(len, projected.values())),
        "prepare_s": round(ready - start, 3),
        "solve_s": round(solved - ready, 3),
        "motion_fill": motion_info,
        "models": models,
        "embedding_dim": int(packed["vectors"].shape[1]) if len(packed["keys"]) else 0,
    }
    if model_error:
        info.update(requested_models=requested, model_error=model_error)
    if analysis is not None:
        info.update(reused=reuse, analysis_evidence_s=round(analysis.seconds, 3),
                    evidence_worker_s=round(analysis.worker_seconds, 3),
                    evidence_copy_s=round(analysis.copy_seconds, 3),
                    reuse_error=analysis.error)
    result["summary"].update(
        replay_id=job_id,
        match_key=match,
        source_fps=fps,
        tracking_backend_used=summary["tracking_backend_used"],
        whole_match=info,
    )
    path = Path(directory) / FILENAME
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    if events is None:
        return info
    from .delivery import build, remap_draw

    delivery = build(frames, events, result["frames"], trace, roster, summary["periods"], fps)
    remap_draw(directory, delivery.frames)
    return info, delivery
