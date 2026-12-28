"""Collect evidence and save the whole-match solution before replay finalization."""

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from web.field import camera_orientation
from web.field.view_names import camera_of

from . import FILENAME
from .panel_reader import scan
from .panels import project_read, same_fps
from .whole_match import solve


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
        active = {}
        for view in views_at(fn):
            name = camera_of(view)
            if view.calibration is None:
                continue
            if name in active:
                raise ValueError(f"Overlapping camera slices for {name}")
            active[name] = view
        yield update, image, active


def evidence(video, trace, roster, fps, views_at):
    """Share a single decode between S1 bumper reads and S4 appearance features."""
    import cv2

    from web.field.window_student import StudentReader
    from web.students.s4_embedder import S4Embedder, field_deinterlace, robot_crop

    teams = {
        side: sorted(t for t, v in roster.items() if v == side)
        for side in ("blue", "red")
    }
    projected = defaultdict(list)
    crops, vectors, keys = [], [], []
    batches = defaultdict(list)
    ref = 0

    def flush_reads():
        nonlocal ref
        for (name, crop), group in batches.items():
            frames = [(n, img) for n, img, _ in group]
            cameras = {n: cam for n, _, cam in group}
            for read in scan(reader, frames, teams, {name: crop}):
                n = read["frame"]
                obs = project_read(read, ref, cameras[n], crop[2:], roster)
                if obs is not None:
                    projected[n].append(obs)
                ref += 1
        batches.clear()

    cap = camera_orientation.open_capture(video)
    reader = None
    try:
        if not same_fps(cap.get(cv2.CAP_PROP_FPS), fps):
            raise ValueError("Source video clock changed")
        reader = StudentReader(require_gpu=False)
        net = S4Embedder()
        for i, (update, image, active) in enumerate(samples(cap, trace, views_at)):
            fn = update["frame"]
            for name, view in active.items():
                batches[name, tuple(view.crop)].append((fn, image, view.calibration))
            if i % 8 == 7:
                flush_reads()
            if "main" not in active:
                continue
            x, y, w, h = active["main"].crop
            main = image[y : y + h, x : x + w]
            for j, d in enumerate(update["fused"]):
                if not d["has_main_box"]:
                    continue
                crop = robot_crop(main, d["main_box"])
                if crop is not None:
                    keys.append((fn, j))
                    crops.append(field_deinterlace(crop).copy())
                    if len(crops) >= 128:
                        vectors.extend(net.embed_crops(crops))
                        crops.clear()
        flush_reads()
        if crops:
            vectors.extend(net.embed_crops(crops))
    finally:
        cap.release()
        if reader is not None:
            reader.close()
    if not keys or not projected:
        raise ValueError(
            "Missing main-camera embeddings or projected bumper detections"
        )
    return {"keys": np.asarray(keys), "vectors": np.asarray(vectors)}, projected


def write(
    directory, *, job_id, match, frames, summary, trace, roster, video, fps, views_at, events=None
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
    packed, projected = evidence(video, trace, roster, fps, views_at)
    ready = time.monotonic()
    result = solve(meta, trace, roster, fps, packed, projected)
    solved = time.monotonic()
    counts = Counter(r["state"] for f in result["frames"] for r in f["robots"])
    if not counts["visible"]:
        raise ValueError("Whole-match solver found no paths")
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
    }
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
