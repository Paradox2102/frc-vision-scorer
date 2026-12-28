"""Batched robot and bumper detections for the L1 stress test."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "runs/train/det_v5_yolo26l_1280/weights/best.pt"
STEP = 5


def detect(model, video, crop, frames):
    """Return frame, class, confidence, x0,y0,x1,y1 (main camera coordinates)."""
    x, y, w, h = crop
    cap = cv2.VideoCapture(str(video))
    batch, rows = [], []

    def flush():
        images = [im for _, im in batch]
        results = model.predict(images, imgsz=1280, classes=[1, 3, 4], conf=0.16,
                                quantize="fp16", verbose=False, rect=True)
        for (frame, _), result in zip(batch, results):
            for x0, y0, x1, y1, conf, cls in result.boxes.data.cpu().tolist():
                rows.append((frame, cls, conf, x0, y0, x1, y1))
        batch.clear()

    try:
        for i in range(frames):
            if not cap.grab():
                raise ValueError(f"{video} ended at {i} before frame {frames}")
            if i % STEP:
                continue
            ok, im = cap.retrieve()
            if not ok:
                raise ValueError(f"Failed to decode frame {i} in {video}")
            batch.append((i, im[y:y+h, x:x+w].copy()))
            if len(batch) == 16:
                flush()
        if batch:
            flush()
    finally:
        cap.release()
    if not rows:
        raise ValueError(f"No robot detections in {video}")
    return np.asarray(rows, dtype=np.float32)


def prepare(matches, assets, folder, output, reread=False):
    index = json.loads((assets / "index.json").read_text())
    layout = json.loads((assets / f"web/uploads/composite_layout_{folder.name}.json").read_text())
    crop = layout["cameras"]["main"]["crop"]
    model = None
    for m in matches:
        path = output / f"{m}_detections.npy"
        if path.exists() and not reread:
            continue
        if model is None:
            from ultralytics import YOLO
            model = YOLO(str(WEIGHTS))
            if model.names[3] != "blue_bumper" or model.names[4] != "red_bumper":
                raise ValueError("Expected det_v5 robot and bumper classes")
        last = next(p["end_frame"] for p in index[m]["periods"] if p["label"] == "teleop")
        rows = detect(model, folder / f"{m}.mp4", crop, last + 1)
        np.save(path, rows)
        print(f"{m}  {len(rows)} detections", flush=True)


def bumper_tracks(detections, calibration, fps):
    """Link same-colour bumper centres into short tracks, without team labels."""
    from web.field.calibration import push_from_camera
    from web.field.reef_timeline import RobotTracks

    rows = []
    for cls, al in ((3, "blue"), (4, "red")):
        active = {}
        boxes = detections[(detections[:, 1] == cls) & (detections[:, 2] >= 0.28)]
        frames, starts = np.unique(boxes[:, 0], return_index=True)
        for frame, group in zip(frames, np.split(boxes, starts[1:])):
            t = frame / fps
            active = {k: v for k, v in active.items() if t - v[0] < 0.6}
            seen = []
            for _, _, _, x0, _, x1, y1 in sorted(group, key=lambda b: -b[2]):
                xy = calibration.image_to_field(((x0 + x1) / 2, y1), z=0.04)
                if xy is None:
                    continue
                pos = np.array(push_from_camera(calibration, xy, 0.47))
                if any(np.linalg.norm(pos - p) < 0.70 for p in seen):
                    continue
                seen.append(pos)
                choices = [(np.linalg.norm(pos - p), k) for k, (last, p) in active.items()
                           if last < t and np.linalg.norm(pos - p) <= min(1.6, 0.3 + 5 * (t - last))]
                key = min(choices)[1] if choices else len(rows)
                active[key] = (t, pos)
                rows.append((frame, key, al, None, *pos))
    return RobotTracks(rows, fps)


SCORE_STEP = 6


def prepare_scores(matches, folder, output, fps, reread=False):
    """Read Galileo's 1080p blue/red totals at ~5 Hz. -1 means unreadable."""
    import torch
    from scripts.training.parseq import greedy
    from web.students.digit_reader import DigitReader, preprocess

    def read_batch(crops):
        images = torch.from_numpy(np.stack([preprocess(c) for c in crops]))
        with torch.no_grad():
            tokens = reader.model.encode(images.to(next(reader.model.parameters())))
            digits, _ = greedy(reader.model, tokens)
        return [int(value) if value.isdigit() else None for value in digits]

    reader = None
    for match in matches:
        path = output / f"{match}_scores.npy"
        if path.exists() and not reread:
            continue
        if reader is None:
            reader = DigitReader()
        cap = cv2.VideoCapture(str(folder / f"{match}.mp4"))
        crops, scores = [], []
        try:
            # Include delayed updates after the buzzer.
            for i in range(round(fps) * 166):
                if not cap.grab():
                    break
                if i % SCORE_STEP:
                    continue
                ok, im = cap.retrieve()
                if not ok or im.shape[:2] != (1080, 1920):
                    raise ValueError(f"Expected a 1080p broadcast at {match} frame {i}")
                crops.extend(im[62:125, x:x+116].copy() for x in (782, 1022))
                if len(crops) == 128:
                    scores.extend(read_batch(crops))
                    crops.clear()
            if crops:
                scores.extend(read_batch(crops))
        finally:
            cap.release()
        if not scores:
            raise ValueError(f"No scoreboard frames for {match}")
        np.save(path, np.array([v if v is not None else -1 for v in scores]).reshape(-1, 2))
