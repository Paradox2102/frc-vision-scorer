"""Read all bumper panels on a fixed source grid without tracking or evaluation data."""

import argparse
import json
import os
from pathlib import Path

from scripts import hindsight as h
from web.field import window_student as ws
from web.field.hindsight import capture

VIEWS = ("main", "corner_left", "corner_right")


def layout(folder, match):
    event = match.split("_")[0]
    panels = json.loads((folder / f"composite_layout_{event}.json").read_bytes())
    if panels["event_key"] != event:
        raise ValueError("wrong layout")
    return {k: panels["cameras"][k]["crop"] for k in VIEWS}


def scan(reader, frames, roster, views):
    """Detect each panel at native aspect ratio. Read a crop once, keeping abstentions."""
    from web.bumper_register import deinterlace_crop

    batches = []
    for view, (x, y, w, height) in views.items():
        panels = [f[y : y + height, x : x + w] for _, f in frames]
        if any(p.shape[:2] != (height, w) for p in panels):
            raise ValueError("invalid panel")
        detected = reader.detect([ws.field_frame(p) for p in panels])
        for (fn, _), image, detections in zip(frames, panels, detected, strict=True):
            for box, conf, color in detections:
                a, b, c, d = box
                if conf < ws.BUMPER_CONF or min(c - a, d - b) < ws.MIN_SIDE_PX:
                    continue
                l, t, r, bottom = ws.pad_box(box, ws.PAD_BUMPER, w, height)
                if l >= r or t >= bottom:
                    continue
                crop = deinterlace_crop(image[t:bottom, l:r].copy())
                batches.append((fn, view, box, conf, color, crop))
    if not batches:
        return
    reads = reader.read(
        [x[-1] for x in batches], [roster] * len(batches), [x[-2] for x in batches]
    )
    for (fn, view, box, conf, color, _), read in zip(batches, reads, strict=True):
        yield {
            "frame": fn,
            "view": view,
            "box": box,
            "confidence": conf,
            "color": color,
            "text": read["read"],
            "team": read["team"],
            "p": read["p"],
        }


def extract(video, roster, views, out, *, step=6, device="cuda"):
    import cv2

    from web.students.paths import BUMPER_WEIGHTS, MODELS

    if step < 1 or out.exists():
        raise ValueError("use a new output path and a positive step")
    info = {
        "version": 1,
        "video": h.file_hash(video),
        "roster": roster,
        "views": views,
        "weights": [h.file_hash(p) for p in (BUMPER_WEIGHTS, MODELS / "s1_digits.pt")],
        "source": h.file_hash(Path(__file__)),
        "device": device,
        "step": step,
    }
    cv2.setNumThreads(1)
    reader = ws.StudentReader(device=device, require_gpu=device != "cpu")
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    info["fps"] = cap.get(cv2.CAP_PROP_FPS)
    rows, frames = [], []
    n = 0
    try:
        while cap.grab():
            if n % step == 0:
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError("decode failure")
                frames.append((n, image))
                if len(frames) == 8:
                    rows.extend(scan(reader, frames, roster, views))
                    frames.clear()
            n += 1
        if not n or n != int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError("short recording")
        if frames:
            rows.extend(scan(reader, frames, roster, views))
    finally:
        cap.release()
        reader.close()
    if info["video"] != h.file_hash(video):
        raise ValueError("source changed")
    h.save(out, {**info, "frames": n, "reads": rows})
    print(out.name, n, len(rows), sum(bool(r["team"]) for r in rows), flush=True)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--bundle", type=h.private, required=True)
    p.add_argument("--layout-dir", type=Path, required=True)
    p.add_argument("--out", type=h.private, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    a = p.parse_args()
    m, _ = capture.load_bundle(a.bundle)
    if h.file_hash(a.video) != m["video_sha256"]:
        raise ValueError("wrong video")
    roster = {
        c: sorted(t for t, v in m["roster"].items() if v == c) for c in ("red", "blue")
    }
    extract(
        a.video,
        roster,
        layout(a.layout_dir, m["match"]),
        a.out,
        step=m["skip"],
        device=a.device,
    )


if __name__ == "__main__":
    main()
