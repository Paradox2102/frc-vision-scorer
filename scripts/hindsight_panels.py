"""Read all bumper panels on a fixed source grid without tracking or evaluation data."""

import argparse
import json
import os
from pathlib import Path

from scripts import hindsight as h
from web.field import window_student as ws
from web.field.hindsight import capture
from web.field.hindsight.panels import same_fps

VIEWS = ("main", "corner_left", "corner_right")
CORNER_SEARCH = {"conf_floor": 0.01, "min_side": 9}
COVERAGE_SEARCH = {**CORNER_SEARCH, "imgsz": 960}
BODY_CONF = 0.08


def layout(folder, match):
    event = match.split("_")[0]
    panels = json.loads((folder / f"composite_layout_{event}.json").read_bytes())
    if panels["event_key"] != event:
        raise ValueError("wrong layout")
    return {k: panels["cameras"][k]["crop"] for k in VIEWS}


def scan(
    reader,
    frames,
    roster,
    views,
    *,
    conf_floor=ws.BUMPER_CONF,
    min_side=ws.MIN_SIDE_PX,
    imgsz=ws.DET_IMGSZ,
):
    """Detect each panel at native aspect ratio. Read a crop once, keeping abstentions."""
    from web.bumper_register import deinterlace_crop

    batches = []
    for view, (x, y, w, height) in views.items():
        panels = [f[y : y + height, x : x + w] for _, f in frames]
        if any(p.shape[:2] != (height, w) for p in panels):
            raise ValueError("invalid panel")
        detected = reader.detect(
            [ws.field_frame(p) for p in panels], conf=conf_floor, imgsz=imgsz
        )
        for (fn, _), image, detections in zip(frames, panels, detected, strict=True):
            for box, conf, color in detections:
                a, b, c, d = box
                if conf < conf_floor or min(c - a, d - b) < min_side:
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


def add_corner_reads(packet, extra):
    """Append only candidates that fell outside the standard detector gates."""
    if (
        packet["version"] != 1
        or extra["version"] != 2
        or packet.get("sampled_frames") != extra.get("sampled_frames")
        or extra.get("corner_search") != CORNER_SEARCH
        or extra["views"] != {k: packet["views"][k] for k in VIEWS if k != "main"}
        or not same_fps(extra["fps"], packet["fps"])
        or any(
            extra[k] != packet[k]
            for k in ("video", "weights", "step", "frames", "roster")
        )
    ):
        raise ValueError("Different corner inputs")
    reads = packet["reads"].copy()
    for r in extra["reads"]:
        x, y, right, bottom = r["box"]
        if r["view"] not in extra["views"]:
            raise ValueError("Expected a corner panel")
        size = min(right - x, bottom - y)
        if (
            size < CORNER_SEARCH["min_side"]
            or not CORNER_SEARCH["conf_floor"] <= r["confidence"] <= 1
        ):
            raise ValueError("Outside corner search limits")
        if r["confidence"] < ws.BUMPER_CONF or size < ws.MIN_SIDE_PX:
            reads.append(r)
    return dict(packet, reads=reads)


def coverage_packet(packet, extra, frames):
    """Validate supplemental evidence before projecting it separately from native reads."""
    if (
        packet["version"] != 1
        or extra["version"] != 3
        or extra.get("coverage_search") != COVERAGE_SEARCH
        or extra.get("sampled_frames") != frames
        or not same_fps(extra["fps"], packet["fps"])
        or any(
            extra[k] != packet[k]
            for k in ("video", "weights", "views", "step", "frames", "roster")
        )
    ):
        raise ValueError("Different coverage inputs")
    target = set(frames)
    for row in extra["reads"]:
        if row["view"] not in packet["views"] or row["frame"] not in target:
            raise ValueError("Invalid coverage view or source frame")
        if row.get("body"):
            if (
                not extra.get("robot_weights")
                or row["team"]
                or row["color"] != "unknown"
                or not BODY_CONF <= row["confidence"] <= 1
            ):
                raise ValueError("Expected anonymous robot boxes")
        else:
            x, y, right, bottom = row["box"]
            if (
                min(right - x, bottom - y) < COVERAGE_SEARCH["min_side"]
                or not COVERAGE_SEARCH["conf_floor"] <= row["confidence"] <= 1
            ):
                raise ValueError("Outside coverage search limits")
    return dict(extra, version=1)


def scan_bodies(detector, frames, views, device):
    """Keep body boxes anonymous. A bumper may be hidden or clipped by a rail."""
    for view, (x, y, w, hgt) in views.items():
        panels = [ws.field_frame(im[y : y + hgt, x : x + w]) for _, im in frames]
        results = detector(
            panels,
            device=device,
            imgsz=min((w + 31) // 32 * 32, 1280),
            classes=[1],
            conf=BODY_CONF,
            verbose=False,
            **({"quantize": 16} if device == "cuda" else {}),
        )
        for (t, _), result in zip(frames, results, strict=True):
            for box in result.boxes.data.cpu().tolist():
                l, top, right, bottom, confidence, cls = box
                if cls != 1 or not (l < right and top < bottom):
                    continue
                yield {
                    "frame": t,
                    "view": view,
                    "body": True,
                    "box": [l, top, right, bottom],
                    "confidence": confidence,
                    "color": "unknown",
                    "text": None,
                    "team": None,
                    "p": 0,
                }


def extract(
    video,
    roster,
    views,
    out,
    *,
    step=6,
    device="cuda",
    corner_search=False,
    source_frames=None,
    coverage_frames=None,
    robot_weights=None,
):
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
    options = {}
    target = None
    if source_frames is not None:
        target = set(source_frames)
        if (
            coverage_frames is not None
            or not target
            or any(type(t) is not int or t < 0 for t in target)
            or sorted(target) != source_frames
        ):
            raise ValueError("Expected ordered tracker frames for native panel reads")
        info.update(sampled_frames=source_frames)
    if coverage_frames is not None:
        # The tracker may restart its stride at a nonzero offset in each period.
        target = set(coverage_frames)
        if (
            corner_search
            or not target
            or any(type(t) is not int or t < 0 for t in target)
            or sorted(target) != coverage_frames
        ):
            raise ValueError("Expected the ordered source frames for the coverage pass")
        options = COVERAGE_SEARCH
        info.update(version=3, sampled_frames=coverage_frames, coverage_search=options)
    if corner_search:
        # A supplemental packet must never be consumed as ordinary panel reads.
        options = CORNER_SEARCH
        views = {k: views[k] for k in VIEWS if k != "main"}
        info.update(version=2, views=views, corner_search=options)
    detector = None
    if robot_weights is not None:
        from ultralytics import YOLO

        if coverage_frames is None or not robot_weights.is_file():
            raise ValueError("Use a local robot checkpoint with a coverage scan")
        info["robot_weights"] = h.file_hash(robot_weights)
        detector = YOLO(str(robot_weights))
        if detector.names.get(1) != "robot":
            raise ValueError("Expected det_v5 with robot at class 1")
    cv2.setNumThreads(1)
    reader = ws.StudentReader(device=device, require_gpu=device != "cpu")
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    info["fps"] = cap.get(cv2.CAP_PROP_FPS)
    rows, frames = [], []
    bodies = []

    def flush():
        for i in range(0, len(frames), 8):
            rows.extend(scan(reader, frames[i : i + 8], roster, views, **options))
        if detector is not None:
            for i in range(0, len(frames), 12):
                bodies.extend(scan_bodies(detector, frames[i : i + 12], views, device))
        frames.clear()

    n = 0
    try:
        while cap.grab():
            selected = n in target if target is not None else n % step == 0
            if selected:
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError("decode failure")
                frames.append((n, image))
                if len(frames) == (24 if detector is not None else 8):
                    flush()
            n += 1
        if target and max(target) >= n:
            raise ValueError("Tracker frames extend beyond the recording")
        if not n or n != int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError("short recording")
        if frames:
            flush()
        rows.extend(bodies)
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
    m, bundle = capture.load_bundle(a.bundle)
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
        source_frames=[row["frame_num"] for row in bundle["delivered"][0]],
    )


if __name__ == "__main__":
    main()
