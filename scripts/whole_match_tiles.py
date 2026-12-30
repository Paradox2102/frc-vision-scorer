"""Native image tiles centered on anonymous, unassigned main detections."""

import argparse
import os
import time
from pathlib import Path

import cv2

from scripts import hindsight as h
from scripts import whole_match as wm
from scripts import whole_match_batch as batch
from web.field import window_student as ws
from web.field.hindsight import capture


def tile(box, width, height, size=384):
    x, _y, r, b = box
    if min(width, height) < size:
        raise ValueError("Panel smaller than tile")
    return min(width - size, max(0, round((x + r) / 2 - size / 2))), min(
        height - size, max(0, round(b - size / 2))
    )


def scan(reader, video, packet, trace, base, grid):
    targets = set(grid)
    tasks = {}
    u, v, w, ht = packet["views"]["main"]
    for update, frame in zip(trace, base["frames"], strict=True):
        f = update["frame"]
        if f != frame["frame_num"]:
            raise ValueError("Changed source grid")
        if f not in targets:
            continue
        taken = {r["source"] for r in frame["robots"]}
        boxes = [
            d["main_box"]
            for j, d in enumerate(update["fused"])
            if f"fused/{j}" not in taken and d.get("main_box") and d.get("has_main_box")
        ]
        if boxes:
            tasks[f] = boxes
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    pending = []
    result = []

    def flush():
        if not pending:
            return
        found = reader.detect([z[-1] for z in pending], conf=0.1, imgsz=448)
        rows = []
        images = []
        for (f, box, x, y, img), dets in zip(pending, found, strict=True):
            for (a, b, c, d), conf, color in dets:
                if min(c - a, d - b) < 9 or color not in packet["roster"]:
                    continue
                if not (
                    box[0] <= x + (a + c) / 2 <= box[2]
                    and box[1] <= y + (b + d) / 2 <= box[3]
                ):
                    continue
                l, t, r, bot = ws.pad_box((a, b, c, d), 0.25, 384, 384)
                images.append(img[t:bot, l:r].copy())
                rows.append(
                    {
                        "frame": f,
                        "view": "main",
                        "box": [x + a, y + b, x + c, y + d],
                        "confidence": conf,
                        "color": color,
                    }
                )
        if rows:
            predictions = reader.read(
                images, [packet["roster"]] * len(rows), [r["color"] for r in rows]
            )
            for r, q in zip(rows, predictions, strict=True):
                result.append(dict(r, team=q["team"], text=q["read"], p=q["p"]))
        pending.clear()

    try:
        for f in range(max(tasks, default=-1) + 1):
            if not cap.grab():
                raise ValueError("Short video")
            if f not in tasks:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError("Decode failed")
            for box in tasks[f]:
                x, y = tile(box, w, ht)
                pending.append(
                    (
                        f,
                        box,
                        x,
                        y,
                        image[v + y : v + y + 384, u + x : u + x + 384].copy(),
                    )
                )
                if len(pending) == 24:
                    flush()
        flush()
    finally:
        cap.release()
    return result, sum(map(len, tasks.values()))


def main():
    from web.students.paths import BUMPER_WEIGHTS, MODELS

    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=h.private)
    p.add_argument("--scans", type=h.private, required=True)
    p.add_argument("--out", type=h.private, required=True)
    p.add_argument("--device", default="cpu", choices=["mps", "cuda", "cpu"])
    args = p.parse_args()
    cfg = batch.read(args.reference)
    args.out.mkdir(parents=True, exist_ok=False)
    reader = ws.StudentReader(device=args.device, require_gpu=args.device != "cpu")
    for e in batch.read(Path(cfg["plan"])):
        m = e["match"]
        path = args.scans / (m + ".json")
        if not path.exists():
            continue
        start = time.monotonic()
        info = batch.read(path)
        frozen = Path(cfg["reference"]) / m / "paths.json"
        meta, manifest, video, _, _, files, pr = batch.inputs(
            e, batch.source_revision()
        )
        packet = batch.read(files["reads"])
        if (
            h.file_hash(frozen) != cfg["artifacts"][str(frozen)]
            or info["scan"] != pr["hashes"]["reads"]
            or packet["weights"]
            != [h.file_hash(x) for x in (BUMPER_WEIGHTS, MODELS / "s1_digits.pt")]
        ):
            raise ValueError("Reference or detector mismatch")
        _, bundle = capture.load_bundle(files["capture"].parent)
        trace = wm.captured_trace(
            manifest, bundle, batch.read(files["job"]), meta, video
        )
        rows, n = scan(reader, video, packet, trace, batch.read(frozen), info["grid"])
        info.update(
            tile_start=len(info["reads"]),
            tile_count=n,
            tile_s=time.monotonic() - start,
            tile_device=args.device,
        )
        info["reads"].extend(rows)
        h.save(args.out / path.name, info)
        print(m, len(rows), n, info["tile_s"], flush=True)


if __name__ == "__main__":
    main()
