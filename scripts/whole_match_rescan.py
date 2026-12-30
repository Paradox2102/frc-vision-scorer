"""Rescan selected broadcast ticks, without conditioning detector or OCR on prior identities."""

import argparse
import os
import time
from pathlib import Path

import cv2

from scripts import hindsight as h
from scripts import whole_match as wm
from scripts import whole_match_batch as batch
from scripts.hindsight_panels import scan
from web.field import window_student as ws

SEARCH = {"main": 1280, "corner_left": 960, "corner_right": 960}


def window(frames, targets, ranges, radius=4):
    if not set(targets) <= set(frames) or frames != sorted(set(frames)):
        raise ValueError("Off-grid target")
    result = set()
    for i, f in enumerate(frames):
        if f in targets:
            lo, hi = next((a, b) for a, b in ranges if a <= f <= b)
            result.update(
                t for t in frames[max(i - radius, 0) : i + radius + 1] if lo <= t <= hi
            )
    return sorted(result)


def search(reader, video, packet, grid):
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    pending = []
    wanted = set(grid)
    rows = []
    try:
        for i in range(max(grid) + 1):
            if not cap.grab():
                raise ValueError("Short video")
            if i not in wanted:
                continue
            ok, img = cap.retrieve()
            if not ok:
                raise ValueError("Unreadable frame")
            pending.append((i, img))
            if len(pending) == 16 or i == grid[-1]:
                for view, size in SEARCH.items():
                    rows.extend(
                        scan(
                            reader,
                            pending,
                            packet["roster"],
                            {view: packet["views"][view]},
                            conf_floor=0.10,
                            min_side=9,
                            imgsz=size,
                        )
                    )
                pending.clear()
    finally:
        cap.release()
    return sorted(rows, key=lambda x: x["frame"])


def main():
    from web.students.paths import BUMPER_WEIGHTS, MODELS

    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("targets", type=Path)
    p.add_argument("--out", type=h.private, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    targets = batch.read(args.targets)
    plan = batch.read(args.plan)
    if not set(targets) <= {e["match"] for e in plan}:
        raise ValueError("Unknown match")
    reader = ws.StudentReader(device=args.device, require_gpu=args.device != "cpu")
    for e in plan:
        m = e["match"]
        if not targets.get(m):
            continue
        start = time.monotonic()
        meta, manifest, video, _, _, files, pr = batch.inputs(
            e, batch.source_revision()
        )
        packet = batch.read(files["reads"])
        if (
            packet["weights"]
            != [h.file_hash(x) for x in (BUMPER_WEIGHTS, MODELS / "s1_digits.pt")]
            or packet["video"] != manifest["video_sha256"]
        ):
            raise ValueError("Checkpoint or recording mismatch")
        frames = [f["frame_num"] for f in meta["frames"]]
        wm.validate_native_grid(packet, frames)
        grid = window(frames, set(targets[m]), meta["summary"]["processing_ranges"])
        print(m, len(grid), flush=True)
        reads = search(reader, video, packet, grid)
        info = {
            "match": m,
            "grid": grid,
            "reads": reads,
            "seconds": time.monotonic() - start,
            "device": args.device,
            "scan": pr["hashes"]["reads"],
            "search": SEARCH,
            "targets": targets[m],
        }
        h.save(args.out / (m + ".json"), info)
        print(m, len(reads), info["seconds"], flush=True)


if __name__ == "__main__":
    main()
