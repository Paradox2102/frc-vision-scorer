"""Prepare labelled traces and optional camera observations for the temporal models."""

import argparse
import csv
import hashlib
import io
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def asset(info):
    """Use only locally staged archives that match the frozen manifest."""
    name = Path(info["url"]).name
    path = Path(".parallax-dev/sim25/cache") / name
    if not path.exists() and "PARALLAX_SIM_ARCHIVE" in os.environ:
        path = Path(os.environ["PARALLAX_SIM_ARCHIVE"]) / (
            info["match"][4:] + path.suffix
        )
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
            raise ValueError(f"Simulation archive checksum mismatch: {name}")
    return path


SLOTS = ("R1", "R2", "R3", "B1", "B2", "B3")
SIDE = 48


def sources():
    root = Path(".parallax-dev/sim25")
    frozen = json.loads((root / "freeze.json").read_bytes())["sim"]
    manifest = json.loads(Path(".parallax-dev/sim1/manifest.json").read_bytes())
    for item in manifest:
        key = item["match"]
        parts = item["assets"]
        yield (
            key,
            frozen[key]["split"],
            parts["data"],
            parts.get("video") if "broadcast_boxes" in item["labels"] else None,
        )
    for key in ("2025oncmp_f1m1", "2025oncmp_f1m2", "2025cmptx_f1m1"):
        yield (
            key,
            "val" if "cmptx" in key else "train",
            root / f"cache/sim_{key}_data.zip",
            None,
        )


def square(image, bbox):
    x, y, r, b = bbox
    size = round(max(r - x, b - y) * 1.18)
    if size < 20 or min(r - x, b - y) < 12:
        return None
    u, v = round((x + r - size) / 2), round((y + b - size) / 2)
    if min(v + size, u + size) <= 0:
        return None
    crop = image[max(v, 0) : v + size, max(u, 0) : u + size]
    if not crop.size:
        return None
    return cv2.resize(crop, (SIDE, SIDE), interpolation=cv2.INTER_AREA)


def extract(args):
    root, (key, split, data, video) = args
    path = root / f"{key}.npz"
    if path.exists():
        return key, "cached"
    cv2.setNumThreads(1)
    with zipfile.ZipFile(asset(data) if isinstance(data, dict) else data) as z:
        meta = json.loads(z.read(f"sim_{key}/match.json"))
        stream = io.StringIO(z.read(f"sim_{key}/positions.csv").decode())
    if (
        meta["match"] != key
        or not 29.9 <= meta["fps"] <= 30.01
        or not meta["simulated"]
    ):
        raise ValueError(key)
    ticks = np.rint(np.arange(0, meta["frames"] - 0.5, meta["fps"] / 10)).astype(int)
    sample = {int(f): i for i, f in enumerate(ticks)}
    count = len(sample)
    state = np.full((count, 6, 3), np.nan, np.float32)
    boxes = np.zeros((count, 6, 4), np.int32)
    for r in csv.DictReader(stream):
        i = sample.get(int(r["frame"]))
        if i is None:
            continue
        j = SLOTS.index(r["slot"])
        state[i, j] = (
            float(r["x_ft"]) * 0.3048,
            float(r["y_ft"]) * 0.3048,
            np.deg2rad(float(r["heading_deg"])),
        )
        if r.get("box_x0") and float(r.get("visible_px", 1000)) > 450:
            boxes[i, j] = [
                round(float(r["box_" + k])) for k in ("x0", "y0", "x1", "y1")
            ]
    if not np.isfinite(state).all():
        raise ValueError(f"Incomplete traces in {key}")
    payload = {
        "state": state,
        "split": split,
        "teams": np.array([str(meta["teams"][s]) for s in SLOTS]),
    }
    if video:
        cap = cv2.VideoCapture(
            str(asset(video)), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2]
        )
        if cap.get(7) != meta["frames"] or abs(cap.get(5) - meta["fps"]) > 0.001:
            raise ValueError(f"Misaligned video {key}")
        mask = np.zeros((count, 6), bool)
        tiles = np.zeros((count, 6, SIDE, SIDE, 3), np.uint8)
        try:
            for i in range(meta["frames"]):
                if not cap.grab():
                    raise OSError("video ended early")
                if i not in sample:
                    continue
                ok, image = cap.retrieve()
                if not ok:
                    raise OSError(key)
                for j, box in enumerate(boxes[sample[i]]):
                    crop = square(image, box)
                    if crop is not None:
                        tiles[sample[i], j] = crop
                        mask[sample[i], j] = True
        finally:
            cap.release()
        payload.update(tiles=tiles, mask=mask, boxes=boxes)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **payload)
    tmp.replace(path)
    return key, split, len(state), int(payload["mask"].sum()) if video else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [
            pool.submit(extract, (args.root, item))
            for item in reversed(list(sources()))
        ]
        for job in futures:
            print(job.result(), flush=True)
