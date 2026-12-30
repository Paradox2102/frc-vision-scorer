"""Reuse the frozen B1 solver results and project the measured robots into each video."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.lineup.matched import MATCHES, job, read

from .data import SIDE, square
from .grid import arrays


def projected_boxes(xy, cal):
    """Enclose a generic robot above the solved ground centre."""
    xyz = np.array(
        [[a, b, z] for a in [-0.45, 0.45] for b in [-0.45, 0.45] for z in [0.0, 0.87]]
    )
    points = np.pad(xy, ((0, 0), (0, 1)))[:, None, :] + xyz
    uv = cv2.projectPoints(
        points.reshape(-1, 3),
        *[np.array(cal[k], float) for k in ["rvec", "tvec", "K", "D"]],
    )[0].reshape(len(points), 8, 2)
    return np.column_stack([uv.min(1), uv.max(1)])


def crops(video, cal, frames, xy, visible, fps):
    boxes = np.zeros((*visible.shape, 4), int)
    boxes[visible] = np.rint(projected_boxes(xy[visible], cal)).astype(int)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if abs(cap.get(5) - fps) > 0.01 or [cap.get(i) for i in [3, 4]] != [1920, 1080]:
        cap.release()
        raise ValueError("Expected matching 1080p main video")
    tiles = np.zeros((*visible.shape, SIDE, SIDE, 3), np.uint8)
    mask = np.zeros_like(visible)
    current = -1
    try:
        for i, num in enumerate(frames):
            while current < num:
                if not cap.grab():
                    raise OSError(video)
                current += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise OSError(video)
            for j in np.where(visible[i])[0]:
                crop = square(frame, boxes[i, j])
                if crop is not None:
                    tiles[i, j] = crop
                    mask[i, j] = True
    finally:
        cap.release()
    return tiles, mask, boxes


def prepare(inputs):
    archive, out, key = inputs
    cv2.setNumThreads(1)
    folder = archive / f"{key}-routine"
    video, _, (rt, _) = job(folder.name, key, archive)
    snapshot = read(folder / "whole_match.json")
    frames, teams, xy, visible, segments = arrays(snapshot)
    version = read(folder / "record.json")["calibration"]
    path = Path("web/uploads") / f"calibration_{key.split('_')[0]}_main__{version}.json"
    cal = json.loads(path.read_bytes())["calibration"]
    tiles, mask, boxes = crops(video, cal, frames, xy, visible, rt.src_fps)
    np.savez(
        out / f"{key}.npz",
        tiles=tiles,
        mask=mask,
        boxes=boxes,
        frames=frames,
        teams=teams,
        fingerprint=rt.fingerprint,
        xy=xy,
        visible=visible,
        segments=segments,
    )
    return key, mask.sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        for r in pool.map(prepare, [(a.archive, a.out, k) for k in MATCHES]):
            print(r, flush=True)
