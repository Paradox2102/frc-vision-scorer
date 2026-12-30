"""Sample every output frame of the QM8 video for heading and turn-rate evidence."""

import os

import cv2
import numpy as np

from .bumper_track import expand
from .curie import PANELS, ROOT, TEAM, cameras, geometry
from .curie_track import corner_support, predict
from .reference_match import estimate, extract
from .refine_refs import DEST
from .wireframe_refine import fuse

OUT = ROOT / "v3"


def sample(data):
    xy = expand(data["xy"])
    frames = data["frames"]
    if not np.all(np.diff(frames) == 6):
        raise ValueError("Expected 10 Hz positions on the 60 Hz clock")
    tr, bearing, ok, _, _ = (
        np.stack(col, 1).reshape(len(xy), len(TEAM), len(PANELS), *col[0].shape[1:])
        for col in zip(
            *(geometry(cal, xy.reshape(-1, 2), v) for v, cal in enumerate(cameras())),
            strict=True,
        )
    )
    support = expand(corner_support(data))
    valid = ok & (support > 0) & np.repeat(data["valid"][:-1], 3, axis=0)
    samples = np.zeros((*valid.shape, 96, 96, 3), np.uint8)
    tr[..., 1, :] *= 0.5
    cap = cv2.VideoCapture(str(ROOT / "game.mp4"))
    if cap.get(5) != 60:
        raise ValueError("Unexpected video clock")
    cap.set(1, int(frames[0]))
    try:
        for i in range(len(xy)):
            ret, frame = cap.read()
            if not ret:
                raise ValueError(f"Missing output frame {i}")
            for j, c in zip(*np.nonzero(valid[i])):
                x, y, w, h = PANELS[c]
                img = frame[y : y + h : 2, x : x + w]
                samples[i, j, c] = cv2.warpAffine(
                    img,
                    tr[i, j, c],
                    (96, 96),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                )
            cap.grab()
    finally:
        cap.release()
    same = valid[::3]
    if not np.array_equal(samples[::3][same], data["images"][:-1][same]):
        raise ValueError("Crops drifted from the original across the match")
    np.savez(
        OUT / "samples.npz",
        images=samples,
        valid=valid,
        bearing=bearing,
        support=support,
        frames=np.arange(frames[0], frames[-1], 2),
    )


def infer_dense():
    with np.load(OUT / "samples.npz") as f:
        dense = dict(f)
    models = []
    for name, folder in [("first", ROOT.parent), ("second", DEST)]:
        target = OUT / f"{name}.npz"
        predict(dense, folder, destination=target)
        with np.load(target) as result:
            models.append(result["moments"] * result["quality"][..., None])
    extract(dense, folder=OUT, active=dense["valid"])
    models.append(estimate(dense, folder=OUT))
    np.savez(OUT / "dense.npz", moments=fuse(models, dense["support"]))


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    sample(np.load(ROOT / "q8.npz"))
    print("Verified 30 Hz crops", flush=True)
    infer_dense()
