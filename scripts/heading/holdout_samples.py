"""Extract query crops for inference and independent review, never for the reference bank."""

import os

import cv2
import numpy as np

from .bumper_track import expand
from .curie import geometry
from .holdout_data import OUT, TEST, prepare, read_samples, recording


def sample(m):
    folder = OUT / m
    folder.mkdir(exist_ok=True)
    d = prepare(m)
    _, cams = recording(m)
    frames = np.arange(d["frames"][0], d["frames"][-1], 2)
    xy = expand(d["xy"])
    tr, az, ok, _, _ = (
        np.stack(col, 1).reshape(*xy.shape[:2], 3, *col[0].shape[1:])
        for col in zip(
            *(geometry(cam, xy.reshape(-1, 2), c) for c, cam in enumerate(cams)),
            strict=True,
        )
    )
    support = expand(d["support"])
    valid = ok & (support > 0) & np.repeat(d["valid"][:-1], 3, axis=0)
    dense = {
        "frames": frames,
        "bearing": az,
        "support": support,
        "valid": valid,
        "transforms": tr,
    }
    images = read_samples(m, dense, valid)
    np.save(folder / "images.npy", images)
    np.savez(folder / "dense.npz", **dense)
    np.savez(folder / "coarse.npz", **d)
    print(m, images.shape, valid.sum((0, 1)), flush=True)
    ids = np.arange(120, len(images), 300)
    for j, team in enumerate(TEST[m]):
        print(team, valid[ids, j, 0].sum())
    # Fixed elapsed times, in roster order. Keep blank tiles in the review set.
    np.save(folder / "checks.npy", ids)
    for k, part in enumerate(np.array_split(ids, 2)):
        sheet = np.vstack([np.hstack(images[i, :, 0]) for i in part])
        cv2.imwrite(str(folder / f"check{k}.jpg"), sheet)


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    for m in TEST:
        sample(m)
