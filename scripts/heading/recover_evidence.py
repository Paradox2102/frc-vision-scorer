"""Verify projected bumper fabric against a local search around each proposed position."""

import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .bumper_style import project
from .curie import geometry
from .holdout_data import OUT, TEST, recording
from .recover_views import DEST


def models(folder):
    estimates = []
    for name in ("first", "second", "direct"):
        with np.load(folder / f"{name}.npz") as s:
            estimates.append(
                s["moments"]
                if name == "direct"
                else s["moments"] * s["quality"][..., None]
            )
    return np.stack(estimates)


def fabric(tiles, local, red):
    """Seek a narrow horizontal band of alliance fabric on the near faces.

    Penalize broad patches of field color and large shifts. Offsets are in
    normalized 96px query coordinates, translated to pixels by the caller.
    """
    dy, dx = np.mgrid[-8:9:2, -14:15:2]
    delta = np.stack([dx.ravel(), dy.ravel()], -1)
    mid = local[:, 1]
    vec = np.roll(mid, -1, axis=1) - mid
    weight = np.maximum(0, -vec[:, :, 0])
    weight /= np.maximum(1, weight.sum(1, keepdims=True))
    line = mid[:, :, None] + np.linspace(0.06, 0.94, 11)[:, None] * vec[:, :, None]
    pixels = np.rint(line[:, None] + delta[None, :, None, None]).astype(int)
    x, y = pixels.clip(0, 95).transpose(4, 0, 1, 2, 3)
    b, g, r = tiles.astype(np.float32).transpose(3, 0, 1, 2)
    blue = (b - np.maximum(g, r) - 9) / 32
    crimson = (r - np.maximum(g, b) - 10) / 34 * np.clip((b - 0.38 * g - 3) / 14, 0, 1)
    ink = np.clip(np.where(red[:, None, None], crimson, blue), 0, 1)
    band = np.stack([cv2.GaussianBlur(p, (7, 7), 1.45) for p in ink])
    ix = np.arange(len(mid))[:, None, None, None]
    trace = band[ix, y, x]
    below = band[ix, np.minimum(y + 9, 95), x]
    above = band[ix, np.maximum(y - 10, 0), x]
    response = (trace - 0.55 * below - 0.17 * above).mean(-1)
    scores = (response * weight[:, None]).sum(-1) - 0.13 * ((delta / [12, 8]) ** 2).sum(
        -1
    )
    peak = np.argmax(scores, axis=1)
    return scores.max(1), delta[peak]


def evidence(m):
    folder = DEST / m
    _, cams = recording(m)
    d = dict(np.load(folder / "search.npz"))
    crops = np.load(folder / "queries.npy", mmap_mode="r")
    net = models(folder)
    obs = net.mean(0)
    sizes = np.load(OUT / m / "decoded.npz")["sizes"]
    score = np.zeros_like(d["scale"])
    offset = np.zeros_like(d["uv"])
    for c, cam in enumerate(cams):
        i, j = np.nonzero(d["eligible"][:, :, c])
        xy = d["xy"][i, j]
        tr = geometry(cam, xy, c)[0]
        length, width = sizes[j].T
        heading = np.angle(obs[i, j, c, 0])
        ring = project(cam, xy[:, None], heading, width, length=length)
        local = np.einsum(
            "nab,nrcb->nrca",
            np.linalg.inv(tr[:, :, :2]),
            ring - tr[:, None, None, :, 2],
        )
        for a in range(0, len(i), 128):
            k = slice(a, a + 128)
            ix = i[k], j[k], c
            v, shift = fabric(crops[ix], local[k], j[k] >= 3)
            score[ix] = v
            offset[ix] = np.einsum("nab,nb->na", tr[k, :, :2], shift)
    w = np.maximum(score, 0.0)[..., None]
    offset = gaussian_filter1d(w * offset, 1.55, axis=0) / np.maximum(
        0.06, gaussian_filter1d(w, 1.55, axis=0)
    )
    np.savez(folder / "evidence.npz", score=score, offset=offset)
    for c in range(3):
        valid = d["eligible"][:, :, c]
        print(
            m,
            c,
            "color",
            np.round(np.percentile(score[:, :, c][valid], [25, 50, 75, 90]), 2),
            "strength",
            np.round(np.percentile(abs(obs[:, :, c, 0][valid]), [25, 50, 75, 90]), 2),
            flush=True,
        )


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    for name in sys.argv[1:] or TEST:
        evidence(name)
