"""Fit team-specific length and width from visible bumper spans in main-camera crops."""

import os

import cv2
import numpy as np
from scipy.optimize import least_squares

from .curie import ROOT, TEAM, cameras, geometry
from .curie_refs import annotations
from .refine_refs import DEST


def observations(data, poses, *, main=None, blue_count=2):
    """Compare the measured horizontal span to the two projected edge vectors."""
    cam = cameras()[0] if main is None else main
    xy = data["xy"][:-1]
    usable = poses["directed"][::3] & poses["visible"][::3, :, 0]
    if main is None:
        reserved = [f for q, f, j, c, a, role in annotations() if role == "check"]
        usable &= (
            np.min(np.abs(data["frames"][:-1, None] - np.array(reserved)), axis=1)[
                :, None
            ]
            > 12
        )
    tr, _, _, _, _ = geometry(cam, xy.reshape(-1, 2), 0)
    tr = tr.reshape(*xy.shape[:2], 2, 3)
    r = poses["rings"][::3, :, 0].astype(float) / 8
    p = np.einsum(
        "...ab,...rcb->...rca",
        np.linalg.inv(tr[..., :2]),
        r - tr[:, :, None, None, :, 2],
    )
    tiles = data["images"][:-1, :, 0]
    for i, j in zip(*np.nonzero(usable)):
        rings = p[i, j]
        mid = rings[1]
        # Fit the measured, colored silhouette only in the band of expected bumper heights.
        mask = np.zeros((96, 96), np.uint8)
        for k in range(4):
            l = (k + 1) % 4
            if mid[l, 0] > mid[k, 0]:
                continue
            face = rings[[0, 0, 2, 2], [k, l, l, k]]
            cv2.fillConvexPoly(mask, np.int32(np.rint(face)), 1)
        mask = cv2.dilate(mask, np.ones((9, 15), np.uint8))
        b, g, red = cv2.split(tiles[i, j].astype(np.float32))
        color = (
            (b - np.maximum(red, g) > 20)
            if j < blue_count
            else ((red - np.maximum(g, b) > 28) & (b > 0.40 * g))
        )
        ink = mask * color
        # Ignore isolated colored pixels. Exclude clipped, sparse and obstructed traces.
        cols = np.flatnonzero(ink.sum(0) >= 2)
        if len(cols) < 26 or cols[0] < 2 or cols[-1] > 93:
            continue
        span = cols[-1] - cols[0] + 1
        if len(cols) / span < 0.77 or ink.sum() / span < 3:
            continue
        along = abs(mid[0, 0] + mid[1, 0] - mid[2, 0] - mid[3, 0]) / 1.72
        across = abs(mid[0, 0] + mid[3, 0] - mid[1, 0] - mid[2, 0]) / 1.72
        if not 0.65 < span / (along + across) < 1.06:
            continue
        yield i, j, along, across, span


def fit(edges, observed):
    # Both extents are in metres. Weak shrinkage limits sensitivity to color loss on oblique views.
    def residual(size):
        return np.r_[
            edges @ size - observed, (size - 0.86) * 45, 70 * (size[1] - size[0])
        ]

    return least_squares(
        residual, [0.86, 0.86], bounds=(0.72, 1.02), loss="soft_l1", f_scale=3
    ).x


def main():
    os.umask(0o077)
    data = np.load(ROOT / "q8.npz")
    poses = np.load(ROOT / "bumper-poses.npz")
    rows = np.array(list(observations(data, poses)))
    result = []
    for j, team in enumerate(TEAM):
        f = rows[rows[:, 1] == j]
        # Reserve alternating 5-second blocks for a span check.
        test = (f[:, 0] // 50 % 2) == 1
        a, b = f[:, 2:4], f[:, 4]
        size = fit(a[~test], b[~test])
        ref, candidate = (np.abs(a[test] @ s - b[test]) for s in ([0.86, 0.86], size))
        print(
            team,
            len(f),
            len(candidate),
            np.round(size, 3),
            np.round(
                [np.median(ref), np.median(candidate), ref.mean(), candidate.mean()], 2
            ),
            "reverse",
            fit(a[test], b[test]).round(3),
        )
        disagreement = np.abs(size - fit(a[test], b[test]))
        trust = len(f) / (len(f) + 150) / (1 + (disagreement / 0.08) ** 2)
        result.append(0.86 + trust * (fit(a, b) - 0.86))
    np.savez(DEST / "dimensions.npz", sizes=result, observations=rows, teams=TEAM)


if __name__ == "__main__":
    main()
