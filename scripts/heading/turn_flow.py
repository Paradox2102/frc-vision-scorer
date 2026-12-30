"""Estimate signed yaw increments from pairs of optical tracks on a robot."""

import os

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .bumper_track import expand
from .curie import ROOT, cameras
from .refine_refs import DEST
from .turn_samples import OUT


def regions(crop, red):
    """Use a tight fabric mask and a second region including the upper chassis."""
    b, g, r = cv2.split(crop.astype(np.int16))
    if red:
        color = r - np.maximum(g, b)
        ink = (color > 23) & (b > 0.4 * g)
        weak = (color > 21) & (b > 0.4 * g)
    else:
        color = b - np.maximum(g, r)
        ink = color > 15
        weak = color > 16
    ink[:47] = False
    ink[84:] = False
    fabric = cv2.dilate(ink.astype(np.uint8), np.ones((5, 7), np.uint8))
    n, labels, stats, center = cv2.connectedComponentsWithStats(fabric)
    quality = 0
    if n > 1:
        distance = np.sum(((center[1:] - [48, 65]) / [24, 10]) ** 2, axis=1)
        it = 1 + np.argmax(stats[1:, 4] * np.exp(-distance))
        width, area = stats[it, [2, 4]]
        quality = (min(width / 45, 1) * min(62 / width, 1) * min(area / 460, 1)) ** 2
        fabric = (labels == it).astype(np.uint8)
    lower = cv2.dilate(weak.astype(np.uint8), np.ones((7, 7), np.uint8))
    ys, xs = np.ogrid[:96, :96]
    body = (((ys - 48) / 31) ** 2 + ((xs - 48) / 24) ** 2 < 1).astype(np.uint8)
    body[48:] = 0
    body[52:82, 23:73] = lower[52:82, 23:73]
    return fabric, quality, body


def shear(start, end, sine, *, fabric):
    """Shared translation cancels. A positive rotation raises points on the right."""
    x, y = ((start + end) / 2).T
    dy = end[:, 1] - start[:, 1]
    i, j = np.nonzero(
        (x[:, None] - x > (16 if fabric else 13))
        & (np.abs(y[:, None] - y) < (13 if fabric else 21))
    )
    if len(i) < (4 if fabric else 5):
        return 0, 0
    steps = (dy[j] - dy[i]) / (x[i] - x[j]) / sine
    rate = np.median(steps)
    noise = np.median(abs(steps - rate))
    weight = min(1, len(i) / (25 if fabric else 36)) / (
        1 + (noise / (0.10 if fabric else 0.11)) ** 2
    )
    return rate, weight


def track(a, b, mask, sine, matched=None):
    fabric = matched is not None
    limit, threshold, separation, window, level = (
        (60, 0.015, 2, 11, 2) if fabric else (75, 0.016, 3, 13, 1)
    )
    pts = cv2.goodFeaturesToTrack(
        a, limit, threshold, separation, mask=mask, blockSize=3
    )
    count = 4 if fabric else 6
    if pts is None or len(pts) < count:
        return 0, 0
    opts = {"winSize": (window, window), "maxLevel": level, "criteria": (3, 12, 0.04)}
    end, ok, err = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **opts)
    rev, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, end, None, **opts)
    good = (
        (ok[:, 0] > 0)
        & (ok2[:, 0] > 0)
        & (err[:, 0] < (20 if fabric else 21))
        & (np.linalg.norm(rev[:, 0] - pts[:, 0], axis=1) < (0.85 if fabric else 0.8))
    )
    if fabric:
        x, y = np.rint(end[:, 0]).astype(int).clip(0, 95).T
        good &= matched[y, x] > 0
    if good.sum() < count:
        return 0, 0
    return shear(pts[good, 0], end[good, 0], sine, fabric=fabric)


def measure(data, poses, xy, *, main=None, blue_count=2):
    center = (cameras()[0] if main is None else main).camera_center
    distance2 = np.sum((xy - center[:2]) ** 2, axis=-1)
    height = center[2] - np.array([0.13, 0.39])
    sine = height / np.sqrt(distance2[..., None] + height**2)
    crops = data["images"][:, :, 0]
    bearing = data["bearing"][:, :, 0]
    visible = poses["visible"][:, :, 0]
    mask = visible & poses["directed"]
    obs = np.zeros((*visible.shape, 2, 2))
    for j in range(visible.shape[1]):
        prev = None
        for i in np.flatnonzero(visible[:, j]):
            crop = crops[i, j]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            fabric, quality, body = regions(crop, j >= blue_count)
            if prev is not None and prev[0] == i - 1:
                _, before, ink, q, region = prev
                if min(q, quality) >= 0.05:
                    obs[i, j, 0] = track(before, gray, ink, sine[i - 1, j, 0], fabric)
                if mask[i, j] and mask[i - 1, j]:
                    obs[i, j, 1] = track(before, gray, region, sine[i - 1, j, 1])
            prev = i, gray, fabric, quality, body
    # Translate camera-relative rates into field yaw. Give the fabric priority
    # over independently moving mechanisms and balls in the upper region.
    delta = np.diff(bearing, axis=0, prepend=bearing[:1])
    weights = obs[..., 1]
    trust = gaussian_filter1d(weights, 2, axis=0)
    rates = gaussian_filter1d(
        (obs[..., 0] + delta[..., None]) * weights, 2, axis=0
    ) / np.maximum(0.18, trust)
    trust[..., 1] *= 0.65
    total = trust.sum(axis=-1)
    rate = (rates * trust).sum(axis=-1) / np.maximum(0.26, total)
    return rate, np.minimum(1.0, total)


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    data = np.load(OUT / "samples.npz")
    poses = np.load(DEST / "bumper-poses.npz")
    xy = expand(np.load(ROOT / "q8.npz")["xy"])
    rate, confidence = measure(data, poses, xy)
    np.savez(OUT / "motion.npz", rate=rate, confidence=confidence)
