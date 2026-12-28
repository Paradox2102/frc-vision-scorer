"""Evidence-gated occlusion recovery for the frozen Curie heading experiment."""

import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .holdout_data import OUT, TEST, recording
from .recover_evidence import models
from .recover_views import DEST
from .turn_flow import measure
from .turn_track import path


def average(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0)


def supported(weak, strong, minimum=5):
    """Keep runs with sustained support. Neither endpoint may be extrapolated."""
    out = np.zeros_like(weak)
    for idx in np.ndindex(weak.shape[1:]):
        entry = (slice(None),) + idx
        starts = np.diff(np.r_[False, weak[entry], False].astype(int))
        for a, b in zip(
            np.flatnonzero(starts == 1), np.flatnonzero(starts == -1), strict=True
        ):
            if b - a >= minimum and strong[entry][a:b].sum() >= min(3, minimum):
                out[entry][a:b] = True
    return out


def narrow_band(d, tiles):
    """Reject brightly painted ramps and field walls spanning most of the crop."""
    active = d["eligible"]
    mask = np.zeros_like(active)
    ix = np.array(np.nonzero(active)).T
    for start in range(0, len(ix), 500):
        k = tuple(ix[start : start + 500].T)
        b, g, r = tiles[k][:, 43:77, 18:78].astype(np.int16).transpose(3, 0, 1, 2)
        ink = np.where(
            k[1][:, None, None] >= 3,
            (r - np.maximum(g, b) > 22) & (b > 0.39 * g),
            b - np.maximum(r, g) > 20,
        )
        mass = ink.mean((1, 2))
        shiny = (ink & (np.maximum(r, b) > 170)).mean((1, 2))
        mask[k] = (mass > 0.022) & (mass < 0.325) & (shiny < 0.072)
    return mask


def proposals(d, old, score, net, band):
    eligible = d["eligible"]
    base = old["visible"]
    src = d["src"]
    reliable = (src == 1) | (src == 2)
    strength = abs(net.mean(0)[..., 0])
    color = average(score, 1.3) / np.maximum(0.4, average(eligible.astype(float), 1.3))
    force = average(strength, 1.5) / np.maximum(
        0.4, average(eligible.astype(float), 1.5)
    )
    numbered = d["feet"][..., 1] > 0
    good = np.zeros_like(eligible)
    weak = np.zeros_like(eligible)
    good[:, :, 0] = (color[:, :, 0] > np.where(reliable, 0.115, 0.23)) & (
        force[:, :, 0] > np.where(reliable, 0.22, 0.38)
    )
    weak[:, :, 0] = (color[:, :, 0] > np.where(reliable, 0.045, 0.11)) & (
        force[:, :, 0] > 0.11
    )
    # Low corner cameras often see a different robot along the same ray.
    # Require an unambiguous projection and a local fabric response.
    for c in (1, 2):
        uv = d["uv"][:, :, c]
        scl = d["scale"][:, :, c]
        separation = np.linalg.norm(uv[:, :, None] - uv[:, None, :], axis=-1)
        rival = (eligible[:, :, c] | base[:, :, c])[:, None, :] & ~np.eye(6, dtype=bool)
        overlap = (
            rival & (separation < 0.54 * (scl[:, :, None] + scl[:, None, :]))
        ).any(-1)
        safe = ~overlap | numbered[:, :, c]
        tracked = reliable | numbered[:, :, c]
        good[:, :, c] = (
            safe
            & (color[:, :, c] > np.where(tracked, 0.23, 0.32))
            & (force[:, :, c] > np.where(tracked, 0.205, 0.34))
        )
        weak[:, :, c] = safe & (color[:, :, c] > 0.12) & (force[:, :, c] > 0.105)
    # Even a robot outside our search area can obscure a new candidate.
    clear = eligible.copy()
    for c in range(3):
        uv = d["uv"][:, :, c]
        scl = d["scale"][:, :, c]
        dx, dy = np.abs(uv[:, :, None] - uv[:, None, :]).transpose(3, 0, 1, 2)
        near = scl[:, None, :]
        blocker = (
            (near > 1.06 * scl[:, :, None])
            & (src[:, None, :] > 0)
            & (src[:, None, :] != 4)
        )
        blocked = (blocker & (dx < 0.52 * near) & (dy < 0.39 * near)).any(-1)
        if c:
            # The broadcast sponsor banner covers part of both corner images.
            blocked |= (
                (uv[:, :, 1] + 0.4 * scl > 980)
                & (uv[:, :, 0] + 0.45 * scl > 510)
                & (uv[:, :, 0] - 0.45 * scl < 1410)
            )
        clear[:, :, c] &= ~blocked
        weak[:, :, c] &= ~blocked
        good[:, :, c] &= ~blocked
    good &= band
    weak &= average(band.astype(float), 1.6) > 0.24
    # Hold brief dips only when the robot remains inside the same search area.
    candidate = eligible & weak & (score > 0.018)
    for i in [1, 2, 3]:
        candidate[i:-i] |= (
            candidate[: -2 * i]
            & candidate[2 * i :]
            & clear[i:-i]
            & (color[i:-i] > 0.07)
        )
    return supported(candidate | base, good | base, minimum=5) & eligible


def combine(m, add, net):
    before = np.load(OUT / m / "moments.npz")["combined"]
    new = net.mean(0) * add[..., None]
    strength = abs(new[..., 0])
    weights = strength * np.array([1.0, 0.66, 0.66])
    strongest = weights.max(-1)
    extra = (new * weights[..., None]).sum(2) / np.maximum(
        0.001, weights.sum(2)[..., None]
    )
    existing = abs(before[..., 0])
    w = strongest / np.maximum(0.001, strongest + existing)
    w = np.where((existing > 0.28) & ~add[:, :, 0], w * 0.25, w)
    return before * (1 - w[..., None]) + extra * w[..., None]


def motion(m, d, visible):
    f = DEST / m
    _, cams = recording(m)
    base = np.load(OUT / m / "images.npy", mmap_mode="r")
    crop = np.load(f / "queries.npy", mmap_mode="r")
    main = np.where(
        d["eligible"][:, :, 0, None, None, None], crop[:, :, 0], base[:, :, 0]
    )
    inputs = {"images": main[:, :, None], "bearing": d["bearing"]}
    poses = {"visible": visible, "directed": visible[:, :, 0]}
    rate, confidence = measure(inputs, poses, d["xy"], main=cams[0], blue_count=3)
    np.savez(f / "motion.npz", rate=rate, confidence=confidence, visible=visible)


def solve(m):
    f = DEST / m
    d = dict(np.load(f / "search.npz"))
    old = dict(np.load(OUT / m / "bumper-poses.npz"))
    if not np.array_equal(d["teams"], TEST[m]) or not np.array_equal(
        old["teams"], TEST[m]
    ):
        raise ValueError("Roster mismatch")
    ev = np.load(f / "evidence.npz")
    net = models(f)
    band = narrow_band(d, np.load(f / "queries.npy", mmap_mode="r"))
    add = proposals(d, old, ev["score"], net, band)
    visible = old["visible"] | add
    print(
        m,
        "additional panels",
        add.sum((0, 1)),
        "new times",
        (visible.any(2) & ~old["visible"].any(2)).sum(),
        flush=True,
    )
    combined = combine(m, add, net)
    motion(m, d, visible)
    flow = np.load(f / "motion.npz")
    yaw = path(combined, flow["rate"], flow["confidence"])
    np.savez(f / "trajectory.npz", visible=visible, combined=combined, yaw=yaw)
    print(m, "solved", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    for name in sys.argv[1:] or TEST:
        solve(name)
