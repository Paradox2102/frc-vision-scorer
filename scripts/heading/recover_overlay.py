"""Project supported recoveries into #4 wireframes while preserving existing tracks."""

import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .bumper_style import project
from .bumper_track import expand
from .curie import PANELS
from .decoder import error
from .holdout_data import OUT, TEST, recording
from .recover_track import supported
from .recover_views import DEST


def confidence(z, yaw, visible):
    # Rotate the observations into the moving robot frame before pooling.
    # Opposing front estimates cancel and fast, coherent turns remain strong.
    evidence = np.real(z * np.exp(-1j * yaw))
    seen = visible.any(-1)
    aligned = gaussian_filter1d(np.where(seen, evidence, 0.0), 4.0, axis=0)
    local = maximum_filter1d(np.where(seen, evidence, 0.0), size=13, axis=0)
    main = visible[:, :, 0]
    strong = (aligned > np.where(main, 0.16, 0.23)) & (
        local > np.where(main, 0.27, 0.33)
    )
    near = (aligned > np.where(main, 0.075, 0.13)) & (local > 0.2)
    return supported(seen & near, strong, minimum=4)


def transition(previous, new, reported, visible, accept):
    """Adjust only near outages. Stay on the old track outside the recovery."""
    # Blend short corrections across a circular seam. For incompatible sides,
    # leave a short unmarked interval rather than snapping 90 degrees on screen.
    known = reported & visible.any(2)
    delta = np.angle(np.exp(1j * (new - previous)))
    proximity = gaussian_filter1d((~known).astype(float), 4, axis=0)
    blend = np.where(known, np.minimum(1.0, 2 * proximity), 1.0)
    blend[known & (np.abs(delta) > np.deg2rad(36))] = 0
    yaw = previous + blend * delta
    directed = known | accept
    jump = error(yaw[1:], yaw[:-1]) > np.deg2rad(26)
    jump &= directed[1:] & directed[:-1]
    directed[1:] &= ~(jump & ~known[1:])
    directed[:-1] &= ~(jump & ~known[:-1])
    directed = supported(directed, directed, minimum=3) | known
    return yaw, directed


def build(m):
    folder = DEST / m
    old = dict(np.load(OUT / m / "bumper-poses.npz"))
    decoded = np.load(OUT / m / "decoded.npz")
    track = np.load(folder / "trajectory.npz")
    search = np.load(folder / "search.npz")
    visible = track["visible"]
    prior = old["visible"]
    baseline = prior.any(2) & old["directed"]
    direction = confidence(track["combined"][..., 0], track["yaw"], visible)
    yaw, known = transition(
        decoded["yaw"], track["yaw"], old["directed"], prior, direction
    )
    # Existing squares keep their registered center. Newly found views use the
    # field projection plus their own measured translation on the fabric.
    offset = np.load(folder / "evidence.npz")["offset"]
    xy = search["xy"]
    base_xy = expand(np.load(OUT / m / "coarse.npz")["xy"])
    sizes = decoded["sizes"]
    rings = old["rings"].astype(float) / 8
    _, cams = recording(m)
    for c, cam in enumerate(cams):
        update = visible[:, :, c] & (
            ~prior[:, :, c]
            | (known & (~baseline | (error(yaw, decoded["yaw"]) > 0.0001)))
        )
        a, j = np.nonzero(update)
        was = prior[a, j, c]
        points = np.where(was[:, None], base_xy[a, j], xy[a, j])
        l, w = sizes[j].T
        length = np.where(known[a, j], l, (l + w) / 2)
        width = np.where(known[a, j], w, (l + w) / 2)
        projected = (
            project(cam, points[:, None], yaw[a, j], width, length=length)
            + PANELS[c][:2]
        )
        shift = offset[a, j, c].copy()
        shift[was] = (rings[a[was], j[was], c, 1] - projected[was, 1]).mean(1)
        rings[a, j, c] = projected + shift[:, None, None]
    if not np.isfinite(rings).all() or np.max(np.abs(rings)) >= 4096:
        raise ValueError("Out of bounds")
    if np.any(prior & ~visible) or np.any(baseline & ~known):
        raise ValueError("Lost an existing report")
    new = known & ~baseline
    print(
        m,
        visible.sum((0, 1)),
        known.sum(),
        np.sum(new),
        np.sum(new & prior.any(2)),
        np.sum(new & ~visible[:, :, 0]),
        flush=True,
    )
    np.savez_compressed(
        folder / "bumper-poses.npz",
        **{
            **old,
            "visible": visible,
            "directed": known,
            "rings": np.rint(8 * rings).astype(np.int16),
        },
    )
    np.savez(folder / "decoded.npz", yaw=yaw)


if __name__ == "__main__":
    os.umask(0o077)
    for name in sys.argv[1:] or TEST:
        build(name)
