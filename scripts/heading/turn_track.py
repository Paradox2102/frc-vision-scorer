"""Motion-assisted heading for the 30 fps Curie QM8 wireframe comparison."""

import os

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .bumper_track import expand
from .curie import ROOT
from .decoder import error
from .refine_refs import DEST
from .turn_samples import OUT
from .wireframe_refine import build


def avg(data, s):
    return gaussian_filter1d(data, s, axis=0)


def path(m, rate, conf):
    """Viterbi over heading AND angular velocity. Rates are radians per frame."""
    # Costs in degrees per 30 Hz step. A sustained turn can continue without
    # paying a separate acceleration penalty at each observation.
    acc, speed, motion = 2.3, 12.0, 6.0
    bins, R = 120, 6
    weights = (3.0, 1.5, 1.8)
    T, J = m.shape[:2]
    grid = np.arange(bins) * np.pi * 2 / bins
    basis = np.exp(-1j * np.outer([1, 2, 4], grid))
    obs = m / np.maximum(1, np.abs(m))
    evidence = (((obs * weights) @ basis).real).astype("float32")
    steps = np.arange(-R, R + 1)
    vel = steps * 360.0 / bins
    # Optical tracks on the upper chassis understate rotation in these crops.
    pred = vel[None, None, :] - np.degrees(1.75 * rate)[:, :, None]
    prior = (
        0.5 * (vel / speed) ** 2 + 0.5 * conf[:, :, None] * (pred / motion) ** 2
    ).astype("float32")
    trans = (0.5 * ((vel[:, None] - vel) / acc) ** 2).astype("float32")
    before = (np.arange(bins)[None, :] - steps[:, None]) % bins
    best = evidence[0, :, None, :] - prior[0, :, :, None]
    back = np.empty((T, J, len(steps), bins), np.int8)
    for i in range(1, T):
        scores = best[:, None] - trans[None, :, :, None]
        prev = scores.argmax(axis=2)
        back[i] = prev
        merit = scores.max(axis=2)
        best = (
            merit[:, np.arange(len(steps))[:, None], before]
            + evidence[i, :, None, :]
            - prior[i, :, :, None]
        )
    v, a = np.divmod(best.reshape(J, -1).argmax(1), bins)
    y = np.empty((T, J), float)
    y[-1] = grid[a]
    for i in range(T - 1, 0, -1):
        a = before[v, a]
        y[i - 1] = grid[a]
        v = back[i, np.arange(J), v, a]
    return avg(np.unwrap(y, axis=0), 1.15)


def pick(orig, proposed, rate, conf, visible):
    # Only intervene in turns and require reliable motion for changing a side.
    turn = np.maximum(
        abs(np.gradient(proposed, axis=0)), abs(np.gradient(orig, axis=0))
    )
    power = np.maximum(turn, abs(rate) * conf)
    activity = maximum_filter1d(avg(power, 2), size=17, axis=0)
    gain = np.clip((np.degrees(activity) - 1.0) / 2.5, 0, 1)
    distance = error(orig, proposed)
    weight = rate * conf
    for k in range(orig.shape[1]):
        edges = np.diff(
            np.r_[False, distance[:, k] > np.deg2rad(16), False].astype(int)
        )
        for a1, a2 in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            p = slice(max(0, a1 - 8), a2 + 8)
            if np.max(distance[a1:a2, k]) < np.deg2rad(42):
                continue
            advantage = np.diff(proposed[p, k] - orig[p, k])
            motion = weight[p, k][1:]
            agree = np.dot(advantage, motion) / max(0.1, np.sum(abs(advantage)))
            if np.degrees(agree) > 1.4 and visible[p, k].mean() > 0.65:
                gain[p, k] = 1
            else:
                gain[p, k] = 0
    g = avg(gain, 2)
    g = np.where(distance > np.pi / 2, gain, g)
    return np.unwrap(orig + g * np.angle(np.exp(1j * (proposed - orig))), axis=0)


def main():
    os.umask(0o077)
    data = np.load(ROOT / "q8.npz")
    poses = np.load(DEST / "bumper-poses.npz")
    coarse = np.load(DEST / "decoded.npz")["angles"]
    old = expand(coarse[..., None])[..., 0]
    vis = poses["visible"][:, :, 0] & poses["directed"]
    motion = np.load(OUT / "motion.npz")
    rate, confidence = motion["rate"], motion["confidence"]
    dense = np.load(OUT / "dense.npz")["moments"]
    if not np.array_equal(
        np.load(OUT / "samples.npz")["frames"], poses["start"] + np.arange(len(old)) * 2
    ):
        raise ValueError("Mismatched crop clock")
    proposed = path(dense, rate, confidence)
    yaw = pick(old, proposed, rate, confidence, vis)
    updated = build(
        data,
        np.load(ROOT / "bumper-poses.npz"),
        coarse,
        np.load(DEST / "dimensions.npz")["sizes"],
        display_angles=yaw,
    )
    for name in ("teams", "start", "visible", "directed"):
        if not np.array_equal(poses[name], updated[name]):
            raise ValueError(f"Unexpected change to {name}")
    np.savez(OUT / "decoded.npz", angles=yaw, proposed=proposed)
    np.savez_compressed(OUT / "bumper-poses.npz", **updated)


if __name__ == "__main__":
    main()
