"""Replay the QM8 tracking pipeline with the frozen playoff networks and automatic XY."""

import os
import sys

import cv2
import numpy as np

from web.field.field_model import FieldModel
from web.field.occlusion import hub_prisms, occluded_by_hub

from .bumper_dimensions import fit, observations
from .bumper_style import project
from .bumper_track import align, complete_axes, expand, interpolate
from .curie import PANELS
from .curie_track import follow
from .holdout_data import OUT, TEST, recording
from .turn_flow import measure
from .turn_track import path, pick
from .wireframe_refine import build, decode

NAMES = {"sf13m1": "SF13", "f1m1": "Final1"}


def size_fit(data, base, cam):
    """Fit unlabelled fabric spans. No images are stored or added to the references."""
    rows = np.array(list(observations(data, base, main=cam, blue_count=3))).reshape(
        -1, 5
    )
    sizes = np.full((len(base["teams"]), 2), 0.86)
    for j in range(len(sizes)):
        group = rows[rows[:, 1] == j]
        split = (group[:, 0] // 50 % 2) == 1
        if min(split.sum(), (~split).sum()) < 5:
            continue
        x, y = group[:, 2:4], group[:, 4]
        disagreement = abs(fit(x[split], y[split]) - fit(x[~split], y[~split]))
        trust = len(x) / (len(x) + 150) / (1 + (disagreement / 0.08) ** 2)
        sizes[j] += trust * (fit(x, y) - 0.86)
    return sizes


def baseline(m, d, models, cams):
    folder = OUT / m
    primary = models["primary"][::3]
    first, _ = follow(primary[..., 0])
    directed = np.isfinite(first)
    axes = complete_axes(first, primary[:, :, 0, 2])
    if not np.isfinite(axes).all():
        raise ValueError("No appearance evidence")
    offsets, score = align(
        d, cams[0], axes, directed, folder=folder, teams=TEST[m], blue_count=3
    )
    xy = expand(d["xy"])
    known = np.repeat(directed[:-1], 3, axis=0)
    yaw = interpolate(axes + offsets[..., 2], directed)
    correction = expand(offsets[:, :, :2])
    visible = np.repeat(d["valid"][:-1], 3, axis=0)
    visible[:, :, 0] &= expand(score[..., None])[..., 0] > np.where(known, 0.038, 0.115)
    hubs = hub_prisms(FieldModel.load(cams[0].field_season))
    for i, j in zip(*np.nonzero(visible[:, :, 0])):
        if any(
            occluded_by_hub(cams[0].camera_center, h, xy[i, j], margin=0.05)
            for h in hubs
        ):
            visible[i, j, 0] = False
    rings = np.zeros((*visible.shape, 3, 4, 2))
    for c, cam in enumerate(cams):
        if c:
            u, v = np.repeat(d["uv"][:-1, :, c], 3, axis=0).transpose(2, 0, 1)
            clear = (
                (v > 778)
                & (v < 1040)
                & (u % 960 > 60)
                & (u % 960 < 900)
                & ((v < 961) | (u < 460) | (u > 1460))
            )
            supported = (abs(primary[:-1, :, c, 0]) >= 0.28) | (
                d["support"][:-1, :, c] == 1
            )
            visible[:, :, c] &= clear & np.repeat(supported, 3, axis=0)
        use = visible[:, :, c]
        screen = project(cam, xy[use][:, None], yaw[use]) + PANELS[c][:2]
        if c == 0:
            screen += correction[use][:, None, None]
        rings[:, :, c][use] = screen
    return {
        "teams": TEST[m],
        "visible": visible,
        "directed": known,
        "start": d["frames"][0],
        "rings": np.rint(rings * 8).astype(np.int16),
    }


def run(m):
    folder = OUT / m
    _, cams = recording(m)
    with np.load(folder / "dense.npz") as z:
        dense = {k: z[k] for k in ("bearing", "frames")}
    dense["images"] = np.load(folder / "images.npy", mmap_mode="r")
    with np.load(folder / "coarse.npz") as z:
        d = dict(z)
    if not np.array_equal(d["teams"], TEST[m]) or not np.array_equal(
        dense["frames"][::3], d["frames"][:-1]
    ):
        raise ValueError("Roster or timeline mismatch")
    models = np.load(folder / "moments.npz")
    d["images"] = np.concatenate([dense["images"][::3], dense["images"][-1:]])
    # The last 10 Hz sample closes interpolation at the buzzer.
    combined = models["combined"]
    coarse = decode(np.concatenate([combined[::3], combined[-1:]]))
    primary = np.concatenate([models["primary"], models["primary"][-1:]])
    base = baseline(m, d, {"primary": primary}, cams)
    print(m, "registered", flush=True)
    sizes = size_fit(d, base, cams[0])
    poses = build(d, base, coarse, sizes, calibrated=cams)
    old = expand(coarse[..., None])[..., 0]
    visibility = poses["visible"][:, :, 0] & poses["directed"]
    rate, weight = measure(dense, poses, expand(d["xy"]), main=cams[0], blue_count=3)
    candidate = path(combined, rate, weight)
    yaw = pick(old, candidate, rate, weight, visibility)
    refined = build(d, base, coarse, sizes, display_angles=yaw, calibrated=cams)
    if not np.array_equal(refined["visible"], poses["visible"]) or not np.array_equal(
        refined["directed"], poses["directed"]
    ):
        raise ValueError("Masks changed")
    np.savez(folder / "decoded.npz", yaw=yaw, prior=old, sizes=sizes)
    np.savez_compressed(folder / "prior.npz", **poses)
    np.savez_compressed(
        folder / "bumper-poses.npz", **refined, red=np.arange(6) >= 3, match=NAMES[m]
    )
    print(m, sizes.round(3), refined["visible"].sum((0, 1)), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    for name in sys.argv[1:] or TEST:
        run(name)
