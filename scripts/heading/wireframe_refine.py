"""Reprocess the original QM8 wireframes without replacing the baseline poses or video."""

import os

import numpy as np
from scipy.ndimage import gaussian_filter1d

from web.field.field_model import FieldModel
from web.field.occlusion import hub_prisms, occluded_by_hub

from .bumper_style import project
from .bumper_track import expand
from .curie import PANELS, ROOT, TEAM, cameras
from .curie_track import corner_support
from .decoder import error
from .refine_refs import DEST


def fuse(predictions, support):
    # Circular moments in the common field frame. Weight by directed evidence.
    views = np.mean(predictions, axis=0) * support[..., None]
    strength = np.abs(views[..., 0])
    w = np.where(strength >= 0.17, strength, 0.0)
    return (views * w[..., None]).sum(2) / np.maximum(0.001, w.sum(2)[..., None])


def decode(moments):
    """Most likely trajectory at 10 Hz, with a turn penalty across the 0/360 seam."""
    grid = np.arange(72) * np.pi / 36
    cost = 0.5 * (error(grid[:, None], grid) / np.deg2rad(18)) ** 2
    basis = np.exp(-1j * np.outer([1, 2, 4], grid))
    obs = moments / np.maximum(1, np.abs(moments))
    evidence = ((obs * [2.0, 1.5, 4.0]) @ basis).real
    previous = np.zeros(evidence.shape, dtype=np.uint8)
    best = evidence[0]
    for i in range(1, len(evidence)):
        transitions = best[:, :, None] - cost[None, :, :]
        previous[i] = transitions.argmax(axis=1)
        best = transitions.max(axis=1) + evidence[i]
    path = np.zeros(evidence.shape[:2], int)
    path[-1] = best.argmax(-1)
    for i in range(len(path) - 2, -1, -1):
        path[i] = previous[i + 1, np.arange(path.shape[1]), path[i + 1]]
    return gaussian_filter1d(np.unwrap(grid[path], axis=0), 0.75, axis=0)


def gaps(mask):
    """Exclusive end indices of internal gaps, never extrapolate at either end."""
    change = np.diff(mask.astype(np.int8))
    for start in np.flatnonzero(change == -1) + 1:
        end = np.flatnonzero(change[start:] == 1)
        if len(end):
            yield start, start + end[0] + 1


def bridge(mask, points, yaw, blocked, max_frames=6):
    """Interpolate up to 200 ms given short, consistent flanking track segments."""
    result = mask.copy()
    for i, k in gaps(mask):
        if k - i > max_frames or blocked[i:k].any():
            continue
        if (
            i < 3
            or k + 3 > len(mask)
            or not mask[i - 3 : i].all()
            or not mask[k : k + 3].all()
        ):
            continue
        if np.linalg.norm(points[i - 1] - points[k]) > 0.15 + 6.0 * (k - i + 1) / 30:
            continue
        if error(yaw[i - 1], yaw[k]) > np.deg2rad(45):
            continue
        result[i:k] = True
    return result


def inputs(data):
    preds = []
    for folder in [ROOT.parent, DEST]:
        net = np.load(folder / "estimates.npz")
        preds.append(net["moments"] * net["quality"][..., None])
    preds.append(np.load(DEST / "matches.npz")["moments"])
    return preds, corner_support(data)


def build(data, base, angles, sizes, *, display_angles=None, calibrated=None):
    main, left, right = cameras() if calibrated is None else calibrated
    xy = expand(data["xy"])
    a = expand(angles[..., None])[..., 0]
    directed = base["directed"].copy()
    visible = base["visible"].copy()
    original = visible.copy()
    hubs = hub_prisms(FieldModel.load(main.field_season))
    for j in range(len(base["teams"])):
        blocked = np.zeros(len(a), bool)
        for i, k in gaps(visible[:, j, 0]):
            if k - i <= 6:
                for t in range(i, k):
                    blocked[t] = any(
                        occluded_by_hub(main.camera_center, h, xy[t, j], margin=0.05)
                        for h in hubs
                    )
        for c in range(3):
            forbidden = blocked if c == 0 else np.zeros(len(a), bool)
            visible[:, j, c] = bridge(visible[:, j, c], xy[:, j], a[:, j], forbidden)
        directed[:, j] = bridge(
            directed[:, j], xy[:, j], a[:, j], ~visible[:, j].any(1)
        )
    # Freeze the masks when comparing alternative 30 Hz turns.
    if display_angles is not None:
        if display_angles.shape != a.shape or not np.isfinite(display_angles).all():
            raise ValueError("Expected one angle per robot and output frame")
        a = display_angles
    # Retain the first render's fabric alignment in the main view. Avoid
    # pumping the apparent size when color or a corner is temporarily hidden.
    uv, _ = main.project_checked(
        np.c_[xy.reshape(-1, 2), np.full(xy.size // 2, 0.13)], margin_px=None
    )
    old = base["rings"].astype(float) / 8
    offset = old[:, :, 0, 1].mean(axis=2) - uv.reshape(xy.shape)
    registered = original[:, :, 0].astype(float)
    w = gaussian_filter1d(registered, 1.6, axis=0)
    offset = gaussian_filter1d(
        offset * registered[..., None], 1.6, axis=0
    ) / np.maximum(0.03, w[..., None])
    rings = np.zeros_like(old)
    for c, cam in enumerate((main, left, right)):
        use = visible[:, :, c]
        _, j = np.nonzero(use)
        l, b = sizes[j].T
        # Without a decided front, avoid swapping unequal dimensions.
        l, b = (
            np.where(directed[use], l, (l + b) / 2),
            np.where(directed[use], b, (l + b) / 2),
        )
        screen = project(cam, xy[use][:, None], a[use], b, length=l) + PANELS[c][:2]
        if c == 0:
            screen += offset[use][:, None, None]
        rings[:, :, c][use] = screen
    if not np.isfinite(rings).all() or np.max(np.abs(rings)) >= 4096:
        raise ValueError("Bumper projection exceeds the stored coordinate range")
    return {
        "teams": base["teams"],
        "start": base["start"],
        "rings": np.rint(rings * 8).astype(np.int16),
        "directed": directed,
        "visible": visible,
    }


def main():
    os.umask(0o077)
    data = np.load(ROOT / "q8.npz")
    old = np.load(ROOT / "bumper-poses.npz")
    with np.load(DEST / "dimensions.npz") as fitted:
        if not np.array_equal(fitted["teams"], TEAM) or not np.array_equal(
            old["teams"], TEAM
        ):
            raise ValueError("Mismatched bumper team order")
        sizes = fitted["sizes"]
    models, support = inputs(data)
    combined = fuse(models, support)
    angles = decode(combined)
    np.savez(DEST / "decoded.npz", angles=angles, combined=combined)
    refined = build(data, old, angles, sizes)
    print("Estimated lengths / widths (m)", sizes.round(3))
    print(
        "Additional panels per team", refined["visible"].sum(0) - old["visible"].sum(0)
    )
    np.savez_compressed(DEST / "bumper-poses.npz", **refined)


if __name__ == "__main__":
    main()
