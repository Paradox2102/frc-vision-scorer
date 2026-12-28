"""Prepare one aligned set of bumper poses for both full Curie QM8 renders."""

import os

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from web.field.field_model import FieldModel
from web.field.occlusion import hub_prisms, occluded_by_hub

from .bumper_style import project, registration
from .curie import PANELS, ROOT, TEAM, cameras
from .curie_track import corner_support


def complete_axes(yaw, fourth):
    """Only a square axis, never an invented front, in intervals without a heading."""
    angles = yaw.copy()
    available = np.isfinite(yaw)
    measured = ~available & (np.abs(fourth) > 0.30)
    angles[measured] = np.angle(fourth[measured]) / 4
    for j in range(angles.shape[1]):
        valid = np.isfinite(angles[:, j])
        if not valid.any():
            continue
        axis = np.unwrap(4 * angles[valid, j]) / 4
        angles[~valid, j] = np.interp(
            np.flatnonzero(~valid), np.flatnonzero(valid), axis
        )
    return angles


def interpolate(angles, directed):
    # When the direction disappears or returns, the same square can be
    # represented by four angles. Never animate a spurious quarter turn.
    order = np.where(directed[:-1] & directed[1:], 1, 4)
    step = np.angle(np.exp(1j * order * np.diff(angles, axis=0))) / order
    subframes = angles[:-1, None] + np.arange(3)[None, :, None] * step[:, None] / 3
    return subframes.reshape(-1, angles.shape[1])


def align(data, cal, yaw, directed, *, folder=ROOT, teams=TEAM, blue_count=2):
    """Match the projected near edges to red or blue fabric in a normalized crop."""
    frames, xy, valid = data["frames"], data["xy"], data["valid"]
    uv, scale = data["uv"][:, :, 0], data["scale"][:, :, 0]
    errors = np.zeros((*yaw.shape, 3))
    scores = np.zeros(yaw.shape)
    cap = cv2.VideoCapture(str(folder / "game.mp4"))
    cap.set(1, int(frames[0]))
    if not cap.isOpened() or abs(cap.get(5) - 60) > 0.01:
        raise ValueError("Expected the muted 60 fps broadcast")
    for i, f in enumerate(frames):
        if i:
            for _ in range(f - frames[i - 1] - 1):
                cap.grab()
        ok, img = cap.read()
        if not ok:
            raise ValueError(f"Missing frame {f}")
        for j, t in enumerate(teams):
            if not valid[i, j, 0] or not np.isfinite(yaw[i, j]):
                continue
            ratio = 145 / scale[i, j]
            origin = uv[i, j] * ratio - [156, 107]
            matrix = np.array([[ratio, 0, -origin[0]], [0, 2 * ratio, -origin[1]]])
            tile = cv2.warpAffine(img[:703:2], matrix, (312, 214))
            rings = project(
                cal, xy[i, j], yaw[i, j] + np.deg2rad(np.arange(-30, 31, 3))
            )
            shift, score = registration(
                tile,
                rings * ratio - origin,
                j >= blue_count,
                open_intake=(t == 6497 and directed[i, j]),
                with_quality=True,
            )
            errors[i, j, :2] = shift[:2] / ratio
            errors[i, j, 2] = np.deg2rad(shift[2] * 3)
            scores[i, j] = score
    cap.release()
    # Prevent isolated false matches from dragging a marker across the field.
    weight = np.clip(scores / 0.30, 0, 1)
    offsets = gaussian_filter1d(errors * weight[..., None], 0.84, axis=0)
    return offsets, gaussian_filter1d(scores, 0.8, axis=0)


def expand(x):
    return (
        np.repeat(x[:-1], 3, axis=0)
        + np.repeat(np.diff(x, axis=0), 3, axis=0)
        * (np.arange((len(x) - 1) * 3) % 3 / 3)[:, None, None]
    )


def camera_visibility(data, original, cameras_by_view, axes, directed, rings, visible):
    """Hide main-view boxes behind hubs and recover numbered corner detections."""
    main = cameras_by_view[0]
    xy = expand(data["xy"])
    hubs = hub_prisms(FieldModel.load(main.field_season))
    for i, j in zip(*np.where(visible[:, :, 0])):
        if any(
            occluded_by_hub(main.camera_center, h, xy[i, j], margin=0.05) for h in hubs
        ):
            visible[i, j, 0] = False
    # A reliable team read can locate the bumper even when the heading is blank.
    identified = (corner_support(data) == 1) & data["valid"]
    fallback = interpolate(axes, directed)
    for c in (1, 2):
        u, v = original["markers"][:, :, c, :2].transpose(2, 0, 1)
        clear = (
            (v > 778)
            & (v < 1040)
            & (u % 960 > 60)
            & (u % 960 < 900)
            & ((v < 961) | (u < 460) | (u > 1460))
        )
        use = np.repeat(identified[:-1, :, c], 3, axis=0) & clear & ~visible[:, :, c]
        if use.any():
            rings[:, :, c][use] = (
                project(cameras_by_view[c], xy[use][:, None], fallback[use])
                + PANELS[c][:2]
            )
            visible[:, :, c] |= use


def main():
    os.umask(0o077)
    cv2.setNumThreads(1)
    data = np.load(ROOT / "q8.npz")
    orig = np.load(ROOT / "overlay.npz")
    result = np.load(ROOT.parent / "combined.npz")
    cameras_by_view = cameras()
    yaw = result["yaw"]
    directed = np.isfinite(yaw)
    fourth = np.load(ROOT.parent / "estimates.npz")["moments"][:, :, 0, 2]
    axes = complete_axes(yaw, fourth)
    offsets, score = align(data, cameras_by_view[0], axes, directed)

    xy = expand(data["xy"])
    angle = interpolate(axes + offsets[..., 2], directed)
    # Smooth the projected axes without letting unknown frames vote on the front.
    axis_correction = gaussian_filter1d(
        np.unwrap(4 * angle, axis=0), 1.35, axis=0
    ) - np.unwrap(4 * angle, axis=0)
    angle += axis_correction / 4
    correction = expand(offsets[:, :, :2])
    known = np.repeat(directed[:-1], 3, axis=0)
    visible = orig["markers"][..., 4].astype(bool)
    if not np.array_equal(known, orig["source"] > 0) or not np.array_equal(
        orig["teams"], TEAM
    ):
        raise ValueError("Mismatch between replay and track")
    # Main-view geometry can land on a hub when only a corner sees this robot.
    confidence = expand(score[..., None])[..., 0]
    visible[:, :, 0] &= confidence > np.where(known, 0.038, 0.115)
    rings = np.zeros((*visible.shape, 3, 4, 2), np.float32)
    for c, cal in enumerate(cameras_by_view):
        use = visible[:, :, c]
        screen = project(cal, xy[use][:, None], angle[use]) + PANELS[c][:2]
        if c == 0:
            screen += correction[use][:, None, None]
        rings[:, :, c][use] = screen
    camera_visibility(data, orig, cameras_by_view, axes, directed, rings, visible)
    if not np.isfinite(rings).all():
        raise ValueError("Failed camera projection")
    print("Number of overlay frames per robot and panel", visible.sum(0))
    print(
        "Main frames in which the front is unknown", (visible[:, :, 0] & ~known).sum(0)
    )
    np.savez_compressed(
        ROOT / "bumper-poses.npz",
        start=orig["start"],
        teams=TEAM,
        rings=np.rint(rings * 8).astype(np.int16),
        directed=known,
        visible=visible,
    )


if __name__ == "__main__":
    main()
