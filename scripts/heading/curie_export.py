"""Generate the broadcast overlay coordinates and a field-coordinate CSV."""

import csv
import os
from pathlib import Path

import numpy as np

from .curie import PANELS, ROOT, TEAM, cameras


def upsample(yaw, factor=3):
    """Draw subframes along the small arc. Don't introduce headings in gaps."""
    old = np.repeat(yaw[:-1], factor, axis=0)
    new = np.repeat(yaw[1:], factor, axis=0)
    alpha = (np.arange(len(old)) % factor / factor)[:, None]
    delta = np.angle(np.exp(1j * (new - old)))
    return old + alpha * np.nan_to_num(delta)


def export(directory):
    data = np.load(ROOT / "q8.npz")
    final = np.load(directory / "combined.npz")
    frames = data["frames"]
    yaw = final["yaw"]
    source = final["source"]
    xy = data["xy"]
    with (ROOT / "Curie-QM8-headings.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "clip_s",
                "source_frame",
                "team",
                "x_m",
                "y_m",
                "heading_ccw_deg",
                "strongest_view",
            ]
        )
        for i, f in enumerate(frames):
            for j, team in enumerate(TEAM):
                writer.writerow(
                    [
                        round((f - frames[0]) / 60, 1),
                        int(f),
                        team,
                        *xy[i, j].round(3),
                        round(np.degrees(yaw[i, j]) % 360, 1) % 360
                        if np.isfinite(yaw[i, j])
                        else "",
                        ("unknown", "main", "left", "right", "held")[source[i, j]],
                    ]
                )

    angle = upsample(yaw)
    # The 30 fps display interpolates the 10 Hz track, including through 0 degrees.
    interp = (np.arange(len(angle)) % 3 / 3)[:, None, None]
    pts = np.repeat(xy[:-1], 3, axis=0) + interp * np.repeat(
        np.diff(xy, axis=0), 3, axis=0
    )
    origins = np.concatenate([pts, np.full((*angle.shape, 1), 0.40)], axis=-1)
    a = np.nan_to_num(angle)
    tip = origins + 0.80 * np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=-1)
    layer = []
    for c, cam in enumerate(cameras()):
        uv, ok = cam.project_checked(
            np.stack([origins, tip], axis=-2).reshape(-1, 3), margin_px=None
        )
        uv = uv.reshape(*angle.shape, 2, 2)
        base = uv[..., 0, :] + PANELS[c][:2]
        vec = uv[..., 1, :] - uv[..., 0, :]
        length = np.linalg.norm(vec, axis=-1, keepdims=True)
        vec = (
            vec
            / np.maximum(1e-5, length)
            * np.clip(length, 58 if c == 0 else 36, 106 if c == 0 else 70)
        )
        mask = np.repeat(data["valid"][:-1, :, c], 3, axis=0) & ok.reshape(
            *angle.shape, 2
        ).all(-1)
        if c:
            mask &= np.repeat(final["strength"][:-1, :, c] >= 0.28, 3, axis=0)
            # Leave the broadcaster's banner and dividers clear.
            x, y = base.transpose(2, 0, 1)
            mask &= (
                (y > 778)
                & (y < 1040)
                & (x % 960 > 60)
                & (x % 960 < 900)
                & ((y < 961) | (x < 460) | (x > 1460))
            )
        layer.append(np.concatenate([base, vec, mask[..., None]], axis=-1))
    np.savez_compressed(
        ROOT / "overlay.npz",
        angle=angle.astype("f"),
        teams=TEAM,
        source=np.repeat(source[:-1], 3, axis=0),
        start=frames[0],
        markers=np.stack(layer, 2).round().astype(np.int16),
    )


if __name__ == "__main__":
    import sys

    os.umask(0o077)
    export(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent)
