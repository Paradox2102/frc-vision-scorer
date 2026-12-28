"""Measure projected main-camera wireframes at visually checked turn instants."""

from pathlib import Path

import numpy as np

from .curie import ROOT, TEAM, cameras
from .decoder import error
from .refine_refs import DEST
from .turn_samples import OUT
from .wireframe_compare import measure


def turn_errors(poses, bearing, checks, *, teams=TEAM, main=None):
    if not np.array_equal(poses["teams"], teams):
        raise ValueError("Unexpected team order")
    team, _, i, relative = checks.T
    j = np.array([teams.index(n) for n in team])
    visible = poses["visible"][i, j, 0] & poses["directed"][i, j]
    rings = poses["rings"][i, j, 0, 0] / 8
    cam = cameras()[0] if main is None else main
    errors = np.full(len(i), np.nan)
    for k in np.flatnonzero(visible):
        corners = np.array([cam.image_to_field(p, z=0.21) for p in rings[k]])
        front = corners[:2].mean(0) - corners[2:].mean(0)
        truth = np.deg2rad(relative[k]) + bearing[i[k], j[k], 0]
        errors[k] = np.degrees(error(np.arctan2(front[1], front[0]), truth))
    return errors


def main():
    checks = np.loadtxt(
        Path(__file__).with_name("turn_checks.csv"),
        delimiter=",",
        skiprows=1,
        dtype=int,
    )
    data = np.load(ROOT / "q8.npz")
    bearing = np.load(OUT / "samples.npz")["bearing"]
    for folder in [DEST, OUT]:
        print(folder)
        with np.load(folder / "bumper-poses.npz") as poses:
            measure(data, poses)
            errs = turn_errors(poses, bearing, checks)
            for label, which in [
                ("development", checks[:, 1] <= 10),
                ("additional", checks[:, 1] > 10),
                ("all", checks[:, 1] > 0),
            ]:
                e = errs[which]
                print(
                    label,
                    len(e),
                    np.isfinite(e).sum(),
                    "mean and median",
                    np.round([np.nanmean(e), np.nanmedian(e)], 2),
                    "within 15",
                    (e < 15).sum(),
                    "wrong sides",
                    (e >= 45).sum(),
                )
            print(
                "Turn mean errors",
                [
                    round(float(np.nanmean(errs[checks[:, 1] == k])), 1)
                    for k in np.unique(checks[:, 1])
                ],
            )


if __name__ == "__main__":
    main()
