"""Build a compact training archive, keeping the check images separate."""

import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np

from .curie import OTHER, ROOT, TEAM


def annotations():
    with Path(__file__).with_name("curie_views.csv").open() as src:
        for row in csv.DictReader(src):
            qm, frame, team, camera = (
                int(row[k]) for k in ("qm", "frame", "team", "camera")
            )
            angle = float(row["view_degrees"] or 0)
            yield qm, frame, TEAM.index(team), camera, np.deg2rad(angle), row["use"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--other-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    tiles, team, angle, quality, weights = [], [], [], [], []
    held = {(f, j) for q, f, j, c, a, role in annotations() if role == "check"}
    for qm in OTHER if args.other_only else (*OTHER, 8):
        data = np.load(ROOT / f"q{qm}.npz")
        x = data["images"]
        by_frame = {f: i for i, f in enumerate(data["frames"])}
        for q, f, j, c, a, role in annotations():
            if q != qm or role == "check":
                continue
            if q == 8 and (f, j) in held:
                raise ValueError("check frame leaked")
            i = by_frame[f]
            col = j if qm == 8 else 0
            if not data["valid"][i, col, c]:
                continue
            tiles.append(
                cv2.resize(x[i, col, c], (64, 64), interpolation=cv2.INTER_AREA)
            )
            team.append(j)
            angle.append(a)
            quality.append(float(role != "reject"))
            weights.append(1.0 if qm != 8 else (1.5 if role == "reject" else 3.0))
    dest = ROOT / "other" if args.other_only else ROOT
    dest.mkdir(exist_ok=True)
    np.savez_compressed(
        dest / "views.npz",
        tiles=tiles,
        team=team,
        angle=np.float32(angle),
        quality=np.float32(quality),
        weight=np.float32(weights),
    )
    print(len(tiles), sum(quality), len(held))


if __name__ == "__main__":
    main()
