"""Clean machine labels from label_frames before training. Edits the folder in place.

    python -m scripts.onepass.tidy_labels FOLDER

Drops pictures where a grey patch hides part of a labelled robot, merges two robot boxes that share one bumper, and
removes tiny bumpers that belong to no robot.
"""

import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROBOT, CLOTH = 1, (3, 4)


def inside(a, b):
    """Share of box a that lies in box b."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h) / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def tidy(path):
    picture = path.parent.parent / "images" / f"{path.stem}.jpg"
    image = cv2.imread(str(picture))
    h, w = image.shape[:2]
    rows = []
    for line in path.read_text().splitlines():
        k, x, y, a, b = line.split()
        x, y, a, b = float(x) * w, float(y) * h, float(a) * w, float(b) * h
        rows.append((int(k), (x - a / 2, y - b / 2, x + a / 2, y + b / 2)))
    robots = [b for k, b in rows if k == ROBOT]
    bumpers = [b for k, b in rows if k in CLOTH]
    grey = (np.abs(image.astype(np.int16) - 114).max(axis=2) <= 3).astype(np.uint8)
    grey = cv2.morphologyEx(grey, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    for b in robots + bumpers:
        part = grey[int(b[1]):int(b[3]) + 1, int(b[0]):int(b[2]) + 1]
        if part.size and part.mean() > 0.08:
            picture.unlink()
            path.unlink()
            return "dropped picture"

    def owner(robot):
        fits = [(inside(c, robot) * (c[2] - c[0]), i) for i, c in enumerate(bumpers) if inside(c, robot) > 0.6]
        return max(fits)[1] if fits else None

    gone = set()
    for i, a in enumerate(robots):
        for j, b in enumerate(robots):
            if i != j and not {i, j} & gone and inside(a, b) > 0.8 and owner(a) == owner(b):
                # Keep the box whose width fits the shared bumper. Without one, keep the larger.
                c = owner(a)
                width = bumpers[c][2] - bumpers[c][0] if c is not None else 1e9
                gone.add(max((i, j), key=lambda q: abs(robots[q][2] - robots[q][0] - width)))
    keep = [(ROBOT, b) for i, b in enumerate(robots) if i not in gone]
    lost = 0
    for k, b in rows:
        if k == ROBOT:
            continue
        if k in CLOTH and b[2] - b[0] < 45 and not any(inside(b, r) > 0.3 for r in robots):
            lost += 1
            continue
        keep.append((k, b))
    if gone or lost:
        path.write_text("\n".join(f"{k} {(b[0] + b[2]) / 2 / w:.5f} {(b[1] + b[3]) / 2 / h:.5f} {(b[2] - b[0]) / w:.5f} {(b[3] - b[1]) / h:.5f}"
                                  for k, b in keep))
        return "merged boxes" if gone else "removed loose bumper"
    return "unchanged"


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        print(dict(Counter(pool.map(tidy, sorted((Path(sys.argv[1]) / "labels").glob("*.txt")), chunksize=64))))
