"""Join coral and algae boxes with robot and bumper boxes into one training set for the detector.

    python -m scripts.onepass.build_pieces PIECES DETECTOR.pt OUT

PIECES comes from label_pieces. Robots and bumpers are labelled by the current detector. What either teacher only half believes
is painted grey: the student must learn neither yes nor no from it. Classes: the detector's five, then 5 coral, 6 algae.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

SURE = {"coral": 0.5, "algae": 0.5, "body": 0.45}
CLASS = {"coral": 5, "algae": 6}


def overlap(a, b):
    """[len(a), len(b)] intersection over the smaller box."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x0, y0 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x1, y1 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    size = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None) / np.maximum(1, np.minimum(size(a)[:, None], size(b)[None]))


def single(rows, most=0.75):
    """Best answers first, without a second box on the same thing."""
    rows = rows[np.argsort(-rows[:, 4])]
    keep = []
    for i in range(len(rows)):
        if not keep or overlap(rows[i:i + 1], rows[keep]).max() < most:
            keep.append(i)
    return rows[keep]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pieces", type=Path)
    p.add_argument("detector", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    from ultralytics import YOLO

    net = YOLO(str(a.detector))
    for part in ("images", "labels"):
        (a.out / part).mkdir(parents=True, exist_ok=True)
    files, tally = sorted((a.pieces / "images").glob("*.jpg")), np.zeros(8, int)
    for s in range(0, len(files), 16):
        chunk = files[s:s + 16]
        images = [cv2.imread(str(f)) for f in chunk]
        for f, image, r in zip(chunk, images, net.predict(images, imgsz=1280, conf=0.12, iou=0.6, verbose=False), strict=True):
            h, w = image.shape[:2]
            found = json.loads((a.pieces / "pieces" / f"{f.stem}.json").read_text())
            rows, doubt = [], []
            bodies = r.boxes.data.float().cpu().numpy()
            for b in bodies:
                k = int(b[5])
                if k in (1, 3, 4):  # a 2025 field has no fuel and no hub
                    (rows if b[4] >= SURE["body"] else doubt).append((k, b[:4]))
            for kind, k in CLASS.items():
                boxes = np.array(found[kind], float).reshape(-1, 5)
                if len(boxes):
                    boxes = single(boxes)
                    rows += [(k, b[:4]) for b in boxes if b[4] >= SURE[kind]]
                    doubt += [(k, b[:4]) for b in boxes if b[4] < SURE[kind]]
            good = np.array([b for _, b in rows]).reshape(-1, 4)
            for k, b in doubt:
                same = np.array([g for q, g in rows if q == k]).reshape(-1, 4)
                if (len(same) and overlap(b[None], same).max() > 0.3) or (k not in CLASS.values() and len(good) and overlap(b[None], good).max() > 0.6):
                    continue
                x0, y0, x1, y1 = np.round(b).astype(int)
                if (x1 - x0) * (y1 - y0) < 0.02 * w * h:
                    image[max(0, y0):y1, max(0, x0):x1] = 114
                    tally[7] += 1
            lines = []
            for k, b in rows:
                x0, y0, x1, y1 = np.clip(b, 0, [w, h, w, h])
                if x1 - x0 > 3 and y1 - y0 > 3:
                    lines.append(f"{k} {(x0 + x1) / 2 / w:.5f} {(y0 + y1) / 2 / h:.5f} {(x1 - x0) / w:.5f} {(y1 - y0) / h:.5f}")
                    tally[k] += 1
            cv2.imwrite(str(a.out / "images" / f.name), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            (a.out / "labels" / f"{f.stem}.txt").write_text("\n".join(lines) + "\n")
    print(len(files), "pictures", dict(zip(("fuel", "robot", "hub", "blue bumper", "red bumper", "coral", "algae", "painted grey"), tally.tolist(), strict=True)))


if __name__ == "__main__":
    main()
