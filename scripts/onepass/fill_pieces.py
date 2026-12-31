"""Add coral and algae boxes to pictures whose robots and bumpers are already labelled.

    python -m scripts.onepass.fill_pieces LABELLED PIECES_DETECTOR.pt OUT --events 2025bcvi 2025cafr 2025gal

The older 2025 pictures carry strong robot labels from three large models but say nothing about coral and algae, so on their own they
teach that both are background. A sure answer becomes a label, a half-sure one is painted grey.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from scripts.onepass.build_pieces import overlap

SURE, MAYBE = 0.5, 0.15


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("labelled", type=Path)
    p.add_argument("detector", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--events", nargs="+", required=True)
    a = p.parse_args()
    from ultralytics import YOLO

    net = YOLO(str(a.detector))
    for part in ("images", "labels"):
        (a.out / part).mkdir(parents=True, exist_ok=True)
    files, tally = [f for f in sorted((a.labelled / "images").iterdir()) if any(e + "_" in f.name for e in a.events)], np.zeros(3, int)
    for s in range(0, len(files), 16):
        images = [cv2.imread(str(f)) for f in files[s:s + 16]]
        for f, image, r in zip(files[s:s + 16], images, net.predict(images, imgsz=960, conf=MAYBE, half=True, device=0, verbose=False), strict=True):
            h, w = image.shape[:2]
            rows = r.boxes.data.float().cpu().numpy()
            rows = rows[rows[:, 5] >= 5]
            sure, lines = rows[rows[:, 4] >= SURE], (a.labelled / "labels" / f"{f.stem}.txt").read_text().split("\n")
            for b in rows[rows[:, 4] < SURE]:
                if overlap(b[None, :4], sure[sure[:, 5] == b[5]][:, :4]).max(initial=0) > 0.3:
                    continue
                x0, y0, x1, y1 = np.round(b[:4]).astype(int)
                if (x1 - x0) * (y1 - y0) < 0.02 * w * h:
                    image[max(0, y0):y1, max(0, x0):x1] = 114
                    tally[2] += 1
            for x0, y0, x1, y1, _, k in sure:
                lines.append(f"{int(k)} {(x0 + x1) / 2 / w:.5f} {(y0 + y1) / 2 / h:.5f} {(x1 - x0) / w:.5f} {(y1 - y0) / h:.5f}")
                tally[int(k) - 5] += 1
            cv2.imwrite(str(a.out / "images" / f"{f.stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            (a.out / "labels" / f"{f.stem}.txt").write_text("\n".join(x for x in lines if x.strip()) + "\n")
    print(len(files), "pictures", dict(zip(("coral", "algae", "painted grey"), tally.tolist(), strict=True)))


if __name__ == "__main__":
    main()
