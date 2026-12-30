"""Enlarge one numbered box over time, for a person naming robots. Shows pixels only, no model output.

    python -m scripts.onepass.season_look ROOT MATCH FRAME BOX OUT.jpg [--span 45] [--wide 1.6]
    python -m scripts.onepass.season_look ROOT MATCH FRAME X,Y OUT.jpg      around a point of the main picture
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path)
p.add_argument("match")
p.add_argument("frame", type=int)
p.add_argument("box")
p.add_argument("out")
p.add_argument("--span", type=int, default=45, help="Source frames before and after, 30 a second")
p.add_argument("--wide", type=float, default=1.6)
a = p.parse_args()
match = json.loads((a.root / "matches" / f"{a.match}.json").read_text())
x0, y0, w, h = (int(v) for v in json.loads((a.root / "cal" / f"{a.match}.json").read_text())["layout"]["main"]["crop"])
if "," in a.box:
    cx, cy = map(float, a.box.split(","))
    s = 75 * a.wide
else:
    b = json.loads((a.root / "boxes" / f"{a.match}.json").read_text())[str(a.frame)][int(a.box) - 1]
    cx, cy, s = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]) / 2 * a.wide
cap, tiles = cv2.VideoCapture(match["video"]), []
for d in np.linspace(-a.span, a.span, 8).round().astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, a.frame + d))
    ok, image = cap.read()
    if not ok:
        continue
    image = image[y0:y0 + h, x0:x0 + w]
    k = 440 / (2 * s)
    tile = cv2.warpAffine(image, np.float32([[k, 0, 220 - cx * k], [0, k, 220 - cy * k]]), (440, 440), flags=cv2.INTER_CUBIC)
    cv2.putText(tile, f"{d / match['fps']:+.1f}s", (8, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    tiles.append(tile)
while len(tiles) < 8:
    tiles.append(np.zeros((440, 440, 3), np.uint8))
cv2.imwrite(a.out, cv2.vconcat([cv2.hconcat(tiles[:4]), cv2.hconcat(tiles[4:])]), [cv2.IMWRITE_JPEG_QUALITY, 90])
