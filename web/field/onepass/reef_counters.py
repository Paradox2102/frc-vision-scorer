"""Read the two counters of the 2025 broadcast graphics, which stand side by side in the alliance's colour.

Algae, nearer the middle: algae scored so far, net and processor together. Coral, further out: in playoffs all corals scored so
far, trough included. In qualification it shows levels finished for the ranking point instead ("2 / 3").
"""

import cv2
import numpy as np

from web.field.onepass import ball_counter as B

FASTEST = 0.5  # pieces per tick of a tenth of a second, far above what six robots and two human players manage


def find(image):
    """{side: ((x, y, w, h) of the algae bar, same of the coral bar)}: two equal bars at the same height, one icon apart."""
    out, (tall, wide) = {}, image.shape[:2]
    for side in ("red", "blue"):
        mask = cv2.morphologyEx(B.coloured(image, side), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        bars = []
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            if tall / 60 <= h <= tall / 18 and 1.8 <= w / h <= 4 and cv2.contourArea(contour) > 0.8 * w * h:
                bars.append((x, y, w, h))
        for a in bars:
            for b in bars:  # b the coral counter further out, with a slash in it
                if abs(a[1] - b[1]) > 3 or abs(a[3] - b[3]) > 3 or abs(a[2] - b[2]) > 0.2 * a[2] or not 1.1 * a[2] < abs(a[0] - b[0]) < 2.2 * a[2]:
                    continue
                if abs(a[0] + a[2] / 2 - wide / 2) > abs(b[0] + b[2] / 2 - wide / 2):
                    continue
                marks = [B.glyphs(image[y:y + h, x:x + w]) for x, y, w, h in (a, b)]
                if marks[0] and marks[1] and not any(m[2] for m in marks[0]):
                    out[side] = (a, b)
    return out


def locate(pictures, need=3):
    """{side: (algae bar, coral bar)} that ``need`` pictures agree on, or None."""
    seen = {}
    for image in pictures:
        for side, box in find(image).items():
            seen.setdefault(side, []).append(box)
    out = {}
    for side, boxes in seen.items():
        middle = np.median(np.array(boxes), axis=0)
        close = [b for b in boxes if np.abs(np.array(b) - middle).max() <= 4]
        if len(close) >= need:
            out[side] = tuple(tuple(int(v) for v in box) for box in np.median(np.array(close), axis=0))
    return out or None


def read(bar):
    """The number, or None. A coral bar with a slash counts levels, not corals: None too."""
    return None if any(m[2] for m in B.glyphs(bar)) else B.read(bar)


def settle(reads, reach=12):
    """[ticks] scored so far. A value counts once later reads confirm it, and it never goes back."""
    known = [(i, v) for i, v in enumerate(reads) if v is not None]
    out, now, last = np.zeros(len(reads), int), 0, 0
    for n, (i, v) in enumerate(known):
        after = [w for j, w in known[n + 1:n + 1 + reach]]
        if v <= now or v - now > FASTEST * (i - last) + 3 or (after and sum(v <= w <= v + 3 for w in after) < 0.6 * len(after)):
            continue
        out[i:], now, last = v, v, i
    return out
