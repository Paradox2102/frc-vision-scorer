"""Read the ball counter of the 2026 broadcast graphics: how many balls each alliance has scored so far.

The total score also holds fouls and climbs. This counter holds balls only. It sits beside a white square with six balls
stacked in the alliance's colour, anywhere in the picture and on either side. In qualification a slash and the next
ranking point threshold follow ("19 / 100"), in playoffs nothing does. Only the number before the slash counts.
"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

DIGITS = Path(__file__).with_name("counter_digits.png")  # one row per example, first pixel its digit
GLYPH = (16, 24)  # width, height
SURE = 0.8  # how alike a glyph must be to its example


@lru_cache(maxsize=1)
def pyramid(size=36):
    """1, 2 and 3 balls, bright on dark."""
    out = np.zeros((size, size), np.float32)
    y, x = np.mgrid[:size, :size] / size + 0.5 / size
    for row in range(3):
        for i in range(row + 1):
            out += np.clip((0.1 - np.hypot(x - (0.49 + (i - row / 2) * 0.272), y - (0.235 + row * 0.235))) * size + 0.5, 0, 1).astype(np.float32)
    return cv2.GaussianBlur(np.minimum(out, 1), (0, 0), 0.8)


def coloured(image, side):
    """Mask of the bright alliance colour of the graphics."""
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    hue = (h >= 98) & (h <= 114) if side == "blue" else (h <= 6) | (h >= 172)
    return (hue & (s > 150) & (v > (140 if side == "blue" else 185))).astype(np.uint8)


def alike(tile):
    """How much a square looks like the icon, 1 at best, allowing a pixel or two of drift."""
    return float(cv2.matchTemplate(cv2.copyMakeBorder(tile, 2, 2, 2, 2, cv2.BORDER_REPLICATE), pyramid(), cv2.TM_CCOEFF_NORMED).max())


def find(image):
    """{side: (x, y, w, h) of the number's bar} in one picture. Sides without a counter are missing."""
    out, tall = {}, image.shape[0]
    for side in ("red", "blue"):
        mask = coloured(image, side)
        best = 0.7  # the bar is solid around its white number, so its outline is a clean rectangle
        for contour in cv2.findContours(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            if not (tall / 60 <= h <= tall / 9 and 1.8 <= w / h <= 7 and cv2.contourArea(contour) > 0.8 * w * h):
                continue
            for left in (x - h, x + w):
                if left < 0 or left + h > image.shape[1]:
                    continue
                tile = image[y:y + h, left:left + h]
                vivid = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32)
                if (vivid < 90).mean() < 0.35:
                    continue
                score = alike(cv2.resize(vivid, (36, 36), interpolation=cv2.INTER_AREA))  # small icons lose their colour, never their pattern
                if score > best:
                    best, out[side] = score, (x, y, w, h)
    return out


def locate(pictures, need=3):
    """{side: bar} that most of the pictures agree on, or None if either side has none."""
    seen = {"red": [], "blue": []}
    for image in pictures:
        for side, box in find(image).items():
            seen[side].append(box)
    out = {}
    for side, boxes in seen.items():
        if len(boxes) < need:
            return None
        near = [sum(max(abs(a - b) for a, b in zip(p, q, strict=True)) <= 4 for q in boxes) for p in boxes]
        if max(near) < need:
            return None
        out[side] = boxes[int(np.argmax(near))]
    return out


def slanted(mark):
    """A slash in any font: a stroke of even width whose middle drifts steadily to the left on the way down."""
    rows = np.flatnonzero(mark.any(1))[1:-1]
    if len(rows) < 8:
        return False
    wide = mark[rows].sum(1)
    middle = (mark[rows] * np.arange(mark.shape[1])).sum(1) / wide
    drift = np.polyfit(rows, middle, 1)[0]
    return bool(wide.std() < 0.35 * wide.mean() and -0.8 < drift < -0.12 and np.corrcoef(rows, middle)[0, 1] < -0.95)


def glyphs(bar):
    """[(picture, x, slash?)] of the white marks on the bar, left to right."""
    scale = 48 / bar.shape[0]
    big = cv2.resize(bar, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    light = big.min(axis=2)  # white has no weak channel, the alliance colours do
    ink = (light > max(110, 0.55 * float(np.percentile(light, 99.5)))).astype(np.uint8)
    count, names, stats, _ = cv2.connectedComponentsWithStats(ink)
    out = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if h < 13 or h > 40 or area < 25 or w > 34:
            continue
        out.append((cv2.resize(light[y:y + h, x:x + w], GLYPH, interpolation=cv2.INTER_AREA), int(x), slanted(names[y:y + h, x:x + w] == i), w / h))
    return sorted(out, key=lambda g: g[1])


@lru_cache(maxsize=1)
def examples():
    rows = cv2.imread(str(DIGITS), cv2.IMREAD_GRAYSCALE)
    x = rows[:, 1:].astype(np.float32)
    x -= x.mean(1, keepdims=True)
    return rows[:, 0].astype(int), x / np.linalg.norm(x, axis=1, keepdims=True)


def read(bar):
    """The number before the slash, or None when any digit is unclear."""
    marks = glyphs(bar)
    cut = next((i for i, m in enumerate(marks) if m[2]), len(marks))
    marks = marks[:cut]
    if not 1 <= len(marks) <= 4:
        return None
    names, known = examples()
    x = np.stack([m[0].astype(np.float32).ravel() for m in marks])
    x -= x.mean(1, keepdims=True)
    fit = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6) @ known.T
    if fit.max(1).min() < SURE:
        return None
    return int("".join(str(names[i]) for i in fit.argmax(1)))


def settle(reads, reach=12, fastest=6.0):
    """[ticks] balls so far from raw reads (None where unread). A value counts once a later read confirms it: the counter
    never goes back and never leaps."""
    known = [(i, v) for i, v in enumerate(reads) if v is not None]
    out, now, last = np.zeros(len(reads), int), 0, 0
    for n, (i, v) in enumerate(known):
        after = [w for j, w in known[n + 1:n + 1 + reach] if j - i <= reach]
        if v < now or v - now > fastest * (i - last) + 15:
            continue
        if after and sum(v <= w <= v + fastest * reach for w in after) < 0.6 * len(after):
            continue
        out[i:], now, last = v, v, i
    return out


def search(video, samples=14):
    """``locate`` on moments spread over a recording."""
    from web.field.camera_orientation import open_capture

    cap, pictures = open_capture(video), []
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for share in np.linspace(0.12, 0.85, samples):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(share * count))
        ok, image = cap.read()
        if ok:
            pictures.append(image)
    cap.release()
    return locate(pictures)
