"""Locate live FIRST score graphics independently of the camera crops.

No temporal state. A cut, a layout change and out-of-order clock scan
workers all need the same answer for a given frame.
"""
from __future__ import annotations

import cv2
import numpy as np

Rect = tuple[int, int, int, int]


def _edges(white: np.ndarray, colour: np.ndarray, *, left: bool):
    """Long, straight transitions between a coloured panel and the clock."""
    gap = 3
    mask = np.zeros_like(white)
    if left:
        mask[:, gap:] = white[:, gap:] & colour[:, :-gap]
    else:
        mask[:, :-gap] = white[:, :-gap] & colour[:, gap:]
    kernel = np.ones((max(6, white.shape[1] // 60), 1), np.uint8)
    lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    edges = []
    for contour in cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if w <= 2 * gap:
            edges.append((x if left else x + w, y, y + h))
    return edges


def _clock_visible(roi: np.ndarray) -> bool:
    """Require three dark digits with two smaller colon dots in between.

    A sponsor can also put a white tile between red and blue backgrounds.
    Do this check on the original pixels so a small colon survives.
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    ink = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)[1]
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    height, width = ink.shape
    digits = stats[stats[:, cv2.CC_STAT_HEIGHT] >= .38 * height]
    if len(digits) != 3:
        return False
    dots = [y + h / 2 for x, y, w, h, _ in stats
            if .23 * width < x + w / 2 < .51 * width and .05 * height <= h <= .26 * height]
    return len(dots) >= 2 and max(dots) - min(dots) > .15 * height


def _boxes(x, top, clock_width, tall, scale, names) -> dict[str, Rect]:
    # Compact strips put the shift counter below the coloured band. Tall
    # strips put it above the clock inside that band. Sizes in clock widths.
    y0 = round((top + (.34 if tall else .02) * clock_width) / scale)
    y1 = round((top + (.79 if tall else .54) * clock_width) / scale)
    # Leave a gutter. Even a sliver of clock can read as a leading "1".
    step = 1.03 if tall else 1.
    boxes = {}
    for key, offset in (("match_clock", 0), (names[0] + "_center", -step),
                        (names[1] + "_center", step)):
        x0 = round((x + (.03 + offset) * clock_width) / scale)
        boxes[key] = (x0, y0, round(.94 * clock_width / scale), y1 - y0)
    return boxes


def detect_regions(frame: np.ndarray) -> dict[str, Rect]:
    """Find a light clock between opposing score panels anywhere in a frame."""
    if frame is None or frame.size == 0:
        return {}
    h, w = frame.shape[:2]
    if w < 160 or h < 90:
        return {}
    scale = min(1.0, 960 / w)
    image = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 165), (180, 64, 255))
    red = cv2.inRange(hsv, (0, 110, 140), (12, 255, 255)) | cv2.inRange(
        hsv, (168, 110, 140), (180, 255, 255))
    blue = cv2.inRange(hsv, (94, 110, 125), (126, 255, 255))
    width = image.shape[1]
    candidate = {}
    for first, second, names in ((red, blue, ('red', 'blue')), (blue, red, ('blue', 'red'))):
        right = _edges(white, second, left=False)
        for x, y, end in _edges(white, first, left=True):
            for x2, y2, end2 in right:
                span = x2 - x
                if not .037 * width <= span <= .18 * width or x < span or x2 + span > width:
                    continue
                top, bottom = max(y, y2), min(end, end2)
                ratio = (bottom - top) / span
                if not .45 <= ratio <= .92:
                    continue
                if (white[top:bottom, x:x2].mean() < 150 or
                        first[top:bottom, x-span:x].mean() < 120 or
                        second[top:bottom, x2:x2+span].mean() < 120):
                    continue
                boxes = _boxes(x, top, span, ratio > .68, scale, names)
                cx, cy, cw, ch = boxes["match_clock"]
                if cy + ch > h or not _clock_visible(frame[cy:cy+ch, cx:cx+cw]):
                    continue
                if candidate:
                    return {}  # ambiguous, e.g. a replay beside a live feed
                candidate = boxes
    return candidate


def score_digits(roi: np.ndarray, alliance: str) -> tuple[np.ndarray, int] | None:
    """Extract one centered row of white digits. Reject covered panels.

    White ink is bright in the channel opposite the panel colour. Normalise
    to the same glyph size for both layouts before asking OCR for a raw line.
    """
    height, width = roi.shape[:2]
    if (roi.max(axis=2) < 115).mean() > .05:
        return None  # black caption band or a cut away from the graphic
    channel = roi[:, :, 2 if alliance == "blue" else 0]
    mask = cv2.threshold(channel, 130, 255, cv2.THRESH_BINARY)[1]
    components = cv2.connectedComponentsWithStats(mask)[2][1:]
    digits = components[components[:, cv2.CC_STAT_HEIGHT] >= .40 * height]
    if not 1 <= len(digits) <= 3:
        return None
    x, y, w, h = cv2.boundingRect(mask)
    if (h > .86 * height or abs(x + w / 2 - width / 2) > .1 * width
            or abs(y + h / 2 - height / 2) > .1 * height):
        return None
    glyphs = cv2.resize(255 - mask[y:y+h, x:x+w], None, fx=58/h, fy=58/h,
                        interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(glyphs, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255), len(digits)
