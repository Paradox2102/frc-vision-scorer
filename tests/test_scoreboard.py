"""Broadcast graphics only. No video, models or Tesseract required."""
import cv2
import numpy as np
import pytest

from web.scoreboard import detect_regions, score_digits


RED = (25, 20, 225)
BLUE = (174, 98, 5)
WHITE = (255, 255, 255)
BLACK = (20, 20, 20)


def _scene():
    frame = np.full((540, 960, 3), 80, np.uint8)
    # Sponsor square plus a live caption, with plausible scores and a clock.
    frame[275:465, 352:608] = WHITE
    cv2.putText(frame, "2026", (389, 360), 0, 1.5, BLACK, 3)
    frame[204:250, 70:890] = BLACK
    cv2.putText(frame, "42 - 108   1:35 left", (200, 238), 0, 1, WHITE, 2)
    return frame


def _bar(frame, x, y, *, tall=False, reverse=False):
    """Place a synthetic strip with a clock beginning at x."""
    width, height = (112, 90) if tall else (60, 34)
    left, right = (RED, BLUE) if reverse else (BLUE, RED)
    frame[y:y+height, x-width:x] = left
    frame[y:y+height, x+width:x+2*width] = right
    frame[y:y+height, x:x+width] = WHITE
    if tall:
        cv2.putText(frame, "3 / 6", (x+10, y+21), 0, .55, BLACK, 1)
    else:
        # A bright surface touching the clock must not enlarge its box.
        frame[y+height:y+height+20, x-20:x+2*width] = WHITE
    baseline = y + (width * 7 // 10 if tall else width * 2 // 5)
    for offset, text, color in [(-1, "14", WHITE), (0, "1:24", BLACK), (1, "73", WHITE)]:
        size = width / 82
        length = cv2.getTextSize(text, 0, size, 1)[0][0]
        origin = (x + offset * width + (width - length) // 2, baseline)
        cv2.putText(frame, text, origin, 0, size, color, 1, cv2.LINE_AA)
    return frame


@pytest.mark.parametrize("tall,reverse,x,y", [
    (True, True, 424, 450), (True, False, 332, 32),
    (False, False, 450, 30), (False, True, 649, 310),
])
@pytest.mark.parametrize("scale", [1, 2])
def test_moves_with_graphic_and_uses_panel_colors(tall, reverse, x, y, scale):
    frame = _bar(_scene(), x, y, tall=tall, reverse=reverse)
    frame = cv2.resize(frame, None, fx=scale, fy=scale)
    boxes = detect_regions(frame)
    assert set(boxes) == {"match_clock", "red_center", "blue_center"}
    assert (boxes["red_center"][0] < boxes["blue_center"][0]) == reverse
    cx, cy, cw, ch = boxes["match_clock"]
    assert abs((cx + cw/2) / scale - (x + (56 if tall else 30))) < 3
    assert abs((cy + ch/2) / scale - (y + (63 if tall else 17))) < 4
    for side in ("red", "blue"):
        sx, sy, sw, sh = boxes[side + "_center"]
        assert sx + sw <= cx or cx + cw <= sx


def test_ignore_captions_sponsor_and_ambiguous_double_feed():
    assert detect_regions(_scene()) == {}
    frame = _bar(_scene(), 450, 30)
    frame[30:64, 450:510] = WHITE  # red/white/blue ad, no clock
    assert detect_regions(frame) == {}
    _bar(frame, 450, 30)
    _bar(frame, 424, 450, tall=True)
    assert detect_regions(frame) == {}


def test_covered_digit_is_missing_and_consecutive_frames_are_independent():
    roi = np.full((68, 118, 3), RED, np.uint8)
    cv2.putText(roi, "14", (24, 52), 0, 1.65, WHITE, 5)
    before = score_digits(roi, "red")
    assert before is not None and before[1] == 2
    caption = roi.copy()
    caption[32:] = BLACK
    cv2.putText(caption, "108", (28, 58), 0, 1, WHITE, 2)
    assert score_digits(caption, "red") is None
    assert score_digits(roi, "red")[1] == 2
