"""BGR training images and image-space evaluation of keypoint checkpoints."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

from web.students.field_keypoints import DEFAULT_INPUT_HW, FieldKeypointDetector as _Detector


def letterbox_image(
    bgr: np.ndarray,
    target_hw: Tuple[int, int] = DEFAULT_INPUT_HW,
    pad_val: int = 114,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Aspect-preserving resize + center-pad to target_hw (H, W).

    Returns (padded_rgb, scale, (pad_x, pad_y)).
    To map normalized coords (xn, yn) back to original image pixels:
        u = (xn * target_w - pad_x) / scale
        v = (yn * target_h - pad_y) / scale
    """
    th, tw = int(target_hw[0]), int(target_hw[1])
    oh, ow = bgr.shape[:2]
    scale = min(tw / max(ow, 1), th / max(oh, 1))
    nw, nh = max(1, int(round(ow * scale))), max(1, int(round(oh * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    canvas = np.full((th, tw, 3), pad_val, dtype=np.uint8)
    px = (tw - nw) // 2
    py = (th - nh) // 2
    canvas[py:py + nh, px:px + nw] = rgb
    return canvas, float(scale), (int(px), int(py))


@dataclass
class KeypointPrediction:
    uv: np.ndarray            # (K, 2) pixel coordinates in original image frame
    vis_prob: np.ndarray      # (K,) sigmoid visibility probability in [0, 1]
    peak_prob: np.ndarray     # (K,) heatmap spatial peak concentration


class FieldKeypointDetector(_Detector):
    """Evaluate a checkpoint on an unprocessed BGR frame."""

    def predict(self, bgr: np.ndarray, *, tta_scale: bool = False) -> KeypointPrediction:
        th, tw = self.input_hw
        canvas, scale, (px, py) = letterbox_image(bgr, self.input_hw)
        coords_norm, vis_prob, peak_prob = self.predict_canvas(canvas)

        # Map back to original image coordinates
        u = (coords_norm[:, 0] * tw - px) / scale
        v = (coords_norm[:, 1] * th - py) / scale
        uv = np.stack([u, v], axis=-1).astype(np.float64)
        return KeypointPrediction(uv=uv, vis_prob=vis_prob.astype(np.float64), peak_prob=peak_prob.astype(np.float64))
