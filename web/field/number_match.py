"""Bumper number box-to-robot mask matching.

Uses Intersection-over-Smaller (IoS) to associate detected number bounding boxes
with robot masks.
"""
from __future__ import annotations

import numpy as np
import supervision as sv

from web import native


def match_numbers_to_robots(
    frame: np.ndarray,
    number_boxes: np.ndarray | list,
    robot_masks: dict[int, np.ndarray],
) -> dict[int, np.ndarray]:
    """Match bumper number bounding boxes to robot masks using IoS.

    Args:
        frame: The camera image frame (numpy array).
        number_boxes: A 2D numpy array or list of shape (N, 4) containing number bounding boxes
            in [x1, y1, x2, y2] format.
        robot_masks: A dict mapping robot track ID to its 2D boolean mask.

    Returns:
        A dict mapping robot track ID to the crop of the matched number box.
    """
    if len(number_boxes) == 0 or len(robot_masks) == 0:
        return {}

    boxes_arr = np.asarray(number_boxes, dtype=np.float32)
    
    # Get mask resolution from one of the robot masks
    height, width = next(iter(robot_masks.values())).shape
    resolution_wh = (width, height)

    # Rasterize number boxes to masks: shape (N, height, width)
    number_masks = sv.xyxy_to_mask(boxes_arr, resolution_wh)

    # Stack robot masks: shape (M, height, width)
    track_ids = list(robot_masks.keys())
    stacked_robot_masks = np.stack([robot_masks[tid] for tid in track_ids], axis=0)

    # Compute Intersection over Smaller (IoS) between number masks and robot masks
    # Shape of ios_matrix is (N, M)
    ios_matrix = sv.mask_iou_batch(number_masks, stacked_robot_masks, overlap_metric=sv.OverlapMetric.IOS)

    h, w = frame.shape[:2]
    boxes = [(max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2)))
             for x1, y1, x2, y2 in boxes_arr]
    valid = [x2 > x1 and y2 > y1 for x1, y1, x2, y2 in boxes]
    # Preserve NumPy scalar comparison at the float32 IoS threshold.
    threshold = ios_matrix.dtype.type(0.9) if np.issubdtype(ios_matrix.dtype, np.floating) else 0.9
    indices = native.call("bumpers", [threshold, *valid, *ios_matrix.ravel()], len(track_ids))
    result = {}
    for track, index in zip(track_ids, indices):
        if index >= 0:
            x1, y1, x2, y2 = boxes[int(index)]
            result[track] = frame[y1:y2, x1:x2]
    return result
