"""Look at a 2025 reef the same way in every match: a virtual camera at the real one's place, aimed at the middle of the reef.

The barge cameras hang in the same spot everywhere, so in the straightened picture every branch lands within a few pixels of
where it lands at any other event.
"""

from functools import lru_cache

import cv2
import numpy as np

SIZE = {"barge": (352, 352), "main": (256, 256)}
MIDDLE_Z = {"barge": 1.0, "main": 1.0}  # metres above the carpet the virtual camera aims at
SPAN = {"barge": 2.75, "main": 2.9}  # metres that fill the picture's height at the reef's middle


@lru_cache(maxsize=4)
def reef(layout):
    """({side: centre}, {side: [36 slots]}) of a field layout, slots in the order L2 L3 L4 by branch A to L."""
    from web.field.field_model import FieldModel
    from web.field.reef_geometry import coral_slots

    slots = {"red": {}, "blue": {}}
    for s in coral_slots(FieldModel.load(layout)):
        slots[s.alliance][s.level, s.branch] = s
    order = [(level, b) for level in ("L2", "L3", "L4") for b in "ABCDEFGHIJKL"]
    rows = {side: [slots[side][k] for k in order] for side in slots}
    return {side: np.mean([s.tip[:2] for s in r], axis=0) for side, r in rows.items()}, rows


class ReefView:
    """One reef through one camera. ``cut`` gives the straightened picture, ``spots`` where each branch place lies in it."""

    def __init__(self, camera, side, layout, kind):
        centres, slots = reef(layout)
        self.kind, self.side, self.size, self.camera = kind, side, SIZE[kind], camera
        eye = np.asarray(camera.camera_center, float)
        target = np.r_[centres[side], MIDDLE_Z[kind]]
        ahead = target - eye
        far = np.linalg.norm(ahead)
        ahead /= far
        right = np.cross(ahead, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        turn = np.stack([right, np.cross(ahead, right), ahead])
        w, h = self.size
        f = h * far / SPAN[kind]
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        D = np.zeros(5)
        raw = np.ravel(camera.D)[:5]
        D[:len(raw)] = raw
        self.maps = cv2.initUndistortRectifyMap(np.asarray(camera.K, float), D, turn @ cv2.Rodrigues(camera.rvec)[0].T, K, self.size, cv2.CV_16SC2)
        points = np.stack([s.coral_points(6)[:, :] if len(s.coral_points(6)) == 6 else s.coral_points(6)[np.linspace(0, len(s.coral_points(6)) - 1, 6).astype(int)] for s in slots[side]])
        local = (points - eye) @ turn.T
        self.spots = np.stack([local[..., 0] / local[..., 2] * f + w / 2, local[..., 1] / local[..., 2] * f + h / 2], -1).astype(np.float32)
        to_eye = eye[None, :2] - np.array([s.tip[:2] for s in slots[side]])
        out = np.array([s.normal[:2] for s in slots[side]])
        self.facing = ((to_eye * out).sum(1) / np.linalg.norm(to_eye, axis=1)).astype(np.float32)  # 1 seen from the front, -1 from behind

        # A place counts as seen only where its whole tube lies inside the panel, not in the black around it.
        w0, h0 = camera.image_size
        lit = cv2.remap(np.full((int(h0), int(w0)), 255, np.uint8), *self.maps, cv2.INTER_NEAREST)
        x, y = (np.round(self.spots[..., i]).astype(int) for i in (0, 1))
        ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        self.inside = (ok & (lit[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)] > 0)).all(1)

    def cut(self, panel):
        return cv2.remap(panel, *self.maps, cv2.INTER_LINEAR)
