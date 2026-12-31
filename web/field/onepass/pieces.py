"""Where the coral and algae of 2025 are, from their boxes in calibrated views.

An algae is a ball of known size, so one box gives its place in the air: the direction from its middle, the distance from how big it
looks. A coral has no such size (it lies, stands and leans), so a loose one is placed on the carpet it lies on.
"""

import cv2
import numpy as np

from web.field.algae_geometry import ALGAE_RADIUS_M, CORAL_FLOOR_Z_M


class Eye:
    """One calibrated view: pixels to rays, rays to places."""

    def __init__(self, cal):
        self.cal, self.at = cal, np.asarray(cal.camera_center, float).ravel()
        self.size = tuple(cal.crop_region[2:])
        self.focal = float(np.mean([cal.K[0][0], cal.K[1][1]]))

    def rays(self, uv):
        """[n, 3] unit directions in field axes, also above the horizon."""
        pt = np.atleast_2d(np.asarray(uv, float)).reshape(-1, 1, 2)
        undo = cv2.undistortPoints if self.cal.mode == "pinhole" else cv2.fisheye.undistortPoints
        flat = undo(pt, self.cal.K, np.asarray(self.cal.D, float).reshape(-1, 1)).reshape(-1, 2)
        ray = np.c_[flat, np.ones(len(flat))] @ cv2.Rodrigues(self.cal.rvec)[0]
        return ray / np.linalg.norm(ray, axis=1, keepdims=True)

    def angles(self, boxes):
        """[n] how wide the longer side of each box looks, in radians: free of the stretch of the lens towards the edges."""
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        wide, tall = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
        middle = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]
        half = np.where((wide >= tall)[:, None], np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])) * np.maximum(wide, tall)[:, None] / 2
        return np.arccos(np.clip((self.rays(middle - half) * self.rays(middle + half)).sum(1), -1, 1))

    def balls(self, boxes):
        """[n, 3] middles of algae. The longer side counts: whatever stands in front only makes a ball look smaller."""
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        ray = self.rays(np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2])
        return self.at + ray * (ALGAE_RADIUS_M / np.sin(np.maximum(self.angles(boxes) / 2, 1e-3)))[:, None]

    def floor(self, boxes, z=CORAL_FLOOR_Z_M):
        """[n, 2] places on the carpet under the middles of the boxes."""
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        spots = [self.cal.image_to_field(((x0 + x1) / 2, (y0 + y1) / 2), z=z) for x0, y0, x1, y1 in boxes]
        return np.array([s if s is not None else (np.nan, np.nan) for s in spots], float).reshape(-1, 2)


def overlap(a, b):
    """[len(a), len(b)] intersection over union."""
    x = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None).prod(-1)
    size = lambda r: (r[:, 2:] - r[:, :2]).prod(-1)  # noqa: E731
    return x / (size(a)[:, None] + size(b)[None] - x + 1e-9)


def follow(seen, frames, kind="algae", sure=0.35, start=0.5, patience=5):
    """Tracks of one kind of piece in one view: [{"frames": [n], "boxes": [n, 4], "conf": [n]}].

    ``seen`` is {frame: [(kind, confidence, box)]}. Matching is by where a box should be next, given its speed, so a thrown ball that
    jumps its own width every tick stays one track. A track may go unseen for ``patience`` ticks."""
    from scipy.optimize import linear_sum_assignment

    live, done = [], []
    for i, f in enumerate(frames):
        rows = [(c, b) for k, c, b in seen.get(f, ()) if k == kind and c >= sure]
        boxes, conf = np.array([b for _, b in rows], float).reshape(-1, 4), np.array([c for c, _ in rows])
        taken = set()
        if live and len(boxes):
            guess = np.array([t["next"](i) for t in live])
            wide = np.maximum(guess[:, 2:] - guess[:, :2], 4).max(1)
            apart = np.linalg.norm((guess[:, None, :2] + guess[:, None, 2:] - boxes[None, :, :2] - boxes[None, :, 2:]) / 2, axis=-1) / wide[:, None]
            grown = np.abs(np.log(np.maximum((boxes[None, :, 2:] - boxes[None, :, :2]).max(-1), 1) / wide[:, None]))
            loose = np.array([1.3 if len(t["frames"]) < 3 else 0.9 for t in live])[:, None]  # the speed of a new track is unknown
            cost = np.where((apart < loose) & (grown < 0.6), apart + grown, 1e3)
            for r, c in zip(*linear_sum_assignment(cost), strict=True):
                if cost[r, c] < 1e3:
                    live[r]["add"](i, f, boxes[c], conf[c])
                    taken.add(c)
        for t in [t for t in live if i - t["ticks"][-1] > patience]:
            live.remove(t)
            done.append(t)
        live += [_track(i, f, boxes[c], conf[c]) for c in range(len(boxes)) if c not in taken and conf[c] >= start]
    return [{"frames": np.array(t["frames"]), "boxes": np.array(t["boxes"]), "conf": np.array(t["conf"])} for t in done + live if len(t["frames"]) >= 3]


def _track(i, f, box, conf):
    t = {"ticks": [i], "frames": [f], "boxes": [box], "conf": [conf]}

    def ahead(now):
        if len(t["ticks"]) < 2:
            return t["boxes"][-1]
        back = min(3, len(t["ticks"]) - 1)
        speed = (t["boxes"][-1] - t["boxes"][-1 - back]) / (t["ticks"][-1] - t["ticks"][-1 - back])
        speed[:2] = speed[2:] = (speed[:2] + speed[2:]) / 2  # it moves, it does not grow
        return t["boxes"][-1] + speed * min(now - t["ticks"][-1], 3)

    def add(now, frame, b, c):
        for key, value in (("ticks", now), ("frames", frame), ("boxes", b), ("conf", c)):
            t[key].append(value)

    t["next"], t["add"] = ahead, add
    return t
