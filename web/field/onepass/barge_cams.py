"""The two reef cameras of 2025. They hang on the barge, so every event has the same lens in the same place.

Known beforehand: the lens and, within some centimetres, the mounting point. Unknown: where the camera points and which part
of its picture the broadcast shows. One readable tag is a start, two settle it, and more refine all of it, held near the known kit.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares

from web.field.calibration import CameraCalibration

from . import tag_match

FOCAL, CURVE = (655.0, 12.0), (-0.30, 0.02)  # at 1920 wide, and how much it varies
PLACE = {"blue": (8.36, 4.09, 2.04), "red": (9.17, 4.01, 2.06)}
ROOM = (0.10, 0.06, 0.03)  # metres
REEF = {"red": range(6, 12), "blue": range(17, 23)}
GOOD_PX = 2.5


def side_of(tags):
    """Which reef the camera watches, by the tags on it (station tags 1, 2, 12, 13 only break a tie)."""
    votes = {s: 2 * sum(t in ids for t in tags) for s, ids in REEF.items()}
    votes["red"] += sum(t in (1, 2) for t in tags)
    votes["blue"] += sum(t in (12, 13) for t in tags)
    return None if votes["red"] == votes["blue"] else max(votes, key=votes.get)


def _unpack(x):
    K = np.array([[x[0], 0, x[1]], [0, x[0], x[2]], [0, 0, 1.0]])
    R = cv2.Rodrigues(x[4:7])[0]
    return K, np.array([x[3], 0, 0, 0, 0.0]), x[4:7], -R @ x[7:10]


def _looking(side, yaw, pitch):
    """Rotation vector of a camera facing its reef, turned a little."""
    ahead = np.array([(-1 if side == "blue" else 1) * np.cos(yaw) * np.cos(pitch), np.sin(yaw), -np.sin(pitch)])
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    return cv2.Rodrigues(np.stack([right, np.cross(ahead, right), ahead]))[0].ravel()


def fit(tags, fm, size, side, start=None):
    """(parameters, pixel error per tag) for located tags {id: corners}."""
    ids = sorted(tags)
    world, seen = np.concatenate([fm.tag_corners_3d(i) for i in ids]), np.concatenate([tags[i] for i in ids]).astype(float)
    place = np.array(PLACE[side])

    def miss(x):
        K, D, r, t = _unpack(x)
        return np.clip(cv2.projectPoints(world, r, t, K, D)[0][:, 0] - seen, -500, 500)

    def cost(x):
        known = np.r_[(x[0] - FOCAL[0]) / FOCAL[1], (x[3] - CURVE[0]) / CURVE[1], (x[7:10] - place) / ROOM, (x[1] - size[0] / 2) / 250, (x[2] - size[1] / 2) / 250]
        return np.r_[miss(x).ravel(), known]

    starts = [start] if start is not None else [np.r_[FOCAL[0], cx, cy, CURVE[0], _looking(side, yaw, pitch), place]
                                                for cx in (size[0] * 0.35, size[0] * 0.55) for cy in (size[1] * 0.2, size[1] * 0.6)
                                                for yaw in (-0.15, 0.15) for pitch in (0.2, 0.45)]
    best = min((least_squares(cost, s, loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=120) for s in starts), key=lambda r: r.cost)
    return best.x, dict(zip(ids, np.linalg.norm(miss(best.x), axis=1).reshape(-1, 4).mean(1), strict=True))


def calibration(x, size, fm, error):
    K, D, r, t = _unpack(x)
    return CameraCalibration(K=K, D=D, rvec=np.reshape(r, (3, 1)), tvec=np.reshape(t, (3, 1)), image_size=tuple(size), field_season=fm.season,
                             rms_error=float(error), mode="pinhole")


def solve(picture, fm, known=None):
    """(calibration or None, note) of a clean picture of one reef panel. ``known`` is the same camera solved in another match of
    the event: it hardly moves in between, so it tells where to look when no tag can be read outright."""
    size, tags = picture.shape[1::-1], tag_match.readable(picture, set(fm.tags))
    side = side_of(tags)
    note = {"read": sorted(tags), "reef": side}
    if known is not None and (side is None or len(tags) < 2):  # no tag to begin with, but this camera was solved in another match
        found = tag_match.locate(picture, fm, starts=[known])
        if len(found) >= 3 and side_of(found) is not None:
            tags, side = found, side_of(found)
            note.update(reef=side, start="same camera in another match")
    if side is None:
        return None, {**note, "reason": "no readable tag on or beside a reef"}
    x, error = fit(tags, fm, size, side)
    for _ in range(2):  # now that the view is roughly known, look for the tags too small or tilted to read
        more = {**tag_match.locate(picture, fm, starts=[calibration(x, size, fm, 0)]), **tags}
        x, error = fit(more, fm, size, side, start=x)
        wrong = [i for i, e in error.items() if e > 3 * GOOD_PX and i not in tags]
        if wrong:
            more = {i: c for i, c in more.items() if i not in wrong}
            x, error = fit(more, fm, size, side, start=x)
        tags = more
    typical = float(np.median(list(error.values())))
    note.update(tags=sorted(tags), error_px=round(typical, 2), at=[round(float(v), 2) for v in x[7:10]], focal=round(float(x[0])), curve=round(float(x[3]), 3))
    if len(tags) < 2:
        return None, {**note, "reason": "only one tag found"}
    if typical > GOOD_PX:
        return None, {**note, "reason": f"the known kit does not explain the tags ({typical:.1f} px off)"}
    return calibration(x, size, fm, typical), {**note, "reason": "solved from the known kit"}
