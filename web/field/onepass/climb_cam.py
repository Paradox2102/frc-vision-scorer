"""The climb camera of 2025: the panel in the middle that comes up for the last twenty seconds.

It has the lens of the reef cameras and stands in the same spot at every event, beside the near end of the barge. It sees two tags of
the red reef. One tag is enough because the spot is known, and cages that hang untouched at their known places settle the rest.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares

from web.field import algae_geometry as G

from . import tag_match
from .barge_cams import CURVE, FOCAL, _unpack, calibration

ACROSS = (568, 784)  # left edge and width of the panel in a 1920 wide picture
PLACE, ROOM = (5.88, -0.45, 1.38), (0.12, 0.07, 0.05)  # metres, from five events solved on their own
LOOK = (1.763, -0.740, 0.460)  # rotation vector at Hopper, a start for every event
TAGS = (10, 11)
GOOD_PX = 2.0


def fit(tags, fm, size, start=None, cages=()):
    """(parameters, mean pixel error of the tags). ``cages`` are resting cages: [(key, top (u, v), bottom (u, v))]."""
    ids = sorted(tags)
    world, seen = np.concatenate([fm.tag_corners_3d(i) for i in ids]), np.concatenate([tags[i] for i in ids]).astype(float)
    hang = {c.key: c.xy for c in G.cage_slots(fm)}
    lines = [(np.array([[*hang[k], 0.9]]), np.array([[*hang[k], 0.3]]), np.asarray(a, float), np.asarray(b, float)) for k, a, b in cages]

    def miss(x):
        K, D, r, t = _unpack(x)
        return np.clip(cv2.projectPoints(world, r, t, K, D)[0][:, 0] - seen, -500, 500)

    def beside(x):  # only sideways: a cage may hang deep or shallow
        K, D, r, t = _unpack(x)
        out = []
        for high, low, a, b in lines:
            u, v = (cv2.projectPoints(p, r, t, K, D)[0][0, 0] for p in (high, low))
            across = np.array([-(b - a)[1], (b - a)[0]]) / (np.linalg.norm(b - a) + 1e-6)
            out += [float((u - a) @ across), float((v - a) @ across)]
        return np.clip(out, -200, 200) / 4.0 if out else np.zeros(0)

    def cost(x):
        known = np.r_[(x[0] - FOCAL[0]) / FOCAL[1], (x[3] - CURVE[0]) / CURVE[1], (x[7:10] - PLACE) / ROOM, (x[1] - size[0] * 0.4) / 60, (x[2] - size[1] * 0.45) / 60]
        return np.r_[miss(x).ravel(), beside(x), known]

    starts = [start] if start is not None else [np.r_[FOCAL[0], size[0] * cx, size[1] * cy, CURVE[0], np.array(LOOK) + (0, 0, roll), PLACE]
                                                for cx in (0.35, 0.47) for cy in (0.35, 0.55) for roll in (-0.05, 0.05)]
    best = min((least_squares(cost, s, loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=200) for s in starts), key=lambda r: r.cost)
    return best.x, float(np.linalg.norm(miss(best.x), axis=1).mean())


def solve(picture, fm, cages=()):
    """(calibration or None, parameters, note) of a clean picture of the panel."""
    size = picture.shape[1::-1]
    tags = {i: c for i, c in tag_match.readable(picture, set(fm.tags)).items() if i in TAGS}
    if tags:
        guesses = [fit(tags, fm, size)[0]]
    else:  # small or covered tags: look for their pattern around a few directions the camera may point
        guesses = [np.r_[640.0, size[0] * cx, 174 + down, CURVE[0], LOOK, PLACE] for down in (0, 40, 80) for cx in (0.5, 0.42)]
    found = tag_match.locate(picture, fm, starts=[calibration(g, size, fm, 0) for g in guesses])
    tags = {**{i: c for i, c in found.items() if i in TAGS}, **tags}
    if not tags:
        return None, None, {"tags": [], "reason": "no reef tag in the climb panel"}
    x, error = fit(tags, fm, size, cages=cages)
    note = {"tags": sorted(tags), "error_px": round(error, 2), "at": [round(float(v), 2) for v in x[7:10]], "cages": len(cages)}
    if error > GOOD_PX:
        return None, None, {**note, "reason": f"the known spot does not explain the tags ({error:.1f} px off)"}
    return calibration(x, size, fm, error), x, {**note, "reason": "solved from the known spot"}
