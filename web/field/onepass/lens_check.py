"""Does each stored calibration still fit this recording? Checked before the pass, and corrected for this match only.

Cameras get nudged between matches, and crews swap a camera or change its zoom between days. The scorer's own check forgives
half a metre, so both slip through: robots land 0.3 m off everywhere, or metres off near the walls under an old lens (2026cur
from qualification 63 on). So measure how far off the known tags are. If they are off, find every tag that can be found and
compare the stored lens with a free one, each predicting tags it was not fitted to. A free lens always fits its own tags
better. It counts as changed only when it also predicts the others far better. Otherwise just the position is solved again.

Nothing is written to the stored calibrations.
"""

import copy
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares

from web.field.calibration import CameraCalibration

from . import tag_match

MIN_TAGS = 8  # fewer cannot separate warp from position
MIN_WIDTH = 0.55  # share of the picture's width the tags must span
POSE_TAGS = 4  # enough for a position on a known lens
WORSE_PX, WORSE = 4.0, 3.0  # a changed lens misses unseen tags by this much, and by this many times a free one
MOVED_PX = 3.0  # a still camera's picture shifts by less than 1 px between two moments
HOPELESS_M = 0.25  # a corner camera this far off, with nothing better found, does more harm than good
SUSPECT_M = 0.05  # typical tag error of a healthy calibration is 0.01 to 0.03 m
GAIN = 0.5  # a new solution must at least halve the error on the plainly readable tags


@dataclass
class LensCheck:
    verdict: str  # "same", "changed" or "unknown" lens
    reason: str
    held_px: float | None = None
    free_px: float | None = None
    tags: list = field(default_factory=list)
    calibration: CameraCalibration | None = None  # lens and position when changed, else the new position on the stored lens


def _residual(x, world, image, size, lens):
    if lens is not None:
        K, D, pose = *lens, x
    else:
        K, D, pose = np.array([[x[0], 0, size[0] / 2 + x[1]], [0, x[0], size[1] / 2 + x[2]], [0, 0, 1.0]]), np.array([x[3], x[4], 0, 0, 0.0]), x[5:]
    return np.clip(cv2.projectPoints(world, pose[:3], pose[3:], K, D)[0][:, 0] - image, -1e4, 1e4)


def _solve(world, image, size, pose, lens=None, start=None):
    """Position only with ``lens`` = (K, D), else also focal length, centre and two warp terms under weak priors."""
    if lens is not None:
        return least_squares(lambda x: _residual(x, world, image, size, lens).ravel(), pose, loss="soft_l1", x_scale="jac", max_nfev=200).x

    def cost(x):
        return np.r_[_residual(x, world, image, size, None).ravel(), x[1] / 100, x[2] / 100, x[3], x[4]]

    if start is not None:
        return least_squares(cost, start, loss="soft_l1", x_scale="jac", max_nfev=100).x
    best = None
    for f in (0.55, 0.7, 0.9, 1.1):
        K = np.array([[size[0] * f, 0, size[0] / 2], [0, size[0] * f, size[1] / 2], [0, 0, 1.0]])
        ok, r, t = cv2.solvePnP(world, image, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            s = least_squares(cost, np.r_[size[0] * f, 0, 0, 0, 0, r.ravel(), t.ravel()], loss="soft_l1", x_scale="jac", max_nfev=400)
            best = s if best is None or s.cost < best.cost else best
    return None if best is None else best.x


def misfit(calibration, tags, fm):
    """Typical distance in metres between where a calibration puts the given tags and where they are seen."""
    R, t, miss = cv2.Rodrigues(calibration.rvec)[0], np.ravel(calibration.tvec), []
    for i, corners in tags.items():
        world = fm.tag_corners_3d(i)
        depth = float(((R @ world.T).T + t)[:, 2].mean())
        if depth > 0.3:
            uv = np.array([calibration.field_to_image(p) for p in world])
            miss.append(float(np.linalg.norm(uv.mean(0) - corners.mean(0))) * depth / float(calibration.K[0, 0]))
    return float(np.median(miss)) if miss else None


def compare(tags, fm, stored, size):
    """The verdict for already located tags {id: corners}."""
    ids = sorted(tags)
    if stored.K is None or stored.mode != "pinhole":
        return LensCheck("unknown", "the stored calibration has no pinhole lens", tags=ids)
    if len(ids) < POSE_TAGS:
        return LensCheck("unknown", f"only {len(ids)} tags found", tags=ids)
    D = np.zeros(5)
    D[:len(np.ravel(stored.D)[:5])] = np.ravel(stored.D)[:5]
    lens, pose = (np.asarray(stored.K, float), D), np.r_[np.ravel(stored.rvec), np.ravel(stored.tvec)]
    world, image = {i: fm.tag_corners_3d(i) for i in ids}, {i: np.asarray(tags[i], float) for i in ids}

    def stacked(rows):
        return np.concatenate([world[i] for i in rows]), np.concatenate([image[i] for i in rows])

    def unseen(start, lens):
        """Typical miss in pixels on each tag when it is left out of the fit."""
        miss = []
        for out in ids:
            rest = stacked([i for i in ids if i != out])
            x = _solve(*rest, size, start, lens) if lens is not None else _solve(*rest, size, pose, start=start)
            miss.append(np.linalg.norm(_residual(x, world[out], image[out], size, lens), axis=1).mean())
        return float(np.median(miss))

    def calibration(K, D, r, t, x, lens):
        error = np.linalg.norm(_residual(x, *stacked(ids), size, lens), axis=1)
        return CameraCalibration(K=K, D=D, rvec=np.reshape(r, (3, 1)), tvec=np.reshape(t, (3, 1)), image_size=tuple(size), field_season=fm.season,
                                 rms_error=float(np.sqrt((error ** 2).mean())), mode="pinhole")

    held = _solve(*stacked(ids), size, pose, lens)
    h, moved = unseen(held, lens), calibration(*lens, held[:3], held[3:], held, lens)
    width = np.ptp(np.concatenate([tags[i][:, 0] for i in ids])) / size[0]
    if len(ids) < MIN_TAGS or width < MIN_WIDTH:
        said = f"{len(ids)} tags over {width:.0%} of the picture cannot judge a lens. The stored one misses tags left out by {h:.1f} px"
        return LensCheck("unknown", said, round(h, 2), None, ids, moved if h < WORSE_PX else None)
    free = _solve(*stacked(ids), size, pose)
    if free is None:
        return LensCheck("unknown", "no free lens could be solved", round(h, 2), None, ids)
    f = unseen(free, None)
    said = f"on tags left out, the stored lens misses by {h:.1f} px and a free one by {f:.1f} px ({len(ids)} tags)"
    if h < WORSE_PX or h < WORSE * f:
        return LensCheck("same", said, round(h, 2), round(f, 2), ids, moved)
    K = np.array([[free[0], 0, size[0] / 2 + free[1]], [0, free[0], size[1] / 2 + free[2]], [0, 0, 1.0]])
    new = calibration(K, np.array([free[3], free[4], 0, 0, 0.0]), free[5:8], free[8:], free, None)
    return LensCheck("changed", said, round(h, 2), round(f, 2), ids, new)


def check(median, fm, stored):
    """Locate the tags in a clean picture of the view, then judge the stored lens."""
    starts = [stored] if stored.K is not None and stored.mode == "pinhole" else []
    return compare(tag_match.locate(median, fm, starts=starts), fm, stored, median.shape[1::-1])


def moments(video, crops, window, count=12):
    """[(time, {camera: picture})] spread over the recording, all cut from one read."""
    from web.field.camera_orientation import open_capture

    def look(times):
        cap, out = open_capture(video), []
        for t in times:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * (cap.get(cv2.CAP_PROP_FPS) or 30)))
            ok, image = cap.read()
            if ok:
                out.append((float(t), {n: image[y:y + h, x:x + w].copy() for n, (x, y, w, h) in crops.items()}))
        cap.release()
        return out

    times = np.linspace(*window, count)
    with ThreadPoolExecutor(3) as pool:
        return sorted((row for rows in pool.map(look, (times[i::3] for i in range(3))) for row in rows), key=lambda r: r[0])


def median(pictures):
    """Without robots and balls."""
    return np.median(np.stack(pictures), axis=0).astype(np.uint8)


def shift(a, b):
    """How far picture b moved against a, in pixels. Zero unless moving it back makes the two agree clearly better: a robot
    right in front of the lens can look like a turn of the camera."""
    def edges(p):
        g = cv2.GaussianBlur(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
        return np.minimum(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), 200)

    x, y = edges(a), edges(b)
    (dx, dy), _ = cv2.phaseCorrelate(x, y, cv2.createHanningWindow(a.shape[1::-1], cv2.CV_32F))
    back = cv2.warpAffine(y, np.float32([[1, 0, -dx], [0, 1, -dy]]), a.shape[1::-1])
    m = int(min(max(abs(dx), abs(dy)) + 2, min(a.shape[:2]) / 3))
    here, there = (float(np.corrcoef(x[m:-m, m:-m].ravel(), v[m:-m, m:-m].ravel())[0, 1]) for v in (y, back))
    return float(np.hypot(dx, dy)) if there > here + 0.1 else 0.0


def settled(times, pictures):
    """(first index of the last still stretch, largest shift). Someone turning a camera early in a match is common."""
    end = median(pictures[-min(5, len(pictures)):])
    off = [shift(end, p) for p in pictures]
    moved = [i for i, v in enumerate(off) if v > MOVED_PX]
    return (moved[-1] + 1 if moved else 0), max(off)


def _one(name, stored, picture, fm):
    start, note = time.monotonic(), {"camera": name, "action": "kept"}
    try:
        plain = tag_match.readable(picture, set(fm.tags))
        lens = stored.K is not None and stored.mode == "pinhole"
        if lens and len(plain) < 2:  # high or far cameras show tags too small to read, but not too small to recognise
            plain = tag_match.locate(picture, fm, starts=[stored])
        off = misfit(stored, plain, fm) if plain and lens else None
        note.update(off_m=None if off is None else round(off, 3), tags=sorted(plain))
        if off is None:
            note["reason"] = "no tag recognised, so nobody knows if it still fits"
            note["action"] = "kept" if name == "main" else "not used"
            return stored, note
        if off < SUSPECT_M:
            note["reason"] = f"the stored calibration fits ({len(plain)} tags)"
            return stored, note
        found = check(picture, fm, stored)
        note.update(lens=found.verdict, reason=found.reason, tags=found.tags)
        now = None if found.calibration is None else misfit(found.calibration, plain, fm)
        note["now_m"] = None if now is None else round(now, 3)
        if now is None or now > GAIN * off:
            note["reason"] += ". Found nothing clearly better"
            if name != "main" and off > HOPELESS_M:
                note["action"] = "not used"
            return stored, note
        new = copy.copy(stored)
        for k in ("K", "D", "rvec", "tvec", "rms_error"):
            setattr(new, k, getattr(found.calibration, k))
        note["action"] = "new lens and position" if found.verdict == "changed" else "new position"
        return new, note
    except Exception as e:  # noqa: BLE001 - an extra check must never cost a match
        note["reason"] = f"check failed: {type(e).__name__}: {e}"
        return stored, note
    finally:
        note["seconds"] = round(time.monotonic() - start, 1)


def refresh(video, cams, window):
    """(cameras, notes, since): every camera checked against this recording, and corrected where it clearly helps.

    A corner camera that cannot be trusted is left out. ``since`` {camera: seconds} is where one that was turned during
    the match came to rest."""
    from web.field.field_model import FieldModel

    try:
        fm = FieldModel.load(cams["main"].field_season)
        rows = moments(video, {n: tuple(int(v) for v in c.crop_region) for n, c in cams.items()}, window)
        if not rows:
            raise ValueError("no pictures")
    except Exception as e:  # noqa: BLE001
        return cams, {n: {"camera": n, "action": "kept", "reason": f"check failed: {type(e).__name__}: {e}"} for n in cams}, {}
    times, since = [t for t, _ in rows], {}

    def one(name):
        pictures = [p[name] for _, p in rows]
        first, far = settled(times, pictures)
        late = first and first <= len(pictures) - 4  # enough still pictures left
        cal, note = _one(name, cams[name], median(pictures[first:] if late else pictures), fm)
        note["shift_px"] = round(far, 1)
        if first and name != "main":
            if late:
                since[name] = times[first]
                note["reason"] += f". It was turned before {times[first]:.0f} s and counts from then on"
            else:
                note.update(action="not used", reason=f"it kept moving, by up to {far:.0f} px")
        return cal, note

    with ThreadPoolExecutor(len(cams)) as pool:
        out = dict(zip(cams, pool.map(one, cams), strict=True))
    notes = {n: r[1] for n, r in out.items()}
    return {n: r[0] for n, r in out.items() if notes[n]["action"] != "not used"}, notes, since
