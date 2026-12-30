"""Calibrate a camera that can read only two or three AprilTags, by matching the tags it cannot read.

The field layout says where every tag is and what it looks like. A few readable tags give a first camera position. At
every place where another tag should then appear, look for that tag's own pattern instead of decoding it. Tags found this
way refine the camera, and they also test it: a wrong position does not land on the right patterns.

Broadcast kits repeat. ``kits`` are (focal, k1, camera position) already proven on sibling cameras, tried as a starting
point when too few tags are readable to tell a long lens far away from a short lens close by. The patterns decide.
"""

import functools

import cv2
import numpy as np
from scipy.optimize import least_squares

CELL = 8  # template pixels per tag cell. The black square is 8 cells wide.
PAD = 1  # white cells around it
SIDE = (8 + 2 * PAD) * CELL
# The field model and the tag library list corners as top right, top left, bottom left, bottom right.
SQUARE = np.float32([[8 + PAD, PAD], [PAD, PAD], [PAD, 8 + PAD], [8 + PAD, 8 + PAD]]) * CELL
FOUND = 0.62  # lowest accepted likeness of the whole tag, border included. Any tag's border reaches about that.
CODE, LEAD = 0.3, 0.08  # lowest likeness of the coded middle, and how far it must lead every other tag's code
_DETECTORS = {}


def readable(median, ids, min_margin=25):
    """{tag: corners [4, 2]} decoded from enlarged and sharpened copies of a clean picture."""
    import pupil_apriltags

    if "d" not in _DETECTORS:  # freeing this library's detectors can crash, so keep one for good
        _DETECTORS["d"] = pupil_apriltags.Detector(families="tag36h11", quad_decimate=1.0, quad_sigma=0.0, nthreads=1)
    grey, best = cv2.cvtColor(median, cv2.COLOR_BGR2GRAY), {}
    for s in (1, 2, 3, 4, 6):
        big = cv2.resize(grey, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        for picture in (big, cv2.addWeighted(big, 2.2, cv2.GaussianBlur(big, (0, 0), 1.2 * s), -1.2, 0)):
            for t in _DETECTORS["d"].detect(picture):
                if t.tag_id in ids and t.hamming <= 1 and t.decision_margin > min_margin and t.decision_margin > best.get(t.tag_id, (0,))[0]:
                    best[t.tag_id] = (t.decision_margin, np.asarray(t.corners, float) / s)
    return {i: c for i, (_, c) in best.items()}


@functools.lru_cache(maxsize=None)
def template(tag):
    art = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), int(tag), 8 * CELL)
    full = np.full((SIDE, SIDE), 255, np.uint8)
    full[PAD * CELL:-PAD * CELL, PAD * CELL:-PAD * CELL] = art
    return cv2.GaussianBlur(full, (0, 0), CELL * 0.45)


def project(p, points, size):
    """p = focal, centre x, centre y, k1, rotation, translation."""
    K = np.array([[p[0], 0, size[0] / 2 + p[1]], [0, p[0], size[1] / 2 + p[2]], [0, 0, 1.0]])
    return cv2.projectPoints(np.asarray(points, float), p[4:7], p[7:10], K, np.array([p[3], 0, 0, 0.0]))[0].reshape(-1, 2)


def spot(p):
    return -cv2.Rodrigues(p[4:7])[0].T @ p[7:10]


def fit(tags, fm, size, start=None, lens=None):
    """Least squares over lens and pose, returned as (parameters, cost), best first. Weak priors hold what a few tags
    cannot pin down, and ``lens``, a kit, replaces them with proven values."""
    ids = sorted(tags)
    world, image = np.concatenate([fm.tag_corners_3d(i) for i in ids]), np.concatenate([tags[i] for i in ids])
    f0, k0, loose = (lens[0], lens[1], 0.03) if lens else (None, 0.0, 0.12)

    def cost(p):
        ahead = (cv2.Rodrigues(p[4:7])[0] @ world.T).T + p[7:10]
        if ahead[:, 2].min() < 0.3:
            return np.full(2 * len(world) + 7, 1e3)
        return np.concatenate([(project(p, world, size) - image).ravel(),
                               [p[1] / 40, p[2] / 40, (p[3] - k0) / loose, (p[0] / f0 - 1) / 0.03 if lens else 0.0],
                               (spot(p) - lens[2]) / 0.3 if lens else np.zeros(3)])

    starts = [start] if start is not None else []
    for f in [] if start is not None else [f0] if lens else [size[0] * k for k in (0.45, 0.6, 0.8, 1.05)]:
        K, D = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]]), np.array([k0, 0, 0, 0.0])
        _, turns_, moves, _ = cv2.solvePnPGeneric(world, image, K, D, flags=cv2.SOLVEPNP_IPPE if len(ids) == 1 else cv2.SOLVEPNP_SQPNP)
        starts += [np.concatenate([[f, 0, 0, k0], r.ravel(), t.ravel()]) for r, t in zip(turns_, moves, strict=True)]
    done = [least_squares(cost, q, x_scale=[100, 20, 20, 0.1, 0.05, 0.05, 0.05, 0.5, 0.5, 0.5], loss="soft_l1", f_scale=1.5, max_nfev=300) for q in starts]
    return [(r.x, r.cost) for r in sorted(done, key=lambda r: r.cost)]


def is_tag(tag, corners, grey, ids):
    """Does the coded middle look like this tag, and more so than like any other tag on the field?"""
    flat = cv2.warpPerspective(grey, cv2.getPerspectiveTransform(np.float32(corners), SQUARE), (SIDE, SIDE), flags=cv2.INTER_CUBIC)
    middle = slice((PAD + 1) * CELL, -(PAD + 1) * CELL)

    def like(i):
        return float(np.corrcoef(flat[middle, middle].ravel(), template(i)[middle, middle].ravel())[0, 1])

    own = like(tag)
    return own > CODE and own > LEAD + max(like(i) for i in ids if i != tag)


def seek(tag, guess, grey, reach=1.7):
    """(likeness, corners) of the best match for one tag around its expected corners, or None."""
    square, want = SQUARE, template(tag)
    m = int(reach * 8 * CELL)
    best = (-1.0, None)
    for zoom in (0.85, 0.93, 1.0, 1.08, 1.17):
        middle = guess.mean(0)
        H = cv2.getPerspectiveTransform(np.float32(middle + (guess - middle) * zoom), square + np.float32([m, m]))
        area = cv2.warpPerspective(grey, H, (SIDE + 2 * m, SIDE + 2 * m), flags=cv2.INTER_CUBIC, borderValue=127)
        likeness = cv2.matchTemplate(area, want, cv2.TM_CCOEFF_NORMED)
        _, top, _, (x, y) = cv2.minMaxLoc(likeness)
        if top > best[0]:
            back = cv2.perspectiveTransform((square + np.float32([x, y]))[None], np.linalg.inv(H))[0]
            best = (top, back)
    top, corners = best
    # Settle the corners with a small free alignment.
    H = cv2.getPerspectiveTransform(np.float32(corners), square)
    patch = cv2.warpPerspective(grey, H, (SIDE, SIDE), flags=cv2.INTER_CUBIC)
    try:
        cc, W = cv2.findTransformECC(want, patch, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), None, 5)
        moved = cv2.transform(square[None], W)[0]
        if cc > top and np.abs(moved - square).max() < 1.5 * CELL:
            top, corners = cc, cv2.perspectiveTransform(moved[None], np.linalg.inv(H))[0]
    except cv2.error:
        pass
    return float(top), np.asarray(corners, float)


def expected(p, fm, size):
    """{tag: corners} for tags that face the camera, big enough and inside the picture."""
    out, R = {}, cv2.Rodrigues(p[4:7])[0]
    for i in fm.tags:
        world = fm.tag_corners_3d(i)
        if ((R @ world.T).T + p[7:10])[:, 2].min() < 0.5:
            continue
        c = project(p, world, size)
        middle = c.mean(0)  # a rough pose may put a visible tag just outside, so look a little past the edge
        if (middle < -0.08 * size[0]).any() or (middle > np.array(size) + 0.08 * size[0]).any():
            continue
        area = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - c[:, 1] * np.roll(c[:, 0], -1))
        out[i] = (c, area)
    return out


def grow(p, read, fm, size, grey, lens):
    """Alternate between finding more tags with the current pose and refitting it. Returns (pose, tags, found)."""
    tags, found = dict(read), {}
    for _ in range(4):
        seen = expected(p, fm, size)
        facing = np.sign(np.median([seen[i][1] for i in read if i in seen] or [1]))
        fresh = {}
        for i, (c, area) in seen.items():
            if i in read or np.sign(area) != facing or abs(area) < 80:  # tags seen from behind, or a few pixels wide
                continue
            likeness, corners = seek(i, c, grey)
            if likeness > FOUND and is_tag(i, corners, grey, fm.tags):
                fresh[i] = (likeness, corners)
        tags = {**read, **{i: c for i, (_, c) in fresh.items()}}
        p = fit(tags, fm, size, p, lens)[0][0]
        while len(tags) > 3:  # neighbouring tags look alike: drop one that disagrees with all the others, worst first
            miss = {i: float(np.linalg.norm(project(p, fm.tag_corners_3d(i), size) - c, axis=1).mean()) for i, c in tags.items()}
            worst = max(miss, key=miss.get)
            if miss[worst] < max(2.0, 3 * np.median(list(miss.values()))):
                break
            del tags[worst]
            fresh.pop(worst, None)
            p = fit(tags, fm, size, p, lens)[0][0]
        same, found = set(fresh) == set(found), fresh
        if same:
            break
    return p, tags, found, facing


def solve(median, fm, kits=()):
    """Returns (calibration, report). The report's ``found`` tags were located by the solved pose, not decoded."""
    from web.field.calibration import CameraCalibration

    h, w = median.shape[:2]
    size, grey = (w, h), cv2.cvtColor(median, cv2.COLOR_BGR2GRAY)
    read = readable(median, set(fm.tags))
    if len(read) < (1 if kits else 2):
        return None, {"status": "failed", "read": sorted(read), "reason": "too few readable tags"}
    best = None
    for lens in [None] * (len(read) >= 2) + list(kits):
        for p, _ in fit(read, fm, size, lens=lens)[:2]:
            p, tags, found, facing = grow(p, read, fm, size, grey, lens)
            error = np.concatenate([project(p, fm.tag_corners_3d(i), size) - c for i, c in tags.items()])
            rms = float(np.sqrt((error ** 2).sum(1).mean()))
            score = (len(tags), rms < 1.5, lens is not None, -rms)
            if best is None or score > best[0]:
                best = score, p, tags, found, facing, lens
    _, p, tags, found, facing, lens = best
    # Honest check: refit without each tag in turn and see where that tag then lands on the field.
    left_out = {}
    for i in tags if len(tags) >= 3 else ():
        q = fit({j: c for j, c in tags.items() if j != i}, fm, size, p, lens)[0][0]
        world = fm.tag_corners_3d(i)
        depth = ((cv2.Rodrigues(q[4:7])[0] @ world.T).T + q[7:10])[:, 2].mean()
        left_out[i] = round(float(np.linalg.norm(project(q, world, size) - tags[i], axis=1).mean() * depth / q[0]), 3)
    error = np.concatenate([project(p, fm.tag_corners_3d(i), size) - c for i, c in tags.items()])
    rms = float(np.sqrt((error ** 2).sum(1).mean()))
    K = np.array([[p[0], 0, w / 2 + p[1]], [0, p[0], h / 2 + p[2]], [0, 0, 1.0]])
    cal = CameraCalibration(K=K, D=np.array([p[3], 0, 0, 0.0]), rvec=p[4:7].reshape(3, 1), tvec=p[7:10].reshape(3, 1), image_size=size,
                            field_season=fm.season, rms_error=rms, mode="pinhole")
    where = spot(p).round(2).tolist()
    report = {"read": sorted(read), "found": {int(i): round(v[0], 2) for i, v in sorted(found.items())}, "rms_px": round(rms, 2),
              "left_out_m": left_out, "camera_at": where, "focal": round(float(p[0])), "k1": round(float(p[3]), 3), "kit": lens is not None,
              "not_found": sorted(int(i) for i, (_, a) in expected(p, fm, size).items() if np.sign(a) == facing and i not in tags and abs(a) > 80)}
    good = len(tags) >= 3 and rms < 2 and float(np.median(list(left_out.values()))) < 0.15 and max(left_out.values()) < 0.5 and 0.5 < where[2] < 12
    return cal, {**report, "status": "ready" if good else "failed"}


def carry(source, before, after, fm):
    """Move a proven calibration to another match of the same event, where the camera was only turned. Hundreds of points
    in the background give the turn, and the tags, which take no part in it, check the result."""
    from web.field.calibration import CameraCalibration

    sift, looks = cv2.SIFT_create(8000), []
    for image in (before, after):
        mask = np.full(image.shape[:2], 255, np.uint8)
        mask[:135] = 0  # the scoreboard
        looks.append(sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask))
    (ka, da), (kb, db) = looks
    pairs = [x for x, y in cv2.BFMatcher().knnMatch(da, db, k=2) if x.distance < 0.7 * y.distance]
    a, b = np.float64([ka[x.queryIdx].pt for x in pairs]), np.float64([kb[x.trainIdx].pt for x in pairs])
    rays = np.c_[cv2.undistortPoints(a[:, None], source.K, source.D)[:, 0], np.ones(len(a))]

    def lens(zoom):
        K = source.K.copy()
        K[0, 0] *= 1 + zoom
        K[1, 1] *= 1 + zoom
        return K

    def gap(v):
        return cv2.projectPoints((cv2.Rodrigues(v[:3])[0] @ rays.T).T, np.zeros(3), np.zeros(3), lens(v[3]), source.D)[0][:, 0] - b

    v = least_squares(lambda v: gap(v).ravel(), np.zeros(4), loss="cauchy").x
    close = int((np.linalg.norm(gap(v), axis=1) < 1).sum())
    R, size, K = cv2.Rodrigues(v[:3])[0], after.shape[1::-1], lens(v[3])
    rvec, tvec = cv2.Rodrigues(R @ cv2.Rodrigues(source.rvec)[0])[0], R @ source.tvec
    p = np.concatenate([[K[0, 0], K[0, 2] - size[0] / 2, K[1, 2] - size[1] / 2, source.D[0]], rvec.ravel(), tvec.ravel()])
    grey, read, off = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), readable(after, set(fm.tags)), {}
    for i, (c, area) in expected(p, fm, size).items():
        if i in read:
            off[int(i)] = round(float(np.linalg.norm(read[i].mean(0) - c.mean(0))), 1)
        elif abs(area) > 80:
            likeness, z = seek(i, c, grey, reach=0.8)
            if likeness > FOUND and is_tag(i, z, grey, fm.tags):
                off[int(i)] = round(float(np.linalg.norm(z.mean(0) - c.mean(0))), 1)
    good = close >= 150 and len(off) >= 4 and np.median(list(off.values())) < 2
    cal = CameraCalibration(K=K, D=source.D, rvec=rvec.reshape(3, 1), tvec=tvec.reshape(3, 1), image_size=size, field_season=fm.season,
                            rms_error=float(np.median(np.linalg.norm(gap(v), axis=1))), mode="pinhole")
    return cal, {"status": "ready" if good else "failed", "points": close, "turned_deg": round(float(np.degrees(np.linalg.norm(v[:3]))), 2),
                 "tags_off_px": off}


def panels(layout):
    """Corner crops made symmetric. Graphics over one panel can make the layout finder cut it short, and a banner across
    the seam can make it take both ends for a single wide panel."""
    out = {n: tuple(int(v) for v in c["crop"]) for n, c in layout.items()}
    ends = [n for n in out if n.startswith("corner")]
    if len(ends) == 1 and out[ends[0]][2] > 1800:
        _, y, _, h = out[ends[0]]
        out["corner_left"], out["corner_right"] = (0, y, 955, h), (965, y, 955, h)
    a, b = out.get("corner_left"), out.get("corner_right")
    if a and b and abs(a[1] - b[1]) <= 6 and a[0] <= 6 and 1914 <= b[0] + b[2] <= 1920:
        w = min(max(a[2], b[2]), 960)
        out["corner_left"], out["corner_right"] = (0, a[1], w, a[3]), (1920 - w, b[1], w, b[3])
    return out


def mains(cal, videos, docs, only):
    """Main cameras: solve every match, then give the event's best solution to the others."""
    import json

    from web.field import auto_calibrate as ac
    from web.field import season
    from web.field.calibration import CameraCalibration
    from web.field.field_model import FieldModel

    events = {}
    for f, d in docs:
        events.setdefault(d["match"].split("_")[0], []).append((f, d))
    for event, rows in events.items():
        if only and not any(d["match"] in only for _, d in rows):
            continue
        game = season.season_for_event(event)
        fm, stop = FieldModel.load(game.tag_layout), ac.endgame_cutoff(game, (18.0, 1e9))["cutoff_s"] if game.endgame_layout_switch else 140.0
        solved = []
        for f, d in rows:
            crop = tuple(int(v) for v in d["layout"]["main"]["crop"])
            picture = ac.median_frame(videos / event / f"{d['match']}.mp4", crop, 18.0, stop, n=31)
            result, report = solve(picture, fm)
            worst = max(report["left_out_m"].values()) if report.get("left_out_m") else 9.0
            solved.append((report["status"] == "ready", len(report["read"]) + len(report.get("found", {})), -worst, d["match"], result, report, picture, crop, f, d))
        best = max(solved, key=lambda r: r[:4])
        if not best[0]:
            continue
        for ready, tags, _, key, result, report, picture, crop, f, d in solved:
            how = "tag_match"
            if key != best[3] and tags < best[1]:
                moved, check = carry(best[4], best[6], picture, fm)
                if check["status"] == "ready":
                    result, report, how = moved, {**check, "from": best[3]}, "carried"
            if report["status"] != "ready":
                continue
            result.crop_region = crop
            d["cameras"]["main"] = {"status": "ready", "method": how, "metrics": report, "calibration": json.loads(json.dumps(result.to_json()))}
            f.write_text(json.dumps(d, indent=1))
            cv2.imwrite(str(cal / f"{key}_main.jpg"), ac.render_overlay(picture, result, fm, {}, []))
            print(key, "main", how, {k: report[k] for k in ("tags_off_px", "points", "turned_deg", "from", "left_out_m", "camera_at") if k in report}, flush=True)


def main():
    """python -m scripts.onepass.few_tags CAL VIDEOS [MATCH ...]: second pass over calibrate_event results for cameras it
    could not solve. CAL/kits.json collects lenses and mounting positions from cameras with at least four tags."""
    import json
    import sys
    from pathlib import Path

    from web.field import auto_calibrate as ac
    from web.field import season
    from web.field.field_model import FieldModel

    cal, videos, only = Path(sys.argv[1]), Path(sys.argv[2]), set(sys.argv[3:])
    memory = cal / "kits.json"
    kits = json.loads(memory.read_text()) if memory.exists() else {}
    docs = [(f, json.loads(f.read_text())) for f in sorted(cal.glob("*_*.json"))]
    todo = [(f, d, n) for f, d in docs if not only or d["match"] in only for n in panels(d["layout"]) if n.startswith("corner")]
    pictures = {}
    mains(cal, videos, docs, only)
    for final in (False, True):  # first the cameras that can prove their own lens, then the ones that need a hint
        for f, d, n in todo:
            key, year = d["match"], d["match"][:4]
            if d["cameras"].get(n, {}).get("method") == "few_tags" and d["cameras"][n]["status"] == "ready":
                continue
            game = season.season_for_event(key.split("_")[0])
            fm, crop = FieldModel.load(game.tag_layout), panels(d["layout"])[n]
            if (key, n) not in pictures:
                stop = ac.endgame_cutoff(game, (18.0, 1e9))["cutoff_s"] if game.endgame_layout_switch else 140.0
                pictures[key, n] = ac.median_frame(videos / key.split("_")[0] / f"{key}.mp4", crop, 18.0, stop, n=31)
            hints = []
            if final:
                for side, (focal, k1, at) in {k.split("/")[1]: v for k, v in kits.items() if k.startswith(year)}.items():
                    # The two ends are half a turn apart around the middle of the field.
                    hints.append((focal, k1, np.array(at if side == n else [game.field_m[0] - at[0], game.field_m[1] - at[1], at[2]])))
            result, report = solve(pictures[key, n], fm, hints)
            tags = len(report["read"]) + len(report.get("found", {}))
            if not final and (report["status"] != "ready" or tags < 4 or len(report["read"]) < 3):
                continue
            if report["status"] == "ready" and tags >= 4 and f"{year}/{n}" not in kits:
                kits[f"{year}/{n}"] = [report["focal"], report["k1"], report["camera_at"]]
                memory.write_text(json.dumps(kits, indent=1))
            doc = {"status": report["status"], "method": "few_tags", "metrics": report}
            if result is not None:
                result.crop_region = crop
                doc["calibration"] = json.loads(json.dumps(result.to_json()))
                cv2.imwrite(str(cal / f"{key}_{n}.jpg"), ac.render_overlay(pictures[key, n], result, fm, {}, []))
            if report["status"] == "ready" or d["cameras"].get(n, {}).get("status") != "ready":
                d["cameras"][n] = doc
                f.write_text(json.dumps(d, indent=1))
            print(key, n, report["status"], "read", report["read"], "found", report.get("found"), "left out", report.get("left_out_m"), report.get("camera_at"), flush=True)


if __name__ == "__main__":
    main()
