"""Frozen Curie playoff reference split and image extraction on automatic tracks."""

import gzip
import hashlib
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from web.field.calibration import CameraCalibration

from .curie import PANELS, geometry

BASE = Path(".parallax-dev/cur22")
OUT = Path(".parallax-dev/heading/holdout")
BLUE = (3197, 5193, 7028)
SHARED = (166, 5907, 6369)
FINAL = (254, 6800, 8613)
TEAMS = BLUE + SHARED + FINAL
TEST = {"sf13m1": BLUE + SHARED, "f1m1": SHARED + FINAL}
REF = {"sf7m1": BLUE + SHARED, "sf3m1": FINAL, "sf9m1": BLUE, "sf11m1": SHARED + FINAL}
VIEWS = ("main", "corner_left", "corner_right")


def check_split(train, targets):
    if set(train) & set(targets) or set(train.values()) & set(targets.values()):
        raise ValueError("Held-out video in heading references")


def job(m):
    return BASE / "pulled" / f"2026cur_{m}"


def movie(m):
    return Path(f"data/videos/2026cur_{m}.mp4")


def digest(m):
    return (job(m) / "sha").read_text().strip()


def calibration(name, version):
    file = BASE / f"stage/web/uploads/calibration_2026cur_{name}__{version}.json"
    return CameraCalibration.from_json(json.loads(file.read_bytes())["calibration"])


def recording(m):
    if hashlib.sha256(movie(m).read_bytes()).hexdigest() != digest(m):
        raise ValueError("Recording changed")
    d = json.loads((job(m) / "replay/meta.json").read_bytes())
    s = d["summary"]
    if (
        s["stopped"]
        or s["window_labels"]["request_errors"]
        or abs(s["fps"] - 10) > 0.06
        or any(v["status"] != "normal" for v in s["camera_orientation"].values())
    ):
        raise ValueError("Check replay or camera orientation")
    versions = [s["calibration_version"]] + [
        s["corner_calibration"][name]["version_id"] for name in VIEWS[1:]
    ]
    # SF7 has no saved corner calibrations. Use only its main references.
    cams = [
        calibration(name, v)
        for name, v in zip(VIEWS, versions, strict=True)
        if m != "sf7m1" or name == "main"
    ]
    return d, cams


def prepare(m):
    d, cams = recording(m)
    teams = (REF | TEST)[m]
    frames = (
        np.arange(360, 10411, 6)
        if m in TEST
        else np.array([r["frame_num"] for r in d["frames"]])
    )
    xy = np.zeros((len(frames), len(teams), 2))
    known = np.zeros(xy.shape[:2], bool)
    rows = {r["frame_num"]: r for r in d["frames"]}
    with gzip.open(job(m) / "replay/draw.jsonl.gz") as f:
        draw = {
            r["frame_num"]: {k: r[k] for k in ["main", "corners"]}
            for r in map(json.loads, f)
        }
    main = np.zeros_like(known)
    for j, team in enumerate(teams):
        track = []
        for i, f in enumerate(frames):
            for robot in rows.get(f, {}).get("robots", []):
                if (
                    str(robot["team_number"]) != str(team)
                    or robot["state"] != "visible"
                    or not robot.get("field_pos")
                ):
                    continue
                if m in TEST and robot["alliance"] != ("red" if j >= 3 else "blue"):
                    continue
                if not np.all(np.isfinite(robot["field_pos"])):
                    continue
                track.append((f, *robot["field_pos"]))
                known[i, j] = True
                main[i, j] = any(
                    p["slot"] == robot["slot"] and not p.get("ghost")
                    for p in draw[f]["main"]
                )
                break
        t, x, y = np.array(track).T
        xy[:, j] = gaussian_filter1d(
            np.stack([np.interp(frames, t, z) for z in (x, y)], axis=-1), 0.7, axis=0
        )
    tr, az, ok, uv, scale = (
        np.stack(col, 1).reshape(*known.shape, len(cams), *col[0].shape[1:])
        for col in zip(
            *(geometry(cam, xy.reshape(-1, 2), c) for c, cam in enumerate(cams)),
            strict=True,
        )
    )
    support = np.zeros(ok.shape)
    support[:, :, 0] = main
    for i, f in enumerate(frames):
        if f not in draw:
            continue
        for c in range(1, len(cams)):
            for item in draw[f]["corners"][VIEWS[c]]:
                x, y, x2, y2 = item["box"]
                number = re.match(r"^(\d+)", item.get("live_text", ""))
                center = np.array([0.5 * (x + x2), 0.5 * (y + y2)]) + PANELS[c][:2]
                for j, team in enumerate(teams):
                    if not known[i, j] or not ok[i, j, c]:
                        continue
                    if number and int(number[1]) != team:
                        continue
                    if m in TEST and item["alliance"] != ("red" if j >= 3 else "blue"):
                        continue
                    dx, dy = (center - uv[i, j, c]) / scale[i, j, c]
                    if abs(dx) < (0.68 if number else 0.42) and -0.1 < dy < 0.65:
                        support[i, j, c] = max(
                            support[i, j, c], 1.0 if number else 0.65
                        )
    valid = ok & known[..., None] & (support > 0)
    return {
        "frames": frames,
        "teams": teams,
        "xy": xy,
        "bearing": az,
        "valid": valid,
        "uv": uv,
        "scale": scale,
        "support": support,
        "transforms": tr,
    }


def read_samples(m, data, picked):
    samples = np.zeros((*picked.shape, 96, 96, 3), np.uint8)
    tr = data["transforms"].copy()
    tr[..., 1, :] *= 0.5
    cap = cv2.VideoCapture(str(movie(m)))
    if abs(cap.get(5) - 60) > 0.3 or cap.get(3) != 1920 or cap.get(4) != 1080:
        raise ValueError("Unexpected video")
    cursor = 0
    try:
        for i in np.flatnonzero(picked.any((1, 2))):
            f = data["frames"][i]
            while cursor < f:
                cap.grab()
                cursor += 1
            ret, img = cap.read()
            if not ret:
                raise ValueError(f"Missing frame {f}")
            cursor += 1
            for j, c in zip(*np.nonzero(picked[i])):
                x, y, w, h = PANELS[c]
                samples[i, j, c] = cv2.warpAffine(
                    img[y : y + h : 2, x : x + w],
                    tr[i, j, c],
                    (96, 96),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                )
    finally:
        cap.release()
    return samples


def harvest(m):
    if m not in REF:
        raise ValueError("Not a reference match")
    data = prepare(m)
    v = data["valid"]
    n = 60 if m in ("sf7m1", "sf3m1") else 40
    idx = np.array(
        [
            [r[len(r) // 2] for r in np.array_split(np.flatnonzero(v[:, j, 0]), n)]
            for j in range(len(REF[m]))
        ]
    ).T
    j = np.arange(len(REF[m]))
    chosen = np.zeros_like(v)
    chosen[idx, j] = v[idx, j]
    tiles = read_samples(m, data, chosen)[idx, j]
    np.savez(
        OUT / f"{m}.npz",
        images=tiles,
        frames=data["frames"][idx],
        bearing=data["bearing"][idx, j],
        support=data["support"][idx, j],
        valid=v[idx, j],
        teams=REF[m],
        sha=digest(m),
    )
    for k, team in enumerate(REF[m]):
        cv2.imwrite(
            str(OUT / f"{team}-{m}.jpg"),
            np.vstack([np.hstack(row) for row in np.split(tiles[:, k, 0], n // 10)]),
        )
    print(m, tiles.shape, flush=True)


if __name__ == "__main__":
    import sys

    os.umask(0o077)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    check_split({m: digest(m) for m in REF}, {m: digest(m) for m in TEST})
    for m in sys.argv[1:]:
        harvest(m)
