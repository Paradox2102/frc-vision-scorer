"""Extract synchronized real views for the Curie Q8 heading study."""

import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from web.field import store
from web.field.ground_truth import video_fingerprint

ROOT = Path(".parallax-dev/heading/cur8")
TEAM = (3128, 6773, 2637, 2724, 6497)
OTHER = (50, 56, 18, 16, 57)
PANELS = ((0, 0, 1920, 703), (0, 703, 960, 377), (960, 703, 960, 377))
VERSIONS = (
    "20261107-123640-609878",
    "20261111-193547-402799",
    "20261111-193631-107280",
)
SOURCE = Path("data/videos/2026cur_qm8.mp4")


def cameras():
    return [
        next(
            v["calibration"]
            for v in store.load_versions("2026cur", name)
            if v["version_id"] == version
        )
        for name, version in zip(
            ("main", "corner_left", "corner_right"), VERSIONS, strict=True
        )
    ]


def interpolate(times, rows):
    f, x, y = np.array(rows).T
    return np.stack([np.interp(times, f, v) for v in (x, y)], -1)


def positions(times, team, path, use_labels):
    # Positions are a supplied input to the real-video heading test.
    tracked = [
        (s["frame_num"], *r["field_pos"])
        for s in path
        for r in s["robots"]
        if str(r["team_number"]) == str(team)
        and r.get("field_pos")
        and (use_labels or r["state"] == "visible")
    ]
    xy = interpolate(times, tracked)
    dist = np.abs(times[:, None] - np.array(tracked)[:, 0]).min(1)
    if use_labels:
        data = json.loads(
            Path(f"data/eval/ground_truth/2026cur_qm8/{team}.json").read_bytes()
        )
        if data["video"]["fingerprint"] != video_fingerprint(SOURCE):
            raise ValueError("video mismatch")
        marks = [
            (r["frame"], *r["field_xy"]) for r in data["keyframes"] if r.get("field_xy")
        ]
        # Use reviewed positions throughout the annotated interval, including estimates.
        inside = (times >= marks[0][0]) & (times <= marks[-1][0])
        xy[inside] = interpolate(times, marks)[inside]
        dist[inside] = 0
    return gaussian_filter1d(xy, 0.70, axis=0), dist <= 6


def geometry(cal, xy, view, side=96, *, panel=None):
    """Project a local 1.8 m camera-facing square without using a heading."""
    x, y, w, h = PANELS[view] if panel is None else panel
    center = np.column_stack([xy, np.full(len(xy), 0.37)])
    ray = center - cal.camera_center
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    right = np.cross(ray, [0, 0, 1])
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    down = np.cross(ray, right)
    corners = np.stack([center, center + 0.04 * right, center + 0.04 * down], axis=1)
    uv, valid = cal.project_checked(corners, margin_px=None)
    uv = uv.reshape(-1, 3, 2)
    step = (uv[:, 1:] - uv[:, :1]) * (1.8 / side / 0.04)
    origin = uv[:, 0] - 0.5 - ((side - 1) / 2) * step.sum(1)
    transforms = np.concatenate([step, origin[:, None]], axis=1).transpose(0, 2, 1)
    u, v = uv[:, 0].T
    scale = np.linalg.norm(step[:, 0], axis=-1) * side / 1.8
    usable = (
        valid.reshape(-1, 3).all(axis=1)
        & (u > 8)
        & (u < w - 8)
        & (v > 0)
        & (v < h)
        & (scale > 46)
        & (scale < 420)
    )
    return (
        transforms,
        np.arctan2(right[:, 1], right[:, 0]),
        usable,
        uv[:, 0] + [x, y],
        scale,
    )


def extract(q):
    key = f"2026cur_qm{q}"
    video = Path(f"data/videos/{key}.mp4")
    run = Path(f".parallax-dev/cur22/pulled/{key}")
    if (
        hashlib.sha256(video.read_bytes()).hexdigest()
        != (run / "sha").read_text().strip()
    ):
        raise ValueError("recording does not match replay")
    replay = json.loads((run / "replay/meta.json").read_bytes())
    s = replay["summary"]
    if (
        s["stopped"]
        or s["window_labels"]["request_errors"]
        or s["calibration_version"] != VERSIONS[0]
    ):
        raise ValueError("check replay or calibration")
    if q == 8:
        times = np.arange(360, 10411, 6)
        teams = TEAM
        path = json.loads(
            Path(
                ".parallax-dev/hindsight/unseen-dec20/corners/recover/2026cur_qm8.json"
            ).read_bytes()
        )["frames"]
    else:
        times = np.array([f["frame_num"] for f in replay["frames"]])
        teams = (TEAM[OTHER.index(q)],)
        path = replay["frames"]
    xyz, ok = zip(*(positions(times, t, path, q == 8) for t in teams))
    xy = np.stack(xyz, 1)
    ok = np.stack(ok, 1)
    views = cameras()[: 3 if q == 8 else 1]
    transforms, bearing, valid, uv, scale = [
        np.stack(col, 1).reshape(len(times), len(teams), len(views), *col[0].shape[1:])
        for col in zip(
            *(geometry(cal, xy.reshape(-1, 2), v) for v, cal in enumerate(views))
        )
    ]
    valid &= ok[..., None]
    samples = np.zeros((*valid.shape, 96, 96, 3), np.uint8)
    cap = cv2.VideoCapture(str(video))
    if abs(cap.get(5) - 60) > 0.1 or cap.get(3) != 1920 or cap.get(4) != 1080:
        raise ValueError("unexpected clock or dimensions")
    cap.set(1, int(times[0]))
    cursor = times[0]
    for i, f in enumerate(times):
        while cursor < f:
            cap.grab()
            cursor += 1
        ret, frame = cap.read()
        if not ret:
            raise ValueError(f"frame {f}")
        cursor += 1
        # Single interlaced field, sampled on the original grid.
        for j, v in zip(*np.where(valid[i])):
            x, y, w, h = PANELS[v]
            tile = frame[y : y + h : 2, x : x + w]
            tr = transforms[i, j, v].copy()
            tr[1] *= 0.5
            samples[i, j, v] = cv2.warpAffine(
                tile, tr, (96, 96), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            )
    cap.release()
    np.savez(
        ROOT / f"q{q}.npz",
        images=samples,
        xy=xy,
        frames=times,
        bearing=bearing,
        valid=valid,
        uv=uv,
        scale=scale,
    )
    print(q, len(times), valid.sum((0, 1)), flush=True)


if __name__ == "__main__":
    import sys

    os.umask(0o077)
    cv2.setNumThreads(1)
    ROOT.mkdir(exist_ok=True, parents=True)
    for number in map(int, sys.argv[1:]):
        extract(number)
