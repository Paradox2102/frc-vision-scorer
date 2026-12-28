"""Additional real-match templates and a pose-balanced Curie training archive."""

import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from web.field.calibration import CameraCalibration

from .curie import ROOT, TEAM, geometry, positions

DEST = ROOT / "v2"
EXTRA = {30: 3128, 92: 6773, 46: 2637, 40: 2724, 69: 6497, 106: 6773, 124: 2637}


def harvest(q, team):
    root = Path(".parallax-dev/cur22")
    game = f"2026cur_qm{q}"
    job = root / "pulled" / game
    video = Path(f"data/videos/{game}.mp4")
    if (
        hashlib.sha256(video.read_bytes()).hexdigest()
        != (job / "sha").read_text().strip()
    ):
        raise ValueError("wrong video")
    replay = json.loads((job / "replay/meta.json").read_bytes())
    s = replay["summary"]
    if s["stopped"] or s["window_labels"]["request_errors"]:
        raise ValueError("incomplete tracking")
    version = s["calibration_version"]
    config = root / f"stage/web/uploads/calibration_2026cur_main__{version}.json"
    cal = CameraCalibration.from_json(json.loads(config.read_bytes())["calibration"])
    frames = np.array([f["frame_num"] for f in replay["frames"]])
    xy, ok = positions(frames, team, replay["frames"], False)
    tr, az, valid, _, scale = geometry(cal, xy, 0)
    good = np.flatnonzero(valid & ok)
    # Prefer a clear pose in each interval, without sampling a single long stop repeatedly.
    n = 80 if team in (6773, 2637) else 50
    idx = np.array([r[len(r) // 2] for r in np.array_split(good, n)])
    cap = cv2.VideoCapture(str(video))
    if abs(cap.get(5) - s["fps"] * 6) > 0.1:
        raise ValueError("unsupported fps")
    cursor = 0
    gallery = []
    for i in idx:
        while cursor < frames[i]:
            cap.grab()
            cursor += 1
        ret, frame = cap.read()
        if not ret:
            raise ValueError("missing frame")
        cursor += 1
        m = tr[i].copy()
        m[1] *= 0.5
        gallery.append(
            cv2.warpAffine(
                frame[:703:2],
                m,
                (96, 96),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            )
        )
    cap.release()
    np.savez(
        DEST / f"gallery{q}.npz",
        frames=frames[idx],
        tiles=gallery,
        team=team,
        bearing=az[idx],
        scale=scale[idx],
    )
    sheet = np.vstack([np.hstack(gallery[k : k + 10]) for k in range(0, n, 10)])
    cv2.imwrite(str(DEST / f"gallery{q}.jpg"), sheet)
    print(team, q, n, flush=True)


def build():
    """Sample each team's four viewing sectors and both low/high visible ball counts."""
    with np.load(ROOT / "views.npz") as base:
        cols = {k: list(base[k]) for k in base.files}
    galleries = {}
    with Path(__file__).with_name("refine_views.csv").open() as src:
        for row in csv.DictReader(src):
            q = int(row["qm"])
            if q == 8 or EXTRA[q] != int(row["team"]):
                raise ValueError("unexpected reference team")
            if q not in galleries:
                with np.load(DEST / f"gallery{q}.npz") as f:
                    galleries[q] = dict(f)
            d = galleries[q]
            (index,) = np.flatnonzero(d["frames"] == int(row["frame"]))
            cols["tiles"].append(
                cv2.resize(d["tiles"][index], (64, 64), interpolation=cv2.INTER_AREA)
            )
            cols["team"].append(TEAM.index(EXTRA[q]))
            cols["angle"].append(np.deg2rad(float(row["view_degrees"])))
            cols["quality"].append(1.0)
            cols["weight"].append(1.2)
    batch = {k: np.array(v) for k, v in cols.items()}
    # A crop can contain balls on the carpet. This is a sampling proxy, not a true load label.
    b, g, r = batch["tiles"][:, 16:43, 16:48].astype(float).transpose(3, 0, 1, 2)
    load_fraction = ((r > 130) & (g > 100) & (r - b > 55) & (g - b > 38)).mean((1, 2))
    sector = np.floor((np.degrees(batch["angle"]) + 45) % 360 / 90).astype(int)
    positive = batch["quality"] > 0
    for j in range(len(TEAM)):
        use = (batch["team"] == j) & positive
        loaded = load_fraction > np.median(load_fraction[use])
        group = 2 * sector + loaded
        counts = np.bincount(group[use], minlength=8)
        print(TEAM[j], counts)
        batch["weight"][use] *= np.clip(
            np.sqrt(counts.mean() / counts[group[use]]), 0.70, 1.8
        )
    for k in ("angle", "quality", "weight"):
        batch[k] = batch[k].astype(np.float32)
    np.savez_compressed(DEST / "views.npz", **batch)


if __name__ == "__main__":
    import sys

    os.umask(0o077)
    cv2.setNumThreads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    if "--harvest" in sys.argv:
        for q, team in EXTRA.items():
            harvest(q, team)
    build()
