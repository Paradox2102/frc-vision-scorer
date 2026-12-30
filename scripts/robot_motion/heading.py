"""Re-crop each robot from the video and re-run the same frozen heading networks."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from scripts.heading import predict, prepare
from scripts.heading.decoder import error, smooth
from scripts.lineup.matched import read
from scripts.manta_sim_truth import sim_cameras

from . import bridge, motion, refine
from .association import write


def positions(snapshot, teams, frames):
    clock, names, xy, _, _ = bridge.arrays(snapshot)
    if not np.array_equal(clock, frames):
        raise ValueError("Incompatible source frames")
    return xy[:, [names.index(str(t)) for t in teams]]


def recrop(video, calibration, camera, frames, xy, weights, device):
    present = np.isfinite(xy).all(-1)
    tiles = np.zeros((*present.shape, 64, 64, 3), np.uint8)
    bearing = np.zeros(present.shape)
    cap = cv2.VideoCapture(str(video))
    try:
        current = -1
        for i, n in enumerate(frames):
            while current < n:
                if not cap.grab():
                    raise OSError(video)
                current += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise OSError(video)
            ok = present[:, i]
            if ok.any():
                tiles[:, i][ok], bearing[:, i][ok] = prepare.crops(
                    frame, camera, xy[:, i][ok], calibration=calibration
                )
    finally:
        cap.release()
    return np.mean(
        [
            predict.infer(
                tiles, bearing, present, weights / f"rgb-{s}.npz", False, device
            )
            for s in (41, 42)
        ],
        axis=0,
    )


def evaluate(key, root, archive, weights, device):
    folder = archive / f"qm{key}"
    paths = archive / f"solved/2026woven{key}_qm{key}"
    snapshot = read(paths / "paths.json")
    with np.load(weights / f"qm{key}.npz", allow_pickle=False) as a:
        frames = a["frames"]
        teams = a["teams"]
        base = positions(snapshot, teams, frames)
        np.testing.assert_allclose(base, a["positions"][1], atol=1e-5)
    prepare.replay_positions(paths, folder / "video.mp4", list(teams), frames)
    grid = bridge.arrays(snapshot)
    filled = bridge.apply(
        snapshot,
        grid,
        bridge.infer(motion.load(root / "models/motion.pt"), grid[2], grid[3], grid[0]),
    )
    denoised = bridge.refine_snapshot(filled, refine.load(root / "models/refine.pt"))
    guarded = bridge.refine_snapshot(
        filled, refine.load(root / "models/refine.pt"), "protected"
    )
    methods = ["original", "fill", "learned_fill", "protected"]
    xy = np.stack(
        [
            base,
            positions(filled, teams, frames),
            positions(denoised, teams, frames),
            positions(guarded, teams, frames),
        ]
    )
    data = read(folder / "aligned/truth-1080p30.json")
    cam = sim_cameras(data)["main"]
    panel = next(s for s in data["projection"]["panels"] if s["camera"] == "main")
    cues = recrop(
        folder / "video.mp4", panel.get("calibration"), cam, frames, xy, weights, device
    )
    np.savez(root / f"head-{key}.npz", moments=cues, xy=xy)
    with np.load(weights / f"qm{key}.npz", allow_pickle=False) as a:
        visible = a["visible"] >= 0.5
        truth = a["heading"]
        origin = a["positions"][0]
    for i, method in enumerate(methods):
        angle, _ = smooth(cues[i])
        mask = visible & np.isfinite(xy[i]).all(-1)
        dist = np.linalg.norm(xy[i] - origin, axis=-1)
        deg = np.degrees(error(angle[mask], truth[mask]))
        row = {
            "match": key,
            "method": method,
            "visible": int(visible.sum()),
            "reported": int(mask.sum()),
            "within_1m": int((mask & (dist <= 1)).sum()),
            "within_15": int((deg <= 15).sum()),
            "correct_side": int((deg < 45).sum()),
            "wrong_side": int((deg >= 45).sum()),
            "opposite": int((deg >= 135).sum()),
            "median_deg": round(float(np.median(deg)), 2),
        }
        print(row, flush=True)
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument(
        "--archive",
        type=Path,
        default=Path(".parallax-dev/hindsight/corner-holdout-dec20"),
    )
    p.add_argument("--weights", type=Path, default=Path(".parallax-dev/heading"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    cv2.setNumThreads(1)
    write(
        a.csv,
        [
            row
            for key in (116, 118, 121)
            for row in evaluate(key, a.root, a.archive, a.weights, a.device)
        ],
    )
