"""Compare frozen generic heading networks on fresh Curie QM8 whole-match paths.

This is a separate diagnostic, after the final WebSocket result. No orientation
labels or hand-marked positions enter crop extraction or temporal decoding.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from scripts.heading import curie, decoder, predict, prepare
from scripts.lineup.matched import check, read
from scripts.robot_motion import data, grid, replays, rotation, vision

from .full_runs import ARMS, audit_run, write


def crop_pairs(frames, xy, keep):
    cam = curie.cameras()[0]
    panel = SimpleNamespace(
        centre=cam.camera_center,
        project=lambda points: cam.project_checked(points, margin_px=None),
        panel=curie.PANELS[0],
    )
    boxes = np.zeros((*keep.shape, 4), int)
    boxes[keep] = np.rint(replays.projected_boxes(xy[keep], vars(cam))).astype(int)
    rgb = np.zeros((*keep.shape, prepare.SIDE, prepare.SIDE, 3), np.uint8)
    small = np.zeros((*keep.shape, data.SIDE, data.SIDE, 3), np.uint8)
    angle = np.zeros(keep.shape)
    cap = cv2.VideoCapture(
        str(curie.SOURCE), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2]
    )
    current = -1
    try:
        check(abs(cap.get(5) - 60) < 0.1, "Wrong Curie sample rate")
        for i, frame in enumerate(frames):
            while current < frame:
                check(cap.grab(), "Missing source frame")
                current += 1
            if not keep[i].any():
                continue
            ok, pixels = cap.retrieve()
            check(ok, "Curie decode failed")
            rgb[i, keep[i]], angle[i, keep[i]] = prepare.crops(
                pixels, panel, xy[i, keep[i]]
            )
            for t in np.flatnonzero(keep[i]):
                tile = data.square(pixels, boxes[i, t])
                if tile is None:
                    keep[i, t] = False
                else:
                    small[i, t] = tile
    finally:
        cap.release()
    return rgb, angle, small, boxes


def predict_pair(frames, xy, keep, root, device):
    rgb, bearing, small, boxes = crop_pairs(frames, xy, keep)
    current = np.mean(
        [
            predict.infer(rgb, bearing, keep, root / f"rgb-{seed}.npz", False, device)
            for seed in (41, 42)
        ],
        axis=0,
    )
    net = vision.load("models/robot_motion/vision.pt", device)
    _, head = vision.predict(net, small, keep, device)
    new = np.zeros_like(current)
    view = vision.bearing(boxes, False)
    for order, col, k in [(1, 0, 0), (4, 2, 2)]:
        new[..., col] = (head[..., k] + 1j * head[..., k + 1]) * np.exp(
            1j * order * view
        )
    for model, obs in [("rgb_pair", current), ("vision", new)]:
        yaw = np.zeros(keep.shape)
        for ids in np.split(
            np.arange(len(frames)), np.flatnonzero(np.diff(frames) != 6) + 1
        ):
            yaw[ids], _ = decoder.smooth(obs[ids])
        yield model, yaw


def evaluate(folder, arm, root, device):
    row, context, _ = audit_run(folder, "2026cur_qm8", arm)
    check(context["calibration"] == curie.VERSIONS[0], "Different Curie camera")
    paths = read(folder / "whole_match.json")
    frames, teams, xy, _, _ = grid.arrays(paths)
    keep = np.isfinite(xy).all(-1)
    predictions = list(predict_pair(frames, xy, keep, root, device))
    with np.load(root / "cur8/v3/bumper-poses.npz") as a:
        start = int(a["start"])
        roster = [teams.index(str(t)) for t in a["teams"]]
    _, _, _, idx, j, truth, _ = next(rotation.real(root))
    targets = start + idx * 2
    team = np.array(roster)[j]
    # Interpolate only within a six-source-frame analysis interval. At
    # exact timestamps a single position suffices. Never span a clock cut.
    lo = np.searchsorted(frames, targets, side="right") - 1
    hi = np.searchsorted(frames, targets)
    check(lo.min() >= 0 and hi.max() < len(frames), "Turn checks outside clock")
    ok = keep[lo, team] & keep[hi, team] & (frames[hi] - frames[lo] <= 6)
    for model, yaw in predictions:
        a, b = yaw[lo, team], yaw[hi, team]
        pred = a + np.angle(np.exp(1j * (b - a))) * (targets - frames[lo]) / 6
        err = np.rad2deg(decoder.error(pred[ok], truth[ok]))
        yield {
            "match": row["match"],
            "arm": arm,
            "model": model,
            "checks": len(idx),
            "covered": int(ok.sum()),
            "within15": int((err <= 15).sum()),
            "over45": int((err >= 45).sum()),
            "median_deg": round(float(np.median(err)), 2),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", default=Path(".parallax-dev/heading"), type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    records = []
    for arm in args.arms:
        for row in evaluate(
            args.archive / f"2026cur_qm8-{arm}", arm, args.reference, args.device
        ):
            print(row, flush=True)
            records.append(row)
    write(args.out, records)


if __name__ == "__main__":
    main()
