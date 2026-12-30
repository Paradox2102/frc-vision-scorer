"""Write a separate robot tracking or heading review. Never edit an existing replay."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from . import bridge, motion, reconnect, refine, replays, vision


@torch.inference_mode()
def restore_heading(net, yaw, fps):
    """Field yaw in radians at 10 Hz. Keep all observations and longer gaps."""
    if not np.isclose(fps, 10.0) or yaw.ndim != 2 or np.isinf(yaw).any():
        raise ValueError(
            "Expected 10 Hz yaw[frame,robot] in radians with NaN for missing"
        )
    result = yaw.astype(float, copy=True)
    rows = []
    h = motion.HISTORY
    for t in range(yaw.shape[1]):
        observed = np.flatnonzero(np.isfinite(yaw[:, t]))
        for i, j in itertools.pairwise(observed):
            if not 2 <= j - i <= 6 or i < h - 1 or j + h > len(yaw):
                continue
            pair = yaw[np.stack([i - np.arange(h), j + np.arange(h)]), t]
            if np.isfinite(pair).all():
                rows.extend(
                    (k, t, pair, (j - i) / 10, (k - i) / (j - i))
                    for k in range(i + 1, j)
                )
    if rows:
        i, t, pair, dt, u = zip(*rows)
        theta = torch.tensor(np.stack(pair), dtype=torch.float32)
        pred = net.direction(
            theta,
            torch.tensor(dt, dtype=torch.float32),
            torch.tensor(u, dtype=torch.float32),
        ).numpy()
        result[np.array(i), np.array(t)] = np.arctan2(np.sin(pred), np.cos(pred))
    return result


def suggestions(net, linker, grid, vectors):
    frames, teams, xy, visible, segments = grid
    queries = list(reconnect.candidates(visible, segments, frames))
    probs, _, _ = reconnect.predict(linker, net, xy, vectors, queries)
    for (i, j, t, choices, _), p in zip(queries, probs):
        selected = int(p.argmax())
        proposed = teams[choices[selected]] if selected != 3 else ""
        current = teams[t] if t in choices else ""
        yield [
            frames[i],
            frames[j],
            teams[t],
            current,
            proposed,
            round(float(p[selected]), 5),
            int(proposed != current),
        ]


def paths(args):
    snapshot = json.loads(args.input.read_bytes())
    net = motion.load(args.models / "motion.pt")
    grid = replays.arrays(snapshot)
    frames, _, xy, visible, _ = grid
    vectors = None
    if args.video:
        cal = json.loads(args.calibration.read_bytes())["calibration"]
        tiles, mask, _ = replays.crops(
            args.video, cal, frames, xy, visible, snapshot["summary"]["source_fps"]
        )
        encoder = vision.load(args.models / "vision.pt", args.device)
        vectors, _ = vision.predict(encoder, tiles, mask, args.device)
    result = bridge.review(
        snapshot, net, vectors, policy="adjust" if args.policy == "adjust" else "fill"
    )
    if args.policy in ("protected", "learned_fill"):
        result = bridge.refine_snapshot(
            result, refine.load(args.models / "refine.pt"), args.policy
        )
    if args.links:
        rows = list(
            suggestions(net, reconnect.load(args.models / "linker.pt"), grid, vectors)
        )
        with args.links.open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "end_frame",
                    "candidate_frame",
                    "from_team",
                    "saved_return",
                    "proposed_return",
                    "score",
                    "disagreement",
                ]
            )
            w.writerows(rows)
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["paths", "heading"])
    p.add_argument("models", type=Path)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--video", type=Path, help="Matching 1080p main view")
    p.add_argument(
        "--calibration", type=Path, help="Calibration JSON for this match and view"
    )
    p.add_argument(
        "--policy",
        choices=["fill", "adjust", "protected", "learned_fill"],
        default="fill",
    )
    p.add_argument(
        "--links", type=Path, help="CSV of link proposals only. Requires video."
    )
    p.add_argument("--device", default="cpu", help="Appearance encoder device")
    args = p.parse_args()
    if args.output.exists() or (
        args.links
        and (args.links.exists() or args.links.resolve() == args.output.resolve())
    ):
        p.error("Choose separate new output files")
    if args.kind == "heading":
        if args.video or args.calibration or args.links or args.policy != "fill":
            p.error("Video, calibration, links and path policy apply only to paths")
        with np.load(args.input, allow_pickle=False) as a:
            yaw = a["yaw"]
            result = restore_heading(
                motion.load(args.models / "motion.pt"), yaw, float(a["fps"])
            )
            with args.output.open("xb") as f:
                np.savez(
                    f,
                    yaw=result,
                    fps=10.0,
                    recovered=np.isnan(yaw) & np.isfinite(result),
                )
    else:
        if bool(args.video) != bool(args.calibration) or (
            args.links and not args.video
        ):
            p.error("Use --video with --calibration for appearance and link review")
        paths(args)


if __name__ == "__main__":
    main()
