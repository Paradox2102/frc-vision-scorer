"""Whole-match position refinement and optional appearance and linking models."""

import time
from math import dist
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parents[3] / "models/robot_motion"


class Appearance:
    """Embed the same deinterlaced main-camera crops the S4 gallery sees."""

    def __init__(self):
        from scripts.robot_motion import vision
        from web.device import best_device

        self.device = best_device()
        self.net = vision.load(MODELS / "vision.pt", self.device)

    def embed_crops(self, crops):
        import torch

        from scripts.robot_motion.vision import images

        tiles = np.stack(
            [cv2.resize(c, (48, 48), interpolation=cv2.INTER_AREA) for c in crops]
        )
        with torch.inference_mode():
            vectors, _ = self.net(images(torch.from_numpy(tiles).to(self.device)))
        return vectors.cpu().numpy()


def align(snapshot, packed, teams):
    """Map native appearance vectors to their exact fused detections only."""
    by_key = {
        tuple(k): v for k, v in zip(packed["keys"], packed["vectors"], strict=True)
    }
    vectors = np.zeros((len(snapshot["frames"]), 6, 64), dtype=np.float32)
    for i, f in enumerate(snapshot["frames"]):
        for row in f["robots"]:
            source = row.get("source") or ""
            if row["state"] != "visible" or not source.startswith("fused/"):
                continue
            key = f["frame_num"], int(source.split("/")[1])
            if key in by_key:
                vectors[i, teams.index(row["team_number"])] = by_key[key]
    return vectors


def refine_paths(snapshot, info):
    """Correct the delivered paths while retaining all original credit anchors."""
    from scripts.robot_motion import bridge, refine

    start = time.monotonic()
    clock = np.array([f["frame_num"] for f in snapshot["frames"]])
    fps = snapshot["summary"]["source_fps"]
    if len(clock) < 5 or abs(fps / np.median(np.diff(clock)) - 10) > 0.05:
        return snapshot, {
            **info,
            "refiner": "skipped",
            "refiner_reason": "requires 10 Hz paths",
        }
    if len({r["team_number"] for f in snapshot["frames"] for r in f["robots"]}) != 6:
        return snapshot, {
            **info,
            "refiner": "skipped",
            "refiner_reason": "requires six solved teams",
        }
    result = bridge.refine_snapshot(
        snapshot, refine.load(MODELS / "refine.pt"), "protected"
    )
    changed = 0
    for frame in result["frames"]:
        for r in frame["robots"]:
            r["attribution_field_pos"] = r.pop("original_field_pos")
            changed += dist(r["attribution_field_pos"], r["field_pos"]) > 0.0001
    return result, {
        **info,
        "refiner": "paths_only",
        "refined": changed,
        "seconds": round(info["seconds"] + time.monotonic() - start, 4),
    }


def replace_positions(snapshot, packed, enabled):
    """Replace the local three-point filter. Keep the global path assignments."""
    from scripts.robot_motion import bridge, linker, motion, refine

    start = time.monotonic()
    grid = bridge.arrays(snapshot)
    frames, teams, xy, visible, _ = grid
    if (
        len(frames) < 5
        or abs(snapshot["summary"]["source_fps"] / np.median(np.diff(frames)) - 10)
        > 0.05
    ):
        raise ValueError("Learned path replacement requires 10 Hz paths")
    info = {"status": "disabled", "added": 0}
    if enabled:
        vectors = align(snapshot, packed, teams)
        net = motion.load(MODELS / "motion.pt")
        gate = linker.load(MODELS / "linker.pt")
        trials = bridge.infer(
            net,
            xy,
            visible,
            bridge.inference_clock(snapshot, frames),
            vectors,
            linker=gate,
        )
        before = sum(len(f["robots"]) for f in snapshot["frames"])
        # Keep the original linear interpolation when the network abstains.
        current = bridge.apply(snapshot, grid, trials, "adjust")
        adjusted = 0
        for f in current["frames"]:
            for r in f["robots"]:
                if "original_field_pos" in r:
                    r["source"] = "learned_interpolation"
                    r["linear_field_pos"] = r.pop("original_field_pos")
                    adjusted += 1
        snapshot = current
        info.update(
            status="complete",
            added=sum(len(f["robots"]) for f in current["frames"]) - before,
            linked_estimates=adjusted,
            trial_gaps=len(trials),
            matched_vectors=int(np.any(vectors, axis=-1).sum()),
        )
    result = bridge.refine_snapshot(
        snapshot, refine.load(MODELS / "refine.pt"), "protected"
    )
    info.update(seconds=round(time.monotonic() - start, 4), refiner="protected")
    return result, info
