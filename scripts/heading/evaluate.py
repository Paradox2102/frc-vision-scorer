"""Compare square-only controls with pixel estimates, keeping abstentions in coverage."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.heading.decoder import anchored, error, nearest_front, smooth
from scripts.heading.prepare import DEV, STRESS, TEST


def metrics(truth, prediction):
    """All counts refer to the input population. Errors condition on finite predictions."""
    delta = np.rad2deg(error(prediction, truth))
    finite = np.isfinite(delta)
    folded = np.rad2deg(error(prediction, truth, 4))
    n = finite.sum()
    return {
        "total": len(delta),
        "reported": n,
        "within15": (delta <= 15).sum(),
        "correct": (delta < 45).sum(),
        "quarter": ((delta >= 45) & (delta < 135)).sum(),
        "opposite": (delta >= 135).sum(),
        "med_deg": round(float(np.median(delta[finite])), 2) if n else "",
        "med_axis_deg": round(float(np.median(folded[finite])), 2) if n else "",
    }


def first_anchor(phase, truth, visible):
    """Oracle control. Only the first visible sample gives a directed angle."""
    estimate = np.full_like(truth, np.nan)
    for j, mask in enumerate(visible.T):
        if mask.any():
            estimate[mask, j] = anchored(phase[mask, j], truth[mask, j][0])
    return estimate


def gap_masks(visible):
    """First observed sample after an internal gap, plus its previous observation."""
    before = np.zeros_like(visible)
    after = np.zeros_like(visible)
    for j, mask in enumerate(visible.T):
        times = np.flatnonzero(mask)
        gap = np.diff(times) > 1
        before[times[:-1][gap], j] = True
        after[times[1:][gap], j] = True
    return before, after


def reference_offset(estimate, truth, visible, count):
    """Simulate a reviewer labeling one or three poses in the first 20 seconds.

    Pick the middle of each equal-count slice of visible, reported samples.
    Only a fixed multiple of 90 degrees may be learned for each robot.
    """
    offsets = np.full(estimate.shape[1], np.nan)
    for j in range(len(offsets)):
        indices = np.flatnonzero(visible[:200, j] & np.isfinite(estimate[:200, j]))
        if len(indices) < count:
            continue
        refs = [part[len(part) // 2] for part in np.array_split(indices, count)]
        residual = truth[refs, j] - estimate[refs, j]
        vote = np.exp(1j * residual).sum()
        if abs(vote) > 1e-6:
            offsets[j] = np.rint(np.angle(vote) / (np.pi / 2)) * (np.pi / 2)
    return offsets


def main_support(archive, q, frames, positions):
    """Is there an actual main-view box within 0.5 m of the reported track?

    The test uses the archived trace only. A nearby box could be another robot.
    """
    key = f"2026woven{q}_qm{q}"
    folder = archive / "corner-holdout-dec20"
    trace = (folder / "results" / f"base-{key}" / "trace.json").read_bytes()
    info = json.loads((folder / "solved" / key / "inputs.json").read_bytes())
    if hashlib.sha256(trace).hexdigest() != info["hashes"]["trace"]:
        raise ValueError("incorrect detection trace")
    supported = np.zeros(positions.shape[:2], dtype=bool)
    for i, (f, record) in enumerate(zip(frames, json.loads(trace), strict=True)):
        if record["frame"] != f:
            raise ValueError("incorrect detection clock")
        boxes = [
            r["pos"]
            for r in record["raw"].get("main", [])
            if r["has_box"] and r.get("pos")
        ]
        if boxes:
            distances = np.linalg.norm(positions[i, :, None] - np.array(boxes), axis=-1)
            supported[i] = distances.min(axis=1) < 0.5
    return supported


def rows(directory, q, threshold, archive=None):
    d = np.load(directory / f"qm{q}.npz")
    p = np.load(directory / f"pred{q}.npz")
    truth, xy, visible = d["heading"], d["positions"], d["visible"] >= 0.5
    before, after = gap_masks(visible)
    all_rows = []

    def add(name, estimate, subset=visible, group="main"):
        all_rows.append(
            dict(
                match=q,
                group=group,
                method=name,
                **metrics(truth[subset], estimate[subset]),
            )
        )

    # In these controls the perfect axis comes from the label modulo 90 degrees.
    phase = np.angle(np.exp(4j * truth)) / 4
    for step in (1, 2):
        sampled = np.zeros_like(visible)
        sampled[::step] = True
        for uninterrupted in (True, False):
            mask = sampled if uninterrupted else visible & sampled
            a = first_anchor(phase, truth, mask)
            tag = "dense" if uninterrupted else "gaps"
            add(f"oracle-{tag}-{10 // step}Hz", a, visible & sampled)
    previous = np.full_like(truth, np.nan)
    previous.T[after.T] = truth.T[before.T]
    add("last-visible", previous, after, "returns")
    # Use exact centre velocities even when the robot has just left occlusion.
    velocity = np.gradient(xy[0], 0.1, axis=0)
    moving = visible & (np.linalg.norm(velocity, axis=-1) >= 0.5)
    course = np.arctan2(velocity[..., 1], velocity[..., 0])
    add("oracle-motion", nearest_front(phase, course), moving, "moving")

    for i, source in enumerate(("exact", "replay")):
        available = np.isfinite(xy[i]).all(axis=-1)
        rgb = p["rgb"][i]
        direct = np.where(available, np.angle(rgb[..., 0]), np.nan)
        if not i:
            # Isolate branch selection given a perfect axis and each visual cue.
            for kind in ("mask", "rgb"):
                cue = np.angle(p[kind][0, ..., 0])
                add(kind + "-oracle-axis", nearest_front(phase, cue))
            add(
                "measured-gaps-10Hz",
                first_anchor(np.angle(rgb[..., 2]) / 4, truth, visible),
            )
        add(source + "-direct", direct)
        for kind in ("mask", "rgb"):
            moments = p[kind][i]
            est, score = smooth(moments)
            est = np.where(available, est, np.nan)
            name = f"{source}-{kind}"
            add(name, est)
            if kind != "rgb":
                continue
            add(name, est, after, "returns")
            add(name, est, ~visible, "hidden")
            add(name, est, moving, "moving")
            if source == "replay":
                # Test a fixed robot-specific front convention on later frames.
                later = visible & (np.arange(len(truth))[:, None] >= 200)
                add(name, est, later, "after20")
                for count in (1, 3):
                    offset = reference_offset(est, truth, visible, count)
                    add(f"refs-{count}", est + offset, later, "after20")
            for j, team in enumerate(d["teams"]):
                add(name, est, visible & (np.arange(truth.shape[1]) == j), str(team))
            # A gate evaluated independently of the simulator visibility label.
            gated = np.where(score >= threshold, est, np.nan)
            add(name + "-gated", gated)
            add(name + "-gated", gated, ~visible, "hidden")
            add(name + "-gated", gated, after, "returns")
            if source == "replay":
                all_frames = np.ones_like(visible)
                add(name, est, all_frames, "all")
                add(name + "-gated", gated, all_frames, "all")
                miss = np.linalg.norm(xy[i] - xy[0], axis=-1)
                add(name, est, visible & (miss >= 1), "off-by-1m")
                if archive is not None:
                    supported = main_support(archive, q, d["frames"], xy[i])
                    filtered = np.where(supported, gated, np.nan)
                    for group, select in (
                        ("all", all_frames),
                        ("main", visible),
                        ("hidden", ~visible),
                        ("returns", after),
                    ):
                        add(name + "-supported", filtered, select, group)
            if q in DEV:
                for cut in (0.8, 0.9, 0.95, 0.98, 0.99, 0.995):
                    add(
                        f"{name}-{cut}",
                        np.where(score >= cut, est, np.nan),
                        visible,
                        "dev",
                    )
    return all_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument(
        "--archive", type=Path, help="include the main-camera box check"
    )
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    matches = DEV if args.dev else DEV + TEST + STRESS
    results = [
        row
        for q in matches
        for row in rows(args.directory, q, args.threshold, args.archive)
    ]
    with (args.directory / ("dev.csv" if args.dev else "scores.csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
