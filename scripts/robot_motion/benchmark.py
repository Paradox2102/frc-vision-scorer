"""Compare learned gap recovery and interpolation on frozen, hand-tracked B1 replays."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.lineup.matched import MATCHES, job, outcomes, read, summarize
from web.field.gt_scoring import replay_from_meta, score_match

from . import association, bridge, motion, refine
from .association import write


def run(key, root, archive, net):
    _, _, (rt, _) = job(key + "-routine", key, archive)
    docs = [
        read(p) for p in sorted((Path("data/eval/ground_truth") / key).glob("*.json"))
    ]
    snapshot = read(archive / f"{key}-routine/whole_match.json")
    vectors = association.vectors(root, archive, key)
    grid = bridge.arrays(snapshot)
    frames, _, xy, visible, _ = grid
    start = perf_counter()
    trials = bridge.infer(net, xy, visible, frames, vectors)
    elapsed = perf_counter() - start

    adjuster = refine.load(root / "models/refine.pt")
    refs = {}
    for name in [
        "original",
        "linear",
        "motion",
        "adjust",
        "fill",
        "motion_only_fill",
        "gaussian",
        "coasts",
        "learned",
        "high_risk",
        "learned_fill",
        "protected",
    ]:
        if name == "original":
            current = snapshot
        elif name in ("learned", "high_risk", "coasts", "gaussian"):
            current = bridge.refine_snapshot(snapshot, adjuster, name)
        elif name in ("learned_fill", "protected"):
            current = bridge.refine_snapshot(
                bridge.apply(snapshot, grid, trials, "fill"), adjuster, name
            )
        elif name == "motion_only_fill":
            current = bridge.review(snapshot, net)
        else:
            current = bridge.apply(snapshot, grid, trials, name)
        pred = replay_from_meta(current, src_fps=rt.src_fps, fingerprint=rt.fingerprint)
        if not np.array_equal(rt.frame_nums, pred.frame_nums):
            raise ValueError("Replay clock changed")
        if name == "original":
            np.testing.assert_allclose(pred.xy, rt.xy)
        if name in ("adjust", "fill", "motion_only_fill", "protected", "learned_fill"):
            (root / f"{key}-{name}.json").write_text(
                json.dumps(current, allow_nan=False)
            )
        measured = dict(current)
        measured["frames"] = [
            {**f, "robots": [r for r in f["robots"] if r["state"] == "visible"]}
            for f in current["frames"]
        ]
        visible_pred = replay_from_meta(
            measured, src_fps=rt.src_fps, fingerprint=rt.fingerprint
        )
        for radius in [1.0, 0.5]:
            measured_report = score_match(
                docs, visible_pred, details=True, match_key=key, match_radius_m=radius
            )
            if measured_report["warnings"]:
                raise ValueError(measured_report["warnings"])
            points = outcomes(measured_report)
            measured_counts = summarize(
                points, refs.setdefault(("visible", radius), points), rt.src_fps
            )["counts"]
            report = score_match(
                docs, pred, details=True, match_key=key, match_radius_m=radius
            )
            if report["warnings"]:
                raise ValueError(report["warnings"])
            samples = outcomes(report)
            detail = summarize(samples, refs.setdefault(radius, samples), rt.src_fps)
            counts = detail["counts"]
            (root / f"{key}-{name}-{radius}.json").write_text(json.dumps(detail))
            yield {
                "match": key,
                "policy": name,
                "metres": radius,
                "correct": counts[0],
                "wrong": counts[1],
                "unknown": counts[2],
                "miss": counts[3],
                "longest_wrong_s": max(
                    [0] + [row[4] * 0.25 for row in detail["wrong"]]
                ),
                "new_wrong": sum(
                    c[4] == "wrong" and c[2] != "wrong" for c in detail["changed"]
                ),
                "measured_correct": measured_counts[0],
                "measured_wrong": measured_counts[1],
                "measured_miss": measured_counts[3],
                "link_ms": round(elapsed * 1e3, 1) if name == "fill" else "",
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("csv", type=Path)
    args = p.parse_args()
    net = motion.load(args.root / "models/motion.pt")
    rows = []
    for key in MATCHES:
        rows.extend(run(key, args.root, args.archive, net))
        print("completed", key, flush=True)
    write(args.csv, rows)
    for radius in [1, 0.5]:
        for name in dict.fromkeys(r["policy"] for r in rows):
            group = [r for r in rows if r["metres"] == radius and r["policy"] == name]
            print(
                radius,
                name,
                *[
                    sum(r[k] for r in group)
                    for k in ("correct", "wrong", "miss", "new_wrong")
                ],
            )
