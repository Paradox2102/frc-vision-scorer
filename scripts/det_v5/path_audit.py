"""Audit final centre correction and hypothetical same-team gap estimates.

Use a completed replay and its exact source video. Estimates are diagnostic
only. They never enter the replay or compete with real rows for a GT match.
"""

import argparse
import json
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import score_ground_truth as gt
from scripts.showcase_accuracy import gt_run_metrics
from web.field.gt_scoring import gt_track, pipeline_at, replay_from_meta
from web.field.output_push import unpush_meta


def anchors(frames):
    """Index unique visible positions. Ambiguous or coasting names break a gap."""
    by_team = defaultdict(dict)
    for frame in frames:
        fn = frame["frame_num"]
        for row in frame.get("robots", []):
            if not row.get("team_number") or not row.get("field_pos"):
                continue
            points = by_team[str(row["team_number"])]
            if fn in points or row.get("state") != "visible":
                points[fn] = None
            else:
                points[fn] = np.asarray(row["field_pos"], dtype=float)
    return {team: (sorted(values), values) for team, values in by_team.items()}


def estimate(index, t, fps, ranges):
    times, points = index
    i = bisect_left(times, t)
    if not i or i == len(times) or times[i] == t:
        return None
    a, b = times[i - 1 : i + 1]
    seconds = (b - a) / fps
    if seconds > 12 or not any(lo <= a < b <= hi for lo, hi in ranges):
        return None
    p, q = points[a], points[b]
    if p is None or q is None or np.linalg.norm(p - q) > 5 * seconds + 0.5:
        return None
    return seconds, p + (q - p) * ((t - a) / (b - a))


def residuals(errors):
    e = np.array(errors)
    return {
        "n": len(e),
        "mean_xy_m": e.mean(axis=0).round(4).tolist(),
        "mean_m": float(np.linalg.norm(e, axis=1).mean()),
    }


def audit(meta_path, video, match, gt_dir):
    meta = json.loads(meta_path.read_bytes())
    rt = gt.load_replay({"source_video_path": str(video)}, meta_path=meta_path)
    edge = replay_from_meta(unpush_meta(meta), src_fps=rt.src_fps)
    docs = [d for d in gt.list_gt(match, gt_dir) if d.get("keyframes")]
    if (
        not docs
        or not rt.fingerprint
        or any(d["video"]["fingerprint"] != rt.fingerprint for d in docs)
    ):
        raise ValueError("Need ground truth for this exact video")
    tracks = {tr.team: tr for tr in (gt_track(d, rt) for d in docs)}
    index = anchors(meta["frames"])
    results, gaps = {}, defaultdict(list)
    for mode, replay in (("centre", rt), ("edge", edge)):
        scores = gt.score_match(
            docs,
            replay,
            match_radius_m=1.0,
            eval_step_s=0.25,
            details=True,
            match_key=match,
        )
        stats = gt_run_metrics(scores)
        results[mode] = {
            "n_processed": scores["headline"]["n_processed"],
            "coverage": stats["tracked"],
            "label_correct": stats["right_team"],
            "label_wrong": stats["wrong_team"],
        }
        if mode == "centre":
            robots = scores["robots"]
    errors = {"centre": [], "edge": []}
    for robot in robots:
        team = robot["team"]
        tr = tracks[team]
        rows = [
            s for s in robot["samples"] if s["processed"] and s["state"] == "visible"
        ]
        times = [s["rf"] for s in rows]
        xy = {k: pipeline_at(v, times)[1] for k, v in (("centre", rt), ("edge", edge))}
        for i, row in enumerate(rows):
            t = times[i]
            j = np.argmin(abs(tr.rf - t))
            if abs(tr.rf[j] - t) > 0.006 or tr.states[j] != "visible":
                raise ValueError("Ambiguous sample alignment")
            truth = tr.xy[j]
            if row["slot"] is not None:
                slot = rt.slots.index(row["slot"])
                for k, values in errors.items():
                    values.append(xy[k][i, slot] - truth)
                if abs(np.linalg.norm(errors["centre"][-1]) - row["dist"]) > 0.002:
                    raise ValueError("Replay position differs from scorer")
            if row["label_present"] or team not in index:
                continue
            guess = estimate(index[team], t, rt.src_fps, rt.ranges)
            if guess:
                seconds, pos = guess
                band = next(limit for limit in (0.8, 2, 6, 12) if seconds <= limit)
                gaps[band].append(
                    (float(np.linalg.norm(pos - truth)), row["slot"] is None)
                )
    results["paired"] = {k: residuals(v) for k, v in errors.items() if v}
    results["gaps"] = {
        limit: {
            "samples": len(rows),
            "within": sum(d <= 1 for d, _ in rows),
            "missed": sum(m for _, m in rows),
            "missed_within": sum(m and d <= 1 for d, m in rows),
        }
        for limit, rows in sorted(gaps.items())
    }
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("match")
    p.add_argument("meta", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument("--gt-dir", type=Path, default=gt.GT_DIR)
    args = p.parse_args()
    print(json.dumps(audit(args.meta, args.video, args.match, args.gt_dir), indent=2))


if __name__ == "__main__":
    main()
