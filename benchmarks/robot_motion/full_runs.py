"""Audit full WebSocket jobs in a private archive, writing only aggregate metrics."""

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.lineup.matched import MATCHES, check, job, outcomes, read, summarize
from web.field.auto_calibrate import local_video_for
from web.field.ground_truth import video_fingerprint
from web.field.gt_scoring import replay_from_meta, score_match

ARMS = {
    "base": "standard",
    "repeat": "standard",
    "vision": "appearance",
    "replace": "learned",
    "refine": "refine",
}
FIRING = ("2026cur_qm22", "2026cur_qm84")


def audit_run(folder, key, arm):
    record = read(folder / "record.json")
    j = read(folder / "job.json")
    meta = read(folder / "meta.json")
    paths = read(folder / "whole_match.json")
    s = meta["summary"]
    wm = s["whole_match"]
    w = s["window_labels"]
    cfg = record["settings"]
    check(
        j["job_id"] == record["job_id"] == paths["summary"]["replay_id"], "Job mismatch"
    )
    check(
        j["match_key"] == key == record["match"] == paths["summary"]["match_key"],
        "Match mismatch",
    )
    check(
        j["status"] == "done"
        and j["ws_status"] == "completed"
        and j["replay"]["status"] == "complete"
        and j["replay"]["match_key"] == key
        and not j.get("error")
        and not s.get("stopped"),
        "Incomplete job",
    )
    check(
        j["wall_final_s"] == record["wall_final_s"] and j["wall_final_s"] > 0,
        "Missing final result time",
    )
    check(
        s["path_source"] == "whole_match"
        and wm["status"] == "complete"
        and wm["reused"],
        "Solve fallback",
    )
    check(
        s["tracking_backend_used"] == "detector" and not s.get("degradation_warnings"),
        "Tracker fallback",
    )
    check(
        not any(
            (
                w["request_errors"],
                w["aborted"],
                w.get("lineup_failed"),
                w.get("deadline_partial"),
                s["timings"]["jev.errors"],
                s["timings"].get("jev.quota_errors"),
                w["student"].get("fallback"),
                w["student"]["jev_digit_calls"],
            )
        ),
        "Reader failure",
    )
    check(w["student"]["reader"] == "student_only", "Incorrect digit reader")
    check(
        all(cfg[k] for k in ("whole_match", "whole_match_motion", "whole_match_reuse"))
        and cfg["tracking_backend"] == "detector"
        and cfg["detector_batch_size"] == 1
        and not any(
            cfg[k]
            for k in (
                "event_lineup",
                "gallery_enabled",
                "announcer",
                "robot_height_sidecar",
                "hud_post_render",
            )
        ),
        "Unexpected run settings",
    )
    check(
        cfg["whole_match_models"] == ARMS[arm] == wm["models"], "Wrong model selection"
    )
    check(wm["motion_fill"]["status"] == "complete", "Motion disabled or unavailable")
    check(
        wm["embedding_dim"] == (64 if arm in ("vision", "replace") else 128),
        "Unexpected appearance model",
    )
    check(
        wm["motion_fill"].get("refiner")
        == {"replace": "protected", "refine": "paths_only"}.get(arm),
        "Incorrect smoother",
    )
    if arm == "refine":
        check(wm["motion_fill"]["refined"] > 0, "Refiner made no corrections")
    if arm == "replace":
        check(wm["motion_fill"]["matched_vectors"] > 0, "No visual linking evidence")
    corners = record["corner_versions"]
    check(
        set(corners) == {"corner_left", "corner_right"}
        and all(corners.values())
        and all(
            s["timings"].get(f"detector_tracking.{corner}", 0) > 0 for corner in corners
        ),
        "Missing corner view",
    )
    check(
        record["fingerprint"] == video_fingerprint(local_video_for(key)),
        "Wrong footage",
    )
    clock = [f["frame_num"] for f in meta["frames"]]
    check(clock == [f["frame_num"] for f in paths["frames"]], "Clock mismatch")
    context = {
        k: record[k]
        for k in [
            "revision",
            "fingerprint",
            "calibration",
            "roster",
            "match_roster",
            "corner_versions",
            "orientation",
        ]
    }
    context.update(
        clock=clock,
        periods=s["periods"],
        ranges=s["processing_ranges"],
        source_fps=paths["summary"]["source_fps"],
        settings={k: v for k, v in cfg.items() if k != "whole_match_models"},
    )
    t = s["timings"]
    m = wm["motion_fill"]
    row = {
        "match": key,
        "arm": arm,
        "models": wm["models"],
        "frames": len(clock),
        "wall_s": record["wall_final_s"],
        "tracking_s": record["tracking_s"],
        "analysis_s": record["analysis_loop_s"],
        "reader_s": w["seconds"],
        "whole_match_s": record["whole_match_s"],
        "worker_s": wm["evidence_worker_s"],
        "solve_s": wm["solve_s"],
        "position_s": m["seconds"],
        "peak_vram_mib": j["peak_vram_mib"],
        "embeddings": wm["embeddings"],
        "embedding_dim": wm["embedding_dim"],
        "visible": wm["visible"],
        "estimated": wm["estimated"],
        "added": m["added"],
        "adjusted": m.get("linked_estimates", 0),
        "linked_inputs": m.get("matched_vectors", 0),
        "refined": m.get("refined", 0),
        "requests": w["requests"],
        "clock_s": t.get("clock_scan"),
        "calibration_s": t.get("corner_calib"),
        "export_s": t.get("frame_export"),
        "evidence_wait_copy_s": wm["analysis_evidence_s"],
        "fuel_loop_s": t.get("loop.floor_fuel"),
        "embed_loop_s": t.get("loop.embed"),
        "judge_requests": t.get("jev.requests"),
    }
    return row, context, meta


def scores(key, arm, root, meta, reference):
    _, _, (paths, measured) = job(key + "-" + arm, key, root)
    replay = replay_from_meta(
        meta, src_fps=paths.src_fps, fingerprint=paths.fingerprint
    )
    docs = [
        read(p) for p in sorted((Path("data/eval/ground_truth") / key).glob("*.json"))
    ]
    check(len(docs) == (5 if key == "2026cur_qm8" else 6), "Incomplete annotations")
    sources = [("replay", replay), ("paths", paths), ("measured", measured)]
    if arm == "refine":
        # Same run, same reader and assignments. Recover the positions actually
        # used for scoring to measure the refiner without run-to-run variation.
        before = dict(
            meta,
            frames=[
                dict(
                    f,
                    robots=[
                        dict(row, field_pos=row["attribution_field_pos"])
                        for row in f["robots"]
                    ],
                )
                for f in meta["frames"]
            ],
        )
        raw = replay_from_meta(
            before, src_fps=paths.src_fps, fingerprint=paths.fingerprint
        )
        sources.extend([("paired_before", raw), ("paired_after", replay)])
    for name, pred in sources:
        for r in [1.0, 0.5]:
            report = score_match(
                docs, pred, details=True, match_key=key, match_radius_m=r
            )
            check(not report["warnings"], "Ground truth alignment warning")
            samples = outcomes(report)
            baseline = "paired_before" if name == "paired_after" else name
            comparison = summarize(
                samples, reference.setdefault((baseline, r), samples), paths.src_fps
            )
            ok, wrong, blank, miss = comparison["counts"]
            longest = max([0] + [row[4] for row in comparison["wrong"]])
            distances = [
                s["dist"]
                for robot in report["robots"]
                for s in robot["samples"]
                if s["processed"]
                and s["state"] == "visible"
                and s["team"] == robot["team"]
                and s["slot"] is not None
            ]
            check(len(distances) == ok, "Position count differs")
            yield {
                "match": key,
                "arm": arm,
                "source": name,
                "radius_m": r,
                "visible": len(samples),
                "correct": ok,
                "wrong": wrong,
                "unnamed": blank,
                "miss": miss,
                "correct_pct": round(100 * ok / len(samples), 3),
                "wrong_s": 0.25 * wrong,
                "longest_wrong_s": 0.25 * longest,
                "new_wrong": sum(
                    x[2] != "wrong" and x[4] == "wrong" for x in comparison["changed"]
                ),
                "fixed_wrong": sum(
                    x[2] == "wrong" and x[4] != "wrong" for x in comparison["changed"]
                ),
                "correct_median_m": round(float(np.median(distances)), 4),
            }


def firing_labels(gt, first, last):
    fps = gt["fps"]
    teams = sorted(gt["robots"])
    start = math.ceil(first / fps)
    stop = math.floor(last / fps)
    y = np.zeros((len(teams), stop - start), np.int8)
    for i, t in enumerate(teams):
        for a, b, label in gt["robots"][t]:
            for s in range(int(a / fps), int(b / fps) + 1):
                if min(b, (s + 1) * fps) - max(a, s * fps) >= 0.5 * fps:
                    check(start <= s < stop, "Label beyond clock")
                    y[i, s - start] = 1 if label == "firing" else -1
    return teams, start, y


def firing_scores(key, events, summary):
    gt = read(Path("data/eval/fuel/firing_gt") / (key + ".json"))
    check(
        gt["done"] and gt["video_md5"] in summary["match_label"],
        "Firing labels mismatch",
    )
    ref = read(Path("web/replays") / gt["replay_id"] / "meta.json")["frames"]
    teams, start, y = firing_labels(gt, ref[0]["frame_num"], ref[-1]["frame_num"])
    pred = np.zeros_like(y, dtype=bool)
    for e in events:
        t = str(e["robot"])
        second = int(e["t_launch"]) - start
        if t in teams and 0 <= second < y.shape[1]:
            pred[teams.index(t), second] = True
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    return {
        "labelled": int(np.sum(y >= 0)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "f1": round(2 * tp / max(1, 2 * tp + fp + fn), 5),
    }


def credits(folder, key, arm, meta, refs):
    def delta(channel, items):
        count = Counter(items)
        ref = refs.setdefault(channel, count)
        return max(sum((count - ref).values()), sum((ref - count).values()))

    changed = delta(
        "score",
        ((e["frame_num"], e["alliance"], e.get("team_number")) for e in meta["events"]),
    )
    row = {
        "match": key,
        "arm": arm,
        "score_events": len(meta["events"]),
        "score_credits_changed": changed,
    }
    if key.startswith("2025"):
        return row
    with gzip.open(folder / "floor_fuel.json.gz", "rt") as f:
        doc = json.load(f)
    check(
        doc["meta"]["match_key"] == key
        and doc["meta"]["replay_id"] == read(folder / "job.json")["job_id"],
        "Wrong fuel output",
    )
    events = [
        e
        for e in doc["ball_tracking"]["events"]
        if e["kind"] == "shooting" and e["hub_bound"]
    ]
    row.update(
        hub_shots=len(events),
        shot_keys_changed=delta(
            "shot", ((e["t_launch"], str(e["robot"])) for e in events)
        ),
    )
    if key in FIRING:
        row.update(firing_scores(key, events, meta["summary"]))
    return row


def write(p, rows):
    if not rows:
        return
    with p.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def run(root, out, partial=False):
    timing, accuracy, fuel = [], [], []
    for key in (*MATCHES, *FIRING):
        reference = {}
        context = None
        refs = {}
        for arm in ARMS:
            folder = root / f"{key}-{arm}"
            if key in FIRING and arm == "repeat":
                continue
            if partial and not (folder / "ok").exists():
                continue
            row, current, meta = audit_run(folder, key, arm)
            if context is None:
                context = current
            check(
                current == context,
                f"{key} {arm} different inputs: {[k for k in context if current[k] != context[k]]}",
            )
            timing.append(row)
            if key in MATCHES:
                accuracy.extend(scores(key, arm, root, meta, reference))
            fuel.append(credits(folder, key, arm, meta, refs))
            print(key, arm, row["wall_s"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "full_timing.csv", timing)
    write(out / "full_accuracy.csv", accuracy)
    write(out / "full_credits.csv", fuel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Inspect available runs only, in baseline-first order",
    )
    args = parser.parse_args()
    run(args.archive, args.out, args.partial)
