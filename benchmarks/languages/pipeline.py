"""Check two complete pod_job outputs and evaluate both using the same source and hand labels."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from launcher.dev import replay_issues
from scripts.score_ground_truth import _probe_fps
from web.field.ground_truth import list_gt, video_fingerprint
from web.field.gt_scoring import replay_from_meta, score_match

from .decisions import check_reader, compare_positions


def read(folder, name):
    return json.loads((folder / name).read_bytes())


def lineup(event, match):
    # Replay teams are predictions. A blank slot does not mean the station was empty.
    matches = json.loads(event.read_bytes())["matches"]
    (row,) = [m for m in matches if m["key"] == match]
    sides = {
        side: [int(t.removeprefix("frc")) for t in row["alliances"][side]["team_keys"]]
        for side in ("red", "blue")
    }
    if (
        any(len(teams) != 3 for teams in sides.values())
        or len({t for teams in sides.values() for t in teams}) != 6
    ):
        raise ValueError("Missing full roster")
    return sides


def load(folder, video_digest, event, *, blood):
    job = read(folder, "job.json")
    settings = read(folder, "settings.json")
    meta = read(folder, "meta.json")
    summary = meta["summary"]
    checksums = (folder / "fingerprints").read_text().splitlines()
    if len(checksums) < 2 or checksums[0].split()[0] != video_digest:
        raise ValueError(f"{folder.name}: unexpected video")
    replay = job["replay"]
    labels = summary.get("window_labels") or {}
    issues = list(replay_issues(summary))
    if (
        job["status"] != "done"
        or replay["status"] != "complete"
        or not job.get("wall_final_s")
    ):
        issues.append("incomplete job")
    if replay["match_key"] != job["match_key"] or job["config"].get(
        "auto_period_only", True
    ):
        issues.append("expected a full match")
    if summary["tracking_backend_used"] != "sam3" or not summary["timings"].get(
        "sam3_tracking"
    ):
        issues.append("missing SAM 3")
    if summary.get("timer_gate_fallback") or {
        r["label"] for r in summary["periods"]
    } != {"auto", "teleop"}:
        issues.append("unverified clock")
    if (
        not labels
        or labels.get("deadline_partial")
        or (labels.get("student") or {}).get("fallback")
    ):
        issues.append("incomplete reader")
    if summary.get("degradation_warnings") or (summary.get("label_fill") or {}).get(
        "error"
    ):
        issues.append("degraded replay")
    if job["config"].get("announcer") and not (summary.get("announcer") or {}).get(
        "n_words"
    ):
        issues.append("missing commentary transcript")
    if labels.get("cost_cents") or not labels.get("windows"):
        issues.append("expected complete local labels")
    if not summary.get("point_attribution") or not summary.get("floor_fuel_snapshots"):
        issues.append("missing fuel analysis")
    engine = summary.get("engine") or {}
    calls = engine.get("calls") or {}
    if blood:
        required = (
            "job",
            "prepare",
            "schedule",
            "view",
            "frames",
            "cluster",
            "kalman",
            "balls",
            "score",
            "finalize",
            "windows",
            "digits",
            "bracket",
        )
        if (
            engine.get("name") != "blood"
            or not engine.get("sha256")
            or calls.get("errors")
        ):
            issues.append("missing Blood engine or rejected calls")
        issues.extend(
            f"missing stage {name}" for name in required if not calls.get(name)
        )
    elif engine.get("name") == "blood":
        issues.append("expected original scorer")
    if issues:
        raise ValueError(f"{folder.name}: {', '.join(issues)}")
    roster = {
        str(t): side
        for side, teams in lineup(event, job["match_key"]).items()
        for t in teams
    }
    return job, settings, meta, checksums, roster


def evaluate(run, video):
    job, _, meta, _, roster = run
    match = job["match_key"]
    summary = meta["summary"]
    track = replay_from_meta(
        meta, src_fps=_probe_fps(video), fingerprint=video_fingerprint(video)
    )
    docs = list(list_gt(match))
    if not docs:
        raise ValueError("Missing hand labels")
    accuracy = score_match(docs, track, roster=roster, match_key=match)
    if not accuracy["headline"]["n_processed"]:
        raise ValueError("No visible hand labels were scored")
    return {
        "match": match,
        "wall_final_s": job["wall_final_s"],
        "peak_vram_mib": job["peak_vram_mib"],
        "frames": len(meta["frames"]),
        "scores": {side: summary[side + "_score"] for side in ("blue", "red")},
        "stages_s": {
            k: v
            for k, v in summary["timings"].items()
            if k
            in (
                "clock_scan",
                "corner_calib",
                "model_load",
                "frame_export",
                "sam3_tracking",
                "analysis_loop",
                "window_labels.seconds",
                "announcer",
            )
        },
        "fuel": {
            k: summary[k]
            for k in (
                "fuel_volleys",
                "floor_fuel_snapshots",
                "airborne_hub_balls",
                "point_attribution",
            )
        },
        "reader": {
            "windows": summary["window_labels"]["windows"],
            "digit_named": summary["window_labels"]["digit_named"],
            "lineup_named": summary["window_labels"]["lineup_named"],
            "reader": summary["window_labels"]["student"]["reader"],
            "errors": summary["window_labels"].get("request_errors", 0),
            "words": summary["announcer"]["n_words"],
        },
        "degradations": summary.get("degradation_warnings"),
        "engine": summary.get("engine", {"name": "python"}),
        "visible": accuracy["headline"],
        "identity": accuracy["identity"],
        "warnings": accuracy.get("warnings", []),
    }


def compare(original, blood, video, event):
    with video.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    a, b = (
        load(original, digest, event, blood=False),
        load(blood, digest, event, blood=True),
    )
    if a[0]["job_id"] == b[0]["job_id"]:
        raise ValueError("Duplicate run")
    for key in ("config", "match_key"):
        if a[0][key] != b[0][key]:
            raise ValueError(f"Different {key}")
    for key, index in (("settings", 1), ("inputs", 3), ("roster", 4)):
        if a[index] != b[index]:
            raise ValueError(f"Different {key}")
    for key in ("periods", "processing_ranges", "calibration_version", "config"):
        if a[2]["summary"][key] != b[2]["summary"][key]:
            raise ValueError(f"Different {key}")
    frames = [run[2]["frames"] for run in (a, b)]
    if [r["frame_num"] for r in frames[0]] != [r["frame_num"] for r in frames[1]]:
        raise ValueError("Different sampled frames")
    result = {k: evaluate(run, video) for k, run in (("original", a), ("blood", b))}
    result["wall_delta_pct"] = round(
        100 * (b[0]["wall_final_s"] / a[0]["wall_final_s"] - 1), 2
    )

    # Compare multisets so a change in serialization order does not count as a new track.
    def entries(frame, keys):
        return Counter(
            tuple(json.dumps(row.get(key), sort_keys=True) for key in keys)
            for row in frame["robots"]
        )

    changes = {"scores": sum(x["scores"] != y["scores"] for x, y in zip(*frames))}
    for key, fields in {
        "labels": ("slot", "team_number", "alliance", "confirmed"),
        "positions": ("slot", "field_pos"),
        "states": ("slot", "state"),
    }.items():
        changes[key] = sum(
            entries(x, fields) != entries(y, fields) for x, y in zip(*frames)
        )
    result["frames_with_changes"] = changes
    result["positions"] = compare_positions(frames)
    result["fixed_reader"] = check_reader(a[2], b[2], _probe_fps(video), a[4])
    if (
        result["original"]["visible"]["n_processed"]
        != result["blood"]["visible"]["n_processed"]
    ):
        raise ValueError("Different evaluation sample counts")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "blood", "video", "event"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(compare(args.original, args.blood, args.video, args.event), indent=2)
    )
