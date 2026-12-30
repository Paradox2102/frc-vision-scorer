"""Curie two/three-wave or four-to-six-way Blackwell test. Read-only unless --rent is given."""

import argparse
import hashlib
import json
import math
import os
import re
from itertools import groupby

from launcher import dev

from . import cloud_pool, cloud_run, jarvis_guard
from .jarvis import ROOT, jl

KEYS = ["2026cur_qm8", "2026cur_qm9", "2026cur_qm10"]
FOUR_KEYS = [*KEYS, "2026cur_qm11"]
SCALE_KEYS = [*FOUR_KEYS, "2026cur_qm12", "2026cur_qm13"]
BASE = "http://127.0.0.1:8004"


def summarize(rows, rate):
    start = min(r["start"] for r in rows)
    ends = [r["start"] + r["seconds"] for r in rows]
    elapsed = max(ends) - start
    overlap = min(ends) - max(r["start"] for r in rows)
    if overlap <= 0:
        raise ValueError("No common interval of concurrent processing")
    return {
        "jobs": len(rows),
        "time_to_all_labels_s": round(elapsed, 2),
        "concurrent_s": round(overlap, 2),
        "matches_per_hour": round(len(rows) * 3600 / elapsed, 3),
        "processing_usd_per_match": round(rate * elapsed / 3600 / len(rows), 4),
        "peak_gpu_mib": max(r["peak_mib"] for r in rows),
        "results": rows,
    }


def rental_slots(jobs, alongside):
    """Count a separate, already-running cloud comparison only by explicit ID."""
    active = [j for j in jobs if j["stage"] not in cloud_run.END]
    if not active:
        return 1
    if len(active) == 1 and alongside:
        other = active[0]
        if (
            other["id"] == alongside
            and other.get("machine")
            and other["offer"]["gpu"] != "RTX-PRO6000"
            and other["stage"] == "Tracking robots and analyzing commentary"
            and not other.get("watch")
            and not other.get("tasks")
        ):
            return 2
    return 0


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def scoreboard_version(path):
    """Only copy the numeric OCR version into reports, never bootstrap logs."""
    if not path.is_file():
        return None
    with path.open(errors="replace") as stream:
        for line in stream:
            match = re.match(r"^tesseract: tesseract (\d+\.\d+(?:\.\d+)?)\b", line)
            if match:
                return match[1]
    return None


def batching_stats(histogram):
    """Count encoded images, including singleton calls when lanes finish early."""
    counts = {int(size): n for size, n in (histogram or {}).items()}
    if not counts or any(
        size not in (1, 2, 3, 4) or type(n) is not int or n <= 0
        for size, n in counts.items()
    ):
        raise ValueError("Missing or invalid shared SAM 3 batch counts")
    calls = sum(counts.values())
    images = sum(size * n for size, n in counts.items())
    return {
        "calls": calls,
        "images": images,
        "mean_batch": images / calls,
        "batched_fraction": (images - counts.get(1, 0)) / images,
    }


def result(name):
    run = dev.saved(name)  # verifies completion, tracker and reader
    record = dev.read(dev.run_dir(name) / "job.json")
    meta = dev.read(ROOT / "web/replays" / run["job_id"] / "meta.json")
    info = meta["summary"]
    key = run["match"]
    if info.get("degradation_warnings") or not info.get("announcer"):
        raise ValueError(f"Review incomplete analysis for {name}")
    row = {
        "match": key,
        "run": name,
        "start": record["t_submit"],
        "seconds": run["wall_final_s"],
        "sam3_tracking_s": info["timings"]["sam3_tracking"],
        "stage_seconds": {
            key: info["timings"][key]
            for key in (
                "frame_export",
                "analysis_loop",
                "loop.decode",
                "loop.airborne_60hz",
                "loop.piece_submit",
                "loop.floor_fuel",
                "loop.floor_fuel/tracker.piece_yolo_predict",
                "loop.floor_fuel/tracker.piece_yolo_wait",
                "loop.floor_fuel/tracker.piece_yolo_project",
                "loop.floor_fuel/launch.tracklets",
                "loop.floor_fuel/launch.net_clips",
                "window_labels.seconds",
            )
            if key in info["timings"]
        },
        "export_workers": info["timings"].get("video_io.export_workers", 0),
        "decode_depth": info["timings"].get("video_io.decode_depth", 0),
        "frame_load_workers": run["settings"]["sam3_frame_load_workers"],
        "after_occlusion": info.get("window_labels", {})
        .get("continuity", {})
        .get("after_occlusion"),
        "peak_mib": record["peak_vram_mib"],
        "frames": len(meta["frames"]),
        "settings": fingerprint(run["settings"]),
        "input": fingerprint(
            [
                run["fingerprint"],
                run["calibration"],
                {k: v.get("version_id") for k, v in info["corner_calibration"].items()},
                [f["frame_num"] for f in meta["frames"]],
            ]
        ),
        "score_frames": fingerprint([f["scores"] for f in meta["frames"]]),
        "video_red_blue": [info["red_score"], info["blue_score"]],
        "announcer_events": info["announcer"]["n_events"],
    }
    if key == KEYS[0]:
        score = dev.evaluate(run["job_id"])
        h = score["headline"]
        row["accuracy"] = {
            k: h[k] for k in ("n_processed", "coverage", "label_correct", "label_wrong")
        }
        row["accuracy"].update(
            mean_m=h["err"]["mean"], misid_s=score["identity"]["misid_s"]
        )
        row["alignment"] = [
            (r["team"], r["alignment"], r["visible"]["n_processed"])
            for r in score["robots"]
        ]
        row["warnings"] = score["warnings"]
    return row


def report(job, baseline=None):
    if job["stage"] != "Complete" or not job.get("released") or job.get("key_pending"):
        raise ValueError("Check completion and release in GPU runs first")
    workers = job.get("workers")
    keys = SCALE_KEYS[:workers] if workers in (4, 5, 6) else KEYS
    expected = cloud_pool.plan(job["id"], keys, workers, benchmark=True)
    if [(t["wave"], t["match"]) for t in job["tasks"]] != [
        (t["wave"], t["match"]) for t in expected
    ]:
        raise ValueError("Unexpected benchmark schedule")
    rate = job["offer"]["rate"]
    paid = job.get("session_cost")
    out = {
        "offer": job["offer"],
        "balanced": job.get("balanced", False),
        "shared_sam3": job.get("shared_sam3", False),
        "predictive_sam3": job.get("predictive_sam3", False),
        "adaptive_sam3": job.get("adaptive_sam3", False),
        "continuity": job.get("continuity", False),
        "pipeline": job.get("pipeline", False),
        "scheduled_memory": job.get("scheduled_memory", False),
        "workers": workers,
        "tesseract": scoreboard_version(cloud_run.BASE / job["id"] / "worker.log"),
        "encoder_batches": job.get("encoder_batches"),
        "rental_s": job["released"] - job["rental_start"],
        "provider_session_usd": paid,
        "waves": [],
    }
    if out["shared_sam3"]:
        out["batching"] = batching_stats(out["encoder_batches"])
    if out["adaptive_sam3"]:
        out["gpu_profile"] = job["gpu_profile"]
        count = job["consumed_features"]
        out["batching"]["consumed"] = count
        out["batching"]["discarded"] = out["batching"]["images"] - count
    event = dev.read(cloud_run.BASE / job["id"] / "event.json")
    official = {
        m["key"]: [m["alliances"][s]["score"] for s in ("red", "blue")]
        for m in event["matches"]
    }
    first = {}
    if baseline:
        b = result(baseline)
        if b["match"] != KEYS[0]:
            raise ValueError("Expected a Curie QM8 baseline")
        first[b["match"]] = out["baseline"] = b
    for _, tasks in groupby(job["tasks"], key=lambda t: t["wave"]):
        rows = []
        for task in tasks:
            row = result(task["id"])
            key = row["match"]
            if task["match"] != key:
                raise ValueError("Unexpected match in worker output")
            if out["balanced"] and row["frame_load_workers"] != 4:
                raise ValueError(f"{key} did not use the requested SAM 3 loader count")
            if out["scheduled_memory"] and row["after_occlusion"] is None:
                raise ValueError(f"{key} is missing the occlusion recovery pass")
            if out["pipeline"] and (
                row["export_workers"] != 2
                or row["decode_depth"] != 6
                or "loop.floor_fuel/tracker.piece_yolo_wait" not in row["stage_seconds"]
            ):
                raise ValueError(f"{key} is missing analysis pipeline measurements")
            row["official_red_blue"] = official[key]
            if key in first:
                for field in ("settings", "input", "alignment"):
                    if first[key].get(field) != row.get(field):
                        raise ValueError(f"{key} has different {field}")
                row["same_score_frames_as_first"] = (
                    first[key]["score_frames"] == row["score_frames"]
                )
            first.setdefault(key, row)
            rows.append(row)
        out["waves"].append(summarize(rows, rate))
    if paid is not None:
        out["session_usd_per_run"] = paid / len(job["tasks"])
    return out


def main():
    from web import cloud

    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--report", metavar="JOB")
    choice.add_argument(
        "--rent",
        type=float,
        metavar="MAX_USD_PER_HOUR",
        help="Authorize one rental (60 minutes with AutoPause, otherwise 90)",
    )
    parser.add_argument("--spot", action="store_true", help="Use spot only")
    parser.add_argument(
        "--vm", action="store_true", help="Select a Jarvis VM instead of a container"
    )
    size = parser.add_mutually_exclusive_group()
    size.add_argument(
        "--scale",
        type=int,
        choices=(4, 5, 6),
        help="One wave with scheduled SAM memory, bounded lookahead and occlusion recovery",
    )
    size.add_argument(
        "--four", action="store_true", help="Run only QM8 through QM11 together"
    )
    parser.add_argument(
        "--shared",
        action="store_true",
        help="Batch frames across four workers on one SAM 3 model",
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Limit nested CPU thread pools and use four SAM 3 loaders per scorer (--four)",
    )
    parser.add_argument("--baseline", help="Saved single-match QM8 run for --report")
    parser.add_argument(
        "--alongside",
        help="Allow a named comparison already running on a separate GPU",
    )
    parser.add_argument(
        "--predictive",
        action="store_true",
        help="Encode up to four adjacent frames per scorer on a CUDA side stream",
    )
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Profile QM8, then run adaptive lookahead and cached temporal selection",
    )
    parser.add_argument(
        "--continuity",
        action="store_true",
        help="Test guarded robot identity recovery and optimized temporal attention",
    )
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="Overlap game-piece inference and video I/O in the continuity benchmark",
    )
    args = parser.parse_args()
    if args.scale:
        args.pipeline = True
    if args.pipeline:
        args.continuity = True
    if args.continuity:
        args.adaptive = True
    if args.adaptive:
        args.predictive = True
    if args.predictive:
        args.shared = True
    if args.shared:
        args.balanced = True
    if args.balanced and not (args.four or args.scale):
        parser.error("--balanced requires --four or --scale")
    if args.report:
        job = next((j for j in cloud_run.history() if j["id"] == args.report), None)
        if not job:
            parser.error("Unknown job")
        print(json.dumps(report(job, args.baseline), indent=2))
        return
    offers = [
        o
        for o in cloud_run.PROVIDERS["Jarvis Labs"].rates(vm=args.vm)
        if cloud_pool.supported(o)
        and o["spot"] == args.spot
        and o["available"]
        and o["currency"] == "USD"
    ]
    if args.rent is None:
        print(json.dumps(offers, indent=2))
        return
    if not 0 < args.rent < math.inf or not offers or offers[0]["rate"] > args.rent:
        parser.error("No approved Blackwell offer")
    # Fail before reserving a queue slot if independent cleanup is unconfigured.
    # The provider still verifies the actual acknowledgement before creation.
    try:
        guard = jarvis_guard.guard_host()
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    os.environ["TBA_API_KEY"] = dev.Store().inputs()["TBA_API_KEY"]
    cloud_run.BASE.mkdir(parents=True, exist_ok=True, mode=0o700)
    with cloud_run.lock(cloud_run.BASE / "submit.lock"):
        slots = rental_slots(cloud_run.history(), args.alongside)
        if (
            not slots
            or dev.request(BASE, "/api/cloud/watch")["enabled"]
            or dev.request(BASE, "/api/job/active").get("job_id")
            or any(m["gpu_type"] == "RTX-PRO6000" for m in jl("list"))
        ):
            parser.error("Wait for idle capacity and disable event watch")
        keys = (
            SCALE_KEYS[: args.scale]
            if args.scale
            else (FOUR_KEYS if args.four else KEYS)
        )
        job = cloud.enqueue(
            keys,
            offers[0],
            offers,
            60 if guard == "native" else 90,
            slots,
            {
                "workers": len(keys),
                "balanced": args.balanced,
                "shared_sam3": args.shared,
                "predictive_sam3": args.predictive,
                "adaptive_sam3": args.adaptive,
                "continuity": args.continuity,
                "pipeline": args.pipeline,
                "scheduled_memory": bool(args.scale),
            },
            benchmark=True,
        )
        print(job["id"], job["stage"], "http://localhost:8004/analyze#cloud")


if __name__ == "__main__":
    main()
