"""Local reference matches. Reuse the server, job driver and hand-track scorer."""

import argparse
import asyncio
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .config import ROOT, Store, valid_key

RUNS = ROOT / ".parallax-dev" / "runs"
MATCHES = {
    "2026cur_qm8": "Start here. Tracking and team identity.",
    "2026cur_qm11": "Same-alliance occlusions. Inspect the replay.",
    "2026casnd_qm14": "Another venue and camera setup.",
    "2026hop_qm45": "Corner views and field projection.",
    "2025hop_qm2": "Previous season and field layout.",
}


def add_commands(parser):
    cmds = parser.add_subparsers(dest="task", required=True)
    cmds.add_parser("list", help="List reference matches and hand labels")
    plan = cmds.add_parser("gpu", help="Compare live GPU offers without renting")
    plan.add_argument("workload", choices=("inference", "evaluation", "training"))
    plan.add_argument(
        "--provider", choices=("auto", "jarvis", "lambda", "vast", "runpod"), default="auto"
    )
    plan.add_argument(
        "--min-vram", type=int, help="Minimum GB (default 24, training 48)"
    )
    plan.add_argument("--max-hourly", type=float, help="Maximum USD per hour")
    plan.add_argument("--jarvis-vm", action="store_true", help="Compare Jarvis VMs instead of containers")
    plan.add_argument(
        "--allow-spot", action="store_true", help="Include interruptible GPUs"
    )
    plan.add_argument(
        "--match", help="Restrict standard full-match history to this match"
    )
    plan.add_argument(
        "--training-profile", help="Use a named model and batch profile for training"
    )
    plan.add_argument(
        "--seconds",
        action="append",
        default=[],
        metavar="DEVICE=SECONDS",
        help="Measured rental time for this workload, repeat per device",
    )
    plan.add_argument(
        "--mode",
        choices=("development", "production"),
        default="development",
        help="Production prioritizes comparable hand-label accuracy",
    )
    plan.add_argument(
        "--min-correct", type=float, help="Minimum correct ID fraction (0 to 1)"
    )
    plan.add_argument(
        "--max-wrong", type=float, help="Maximum wrong ID fraction (0 to 1)"
    )
    plan.add_argument("--goal", choices=("cost", "speed"), default="cost")
    plan.add_argument("--json", action="store_true")
    train = cmds.add_parser(
        "train", help="Run and time a training command on existing compute"
    )
    train.add_argument(
        "--device",
        required=True,
        help="Actual provider/GPU-or-SKU/GB from dev gpu training",
    )
    train.add_argument(
        "--training-profile", help="Same model, data, batch and schedule as the plan"
    )
    train.add_argument("command", nargs=argparse.REMAINDER, help="-- COMMAND [ARG ...]")
    prep = cmds.add_parser(
        "prepare", help="Find, copy or download footage by match key"
    )
    prep.add_argument("match")
    prep.add_argument(
        "--video", type=Path, help="Import this local MP4 instead of downloading"
    )
    run = cmds.add_parser("run", help="Time one match on the local running scorer")
    run.add_argument("match")
    run.add_argument(
        "--name",
        help="Unique local run name, e.g. baseline (default: match and UTC time)",
    )
    run.add_argument(
        "--config-json", default="{}", help="Per-job overrides as a JSON object"
    )
    run.add_argument(
        "--port", type=int, help="Scorer port (default: launcher preference)"
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="Check prepared video and overrides without contacting the server",
    )
    score = cmds.add_parser(
        "evaluate", help="Score a dev run or existing replay ID against hand labels"
    )
    group = score.add_mutually_exclusive_group(required=True)
    group.add_argument("--latest", action="store_true", help="Latest completed dev job")
    group.add_argument(
        "--replay", metavar="ID", help="Existing scorer replay ID or unique prefix"
    )
    group.add_argument("--name", help="Saved dev run")
    compare = cmds.add_parser(
        "compare", help="Score two named runs and print candidate minus baseline"
    )
    compare.add_argument("baseline")
    compare.add_argument("candidate")
    for p in (score, compare):
        p.add_argument(
            "--whole-match",
            action="store_true",
            help="Score experimental whole-match paths",
        )
        p.add_argument(
            "--measured-only",
            action="store_true",
            help="Exclude interpolated whole-match positions",
        )
        p.add_argument(
            "--json", action="store_true", help="Print machine-readable results"
        )


def labels(match):
    return len(list((ROOT / "data/eval/ground_truth" / match).glob("*.json")))


def probe(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        if not ok or not cap.get(cv2.CAP_PROP_FPS):
            raise ValueError(
                f"Cannot decode {path.name}. Supply an H.264 MP4 with --video."
            )
        return f"{frame.shape[1]}x{frame.shape[0]} at {cap.get(cv2.CAP_PROP_FPS):g} fps"
    finally:
        cap.release()


def download(match, dest):
    import httpx

    from web import tba
    from web.field.auto_calibrate import AutoCalibError, download_match_video

    token = Store().inputs()["TBA_API_KEY"]
    if not valid_key(token):
        raise ValueError(
            "Add a TBA key with ./parallax setup --keys or supply --video."
        )
    os.environ["TBA_API_KEY"] = token
    try:
        row = asyncio.run(tba.get_match(match))
        key = next(v["key"] for v in row.get("videos", []) if v["type"] == "youtube")
        download_match_video(key, dest)
    except (
        httpx.HTTPError,
        AutoCalibError,
        StopIteration,
        KeyError,
        ValueError,
    ) as exc:
        raise ValueError(
            f"No usable download for {match} ({type(exc).__name__}). Check TBA access, "
            "Deno and FFmpeg, or supply --video /path/to/match.mp4."
        ) from None


def prepare(match, video):
    from web.field.auto_calibrate import local_video_for

    path = local_video_for(match)
    if path and video and not path.samefile(video):
        raise ValueError(
            f"Existing recording at {path}. Move it aside before importing another."
        )
    if not path:
        path = ROOT / "data/videos" / f"{match}.mp4"
        path.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            dest = Path(tmp) / path.name
            if video:
                shutil.copyfile(video, dest)
            else:
                download(match, dest)
            info = probe(dest)
            os.link(dest, path)  # Publish only complete downloads, never overwrite.
    else:
        info = probe(path)
    print(f"{path} · {info} · {labels(match)} hand-labelled robots")
    print(f"Start ./parallax start, then ./parallax dev run {match}")


def request(base, route, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request(base + route, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=300 if body else 10) as response:
            return json.load(response)
    except HTTPError as error:
        raise ValueError(
            f"{route} returned HTTP {error.code}. Check the scorer log and TBA key."
        ) from None
    except OSError:
        raise ValueError(
            f"Cannot reach {base}. Start ./parallax start in this checkout or check --port."
        ) from None


def calibration_ready(status, versions):
    return (
        bool(versions)
        and not status["running"]
        and not any(
            camera.get("status") in ("running", "ready", "failed")
            for camera in status["cameras"].values()
        )
    )


def check_calibration(base, event):
    status = request(base, f"/api/calibration/auto/status?event={event}")
    versions = request(base, f"/api/calibration/versions?event={event}")["versions"]
    if not calibration_ready(status, versions):
        raise ValueError(
            f"Finish calibration for {event} at {base}/calibrate, check all views and retry."
        )


def ready(base, match):
    event = match.split("_")[0]
    if request(base, "/api/job/active").get("job_id"):
        raise ValueError("Scorer busy. Wait for the current match to finish.")
    if request(base, "/api/status").get("event_key") == event:
        loaded = request(base, "/api/event/current")
    else:
        loaded = request(base, "/api/event/load", {"event_key": event})
    row = next((m for m in loaded["matches"] if m["key"] == match), None)
    if not row or any(
        len(row.get(side + "_teams") or []) != 3 for side in ("red", "blue")
    ):
        raise ValueError(
            f"Missing match or roster for {match}. Check the event in the scorer."
        )
    check_calibration(base, event)
    return {k["name"]: k["effective"] for k in request(base, "/api/settings")["knobs"]}


def run_dir(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", name):
        raise ValueError(
            "Use a short run name beginning with a letter or number, without slashes."
        )
    return RUNS / name


def read(path):
    return json.loads(path.read_text())


def run(args):
    from web.field.auto_calibrate import local_video_for
    from web.field.ground_truth import video_fingerprint
    from web.job_config import JobConfig, normalize_overrides

    match = args.match
    name = args.name or match + datetime.now(UTC).strftime("-%Y%m%dT%H%M%SZ")
    folder = run_dir(name)
    if folder.exists():
        raise ValueError(f"Run {name} already exists. Choose a different --name.")
    video = local_video_for(match)
    if not video:
        raise ValueError(f"Missing footage. Run ./parallax dev prepare {match} first.")
    print(
        f"{match} · {probe(video)} · {labels(match)} hand-labelled robots", flush=True
    )
    raw = json.loads(args.config_json)
    if not isinstance(raw, dict):
        raise TypeError("--config-json must be a JSON object")
    overrides = normalize_overrides(raw)
    overrides.setdefault("auto_period_only", False)
    overrides.update(gdrive_upload=False, gdrive_upload_video=False)
    JobConfig(overrides)
    port = Store().load()["port"] if args.port is None else args.port
    if not 1 <= port <= 65535:
        raise ValueError("Invalid scorer port")
    host = f"127.0.0.1:{port}"
    if args.dry_run:
        print(f"Would run {name} on {host} with {json.dumps(overrides)}")
        return
    settings = ready(f"http://{host}", match)
    effective = JobConfig(settings | overrides).to_dict()
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    record = {
        "match": match,
        "fingerprint": video_fingerprint(video),
        "revision": revision.stdout.strip(),
        "settings": effective,
    }
    folder.mkdir(parents=True)
    (folder / "input.json").write_text(json.dumps(record, indent=2))
    output = folder / "job.json"
    print(f"Run {name} · progress in {output}", flush=True)
    result = subprocess.run(
        [
            sys.executable,
            "deploy/runpod/pod_job.py",
            "--host",
            host,
            "--loaded-event",
            "--event",
            match.split("_")[0],
            "--match-key",
            match,
            "--video",
            str(video),
            "--no-profile",
            "--config-json",
            json.dumps(effective),
            "--out",
            str(output),
        ],
        cwd=ROOT,
        check=False,
    )
    job = read(output)
    if result.returncode or job["status"] != "done":
        raise ValueError(f"Run {name} failed. Check {output} and the scorer log.")
    verify(job, record)
    print(f"{name} · replay {job['job_id']} · {job['wall_final_s']} s to final result")
    print(
        f"./parallax dev evaluate --name {name}"
        if labels(match)
        else "No hand labels. Inspect this replay in the scorer."
    )


def replay_issues(summary):
    """Report recorded failures even for older replays without backend metadata."""
    if summary.get("stopped"):
        yield "Replay stopped early."
    if summary.get("tracking_backend_used") == "kalman":
        yield "Tracker fell back to Kalman."
    for warning in summary.get("degradation_warnings") or []:
        if warning.get("component") in (
            "sam2",
            "sam3",
            "detector",
            "window_labels",
            "whole_match",
        ):
            yield f"Degraded {warning['component']}. Check the replay summary."
    wl = summary.get("window_labels") or {}
    if wl.get("aborted") or wl.get("request_errors") or wl.get("lineup_failed"):
        yield "Degraded final labels. Check reader access and the replay summary."


def verify(job, record, *, meta=None, replay_dir=None):
    if job["status"] != "done" or job["match_key"] != record["match"]:
        raise ValueError("No completed job for this match.")
    if replay_dir is None:
        replay_dir = ROOT / "web/replays" / job["job_id"]
    if meta is None:
        meta = read(replay_dir / "meta.json")
    summary = meta["summary"]
    if (
        job["replay"].get("status") != "complete"
        or job["replay"].get("match_key") != record["match"]
    ):
        raise ValueError("Replay incomplete. Check the job log.")
    issues = list(replay_issues(summary))
    if issues:
        raise ValueError(" ".join(issues))
    if record["settings"]["window_labels"] and not summary.get("window_labels"):
        raise ValueError(
            "Missing final labels. Check reader access and the replay summary."
        )
    timing = summary.get("timings") or job["timings"]
    expected = record["settings"]["tracking_backend"]
    actual = summary.get("tracking_backend_used")
    if actual and actual != expected:
        raise ValueError(
            f"Expected {expected}, got {actual}. Check the job log for tracker fallback."
        )
    if expected == "sam3" and not (
        timing.get("sam3_tracking") or timing.get("sam_views_wall")
    ):
        raise ValueError(
            "Missing SAM 3 timing. Check for Kalman fallback in the job log."
        )
    if expected == "detector" and (
        actual != expected or not timing.get("detector_tracking")
    ):
        raise ValueError("Missing detector tracking or timing.")
    if record["settings"].get("whole_match"):
        from web.field.hindsight import FILENAME

        paths = summary.get("whole_match", {})
        if paths.get("status") != "complete" or not (replay_dir / FILENAME).is_file():
            raise ValueError("Missing whole-match result. Check the replay summary.")
        requested_models = record["settings"].get("whole_match_models", "standard")
        if paths.get("models", "standard") != requested_models:
            raise ValueError(f"Whole-match model fallback: {paths.get('model_error', 'unexpected models')}")
        if record["settings"].get("whole_match_reuse") and paths.get("reused") is not True:
            reason = paths.get("reuse_error") or "no matching analysis evidence"
            raise ValueError(f"Whole-match evidence reuse failed: {reason}.")
    return summary


def saved(name=None):
    if name is None:
        paths = sorted(
            RUNS.glob("*/job.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True
        )
        name = next(
            (p.parent.name for p in paths if read(p).get("status") == "done"), None
        )
        if not name:
            raise ValueError(
                "No completed dev run. Use --replay ID for an existing scorer replay."
            )
    folder = run_dir(name)
    job, record = read(folder / "job.json"), read(folder / "input.json")
    summary = verify(job, record)
    timings = summary.get("timings") or job["timings"]
    return {
        **record,
        "name": name,
        "job_id": job["job_id"],
        "wall_final_s": job["wall_final_s"],
        "calibration": summary.get("calibration_version"),
        "roster": [job["replay"].get(side + "_teams") for side in ("red", "blue")],
        "match_roster": summary.get("whole_match", {}).get("roster"),
        "tracking_s": timings.get("sam_views_wall")
        or timings.get("detector_tracking")
        or timings.get("sam3_tracking"),
        "analysis_loop_s": timings.get("analysis_loop"),
        "whole_match_s": timings.get("whole_match"),
        "corner_versions": {
            name: view.get("version_id")
            for name, view in (summary.get("corner_calibration") or {}).items()
            if isinstance(view, dict)
        },
        "orientation": {
            name: view.get("status")
            for name, view in (summary.get("camera_orientation") or {}).items()
            if isinstance(view, dict)
        },
    }


def evaluate(replay, *, whole_match=False, measured_only=False):
    from scripts.score_ground_truth import score_replay

    if not re.fullmatch("[A-Za-z0-9-]+", replay):
        raise ValueError("Use a replay ID or unique prefix.")
    result = score_replay(replay, whole_match=whole_match, measured_only=measured_only)
    if result.get("error"):
        raise ValueError(result["error"])
    if not result["headline"]["n_processed"]:
        raise ValueError("No processed hand-labelled samples to score.")
    return result


def comparison(a, b, *, whole_match=False, measured_only=False):
    if a["job_id"] == b["job_id"]:
        raise ValueError("Choose two different runs.")
    # Compare scheduled teams where recorded. Resolved labels may differ by design.
    roster = (
        "match_roster" if a.get("match_roster") and b.get("match_roster") else "roster"
    )
    for key in ("match", "fingerprint", roster, "calibration"):
        if a[key] != b[key]:
            raise ValueError(f"Cannot compare runs with different {key}.")
    if a["settings"]["auto_period_only"] != b["settings"]["auto_period_only"]:
        raise ValueError("Cannot mix auto-only and full-match runs.")
    if whole_match:
        from web.field.hindsight import FILENAME

        for key in ("corner_versions", "orientation"):
            if a.get(key) != b.get(key):
                raise ValueError(f"Whole-match runs have different {key}.")

        def grid(row):
            path = ROOT / "web/replays" / row["job_id"] / FILENAME
            if not path.is_file():
                raise ValueError("No complete whole-match paths for this replay.")
            paths = read(path)
            return (
                paths["summary"].get("processing_ranges"),
                [frame["frame_num"] for frame in paths["frames"]],
            )

        if grid(a) != grid(b):
            raise ValueError("Whole-match paths cover different source frames.")
    changed = {
        k: [a["settings"].get(k), b["settings"].get(k)]
        for k in sorted(a["settings"].keys() | b["settings"].keys())
        if a["settings"].get(k) != b["settings"].get(k)
    }

    def metrics(row):
        score = evaluate(
            row["job_id"], whole_match=whole_match, measured_only=measured_only
        )
        h = score["headline"]
        return {
            "time_s": row["wall_final_s"],
            "tracking_s": row.get("tracking_s"),
            "analysis_loop_s": row.get("analysis_loop_s"),
            "whole_match_s": row.get("whole_match_s"),
            "visible_samples": h["n_processed"],
            "coverage": h["coverage"],
            "label_correct": h["label_correct"],
            "label_wrong": h["label_wrong"],
            "error_m": h["err"]["mean"],
            "misid_s": score["identity"]["misid_s"],
        }

    x, y = metrics(a), metrics(b)
    if whole_match and x["visible_samples"] != y["visible_samples"]:
        raise ValueError("Whole-match runs cover different numbers of hand labels.")
    delta = {k: None if x[k] is None or y[k] is None else y[k] - x[k] for k in x}
    return {
        "baseline": x,
        "candidate": y,
        "delta": delta,
        "changed": changed,
        "whole_match": whole_match,
        "measured_only": measured_only,
    }


def dispatch(args, argv):
    if args.task == "train":
        from deploy.runpod import training_times

        return training_times.run(ROOT, args)
    if args.task == "list":
        for match, note in MATCHES.items():
            print(f"{match:20} {labels(match)} labelled · {note}")
        return 0
    if getattr(args, "match", None) and not re.fullmatch(
        r"[0-9]{4}[A-Za-z0-9]+_(?:qm\d+|(?:ef|qf|sf|f)\d+m\d+)", args.match
    ):
        raise ValueError("Expected a TBA match key such as 2026cur_qm8.")
    # Docker-only checkouts have no inference Python on the host.
    packages = ["cv2", "scipy", "pupil_apriltags"]
    if args.task == "gpu":
        packages = ["httpx"] if args.workload == "training" else ["httpx", "scipy"]
    if args.task == "prepare" and not args.video:
        packages.extend(("httpx", "yt_dlp"))
    if args.task == "run" and not args.dry_run:
        packages.append("websockets")
    if any(importlib.util.find_spec(p) is None for p in packages):
        if os.environ.get("PARALLAX_DEV_CLIENT"):
            raise ValueError(
                "Missing host packages. Check launcher/requirements-dev.txt."
            )
        if not shutil.which("uv"):
            raise ValueError(
                "Install uv for the host match client or install the native environment."
            )
        return subprocess.call(
            [
                "uv",
                "run",
                "--no-project",
                "--python",
                "3.12",
                "--with-requirements",
                "launcher/requirements-dev.txt",
                "python",
                "-m",
                "launcher",
                *argv,
            ],
            env={**os.environ, "PARALLAX_DEV_CLIENT": "1"},
        )
    if args.task == "gpu":
        from deploy.runpod.gpu_plan import display

        return display(args)
    if args.task in ("evaluate", "compare") and args.whole_match and not args.json:
        print(
            "Whole-match paths",
            "(measured only)" if args.measured_only else "(including estimates)",
        )
    if args.task == "prepare":
        prepare(args.match, args.video)
    elif args.task == "run":
        run(args)
    elif args.task == "evaluate":
        from scripts.score_ground_truth import print_robots

        result = evaluate(
            args.replay or saved(args.name)["job_id"],
            whole_match=args.whole_match,
            measured_only=args.measured_only,
        )
        if args.replay:
            path = ROOT / "web/replays" / result["replay_id"] / "meta.json"
            if path.is_file():
                result["warnings"].extend(
                    replay_issues(read(path).get("summary") or {})
                )
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print_robots(result)
    else:
        result = comparison(
            saved(args.baseline),
            saved(args.candidate),
            whole_match=args.whole_match,
            measured_only=args.measured_only,
        )
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(
                "Changed settings:",
                json.dumps(result["changed"])
                if result["changed"]
                else "none (repeat or code change)",
            )
            print(f"{'Metric':18} {'Baseline':>12} {'Candidate':>12} {'Delta':>12}")
            for key in result["delta"]:
                cells = [
                    result[side][key] for side in ("baseline", "candidate", "delta")
                ]
                print(
                    f"{key:18}"
                    + "".join(
                        f"{v:13.4f}" if v is not None else f"{'—':>13}" for v in cells
                    )
                )
    return 0
