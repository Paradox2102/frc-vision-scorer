"""Run paired offline whole-match validation. All paths are relative to checkout root."""

import argparse
import csv
import json
import math
import os
import re
import statistics
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import cv2

from launcher.dev import RUNS
from scripts import hindsight as h
from scripts import whole_match as wm
from scripts import whole_match_review as review
from web.field import ground_truth as gt
from web.field.auto_calibrate import local_video_for
from web.field.hindsight import capture
from web.field.season import layout_for_event
from web.students.paths import BUMPER_WEIGHTS, MODELS

ROOT = gt.REPO
RATES = ("right", "wrong", "tracked", "strict")
OPTIONS = {
    "match",
    "run",
    "video",
    "bundle",
    "uploads",
    "reads",
    "corner_reads",
    "coverage_reads",
    "robot_weights",
    "extra",
    "gt_dir",
    "sim_dir",
    "split",
    "review_only",
    "participation",
    "device",
}


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path = h.private(path)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False)
    os.replace(f.name, path)


def video_info(video, fps, frames):
    cap = cv2.VideoCapture(str(video))
    try:
        result = {
            "name": video.name,
            "fingerprint": gt.video_fingerprint(video),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
    finally:
        cap.release()
    if (
        not math.isclose(result["fps"], fps, abs_tol=1e-5)
        or fps <= 0
        or not frames
        or frames[0]["frame_num"] < 0
        or frames[-1]["frame_num"] >= result["frame_count"]
    ):
        raise ValueError("source clock or duration mismatch")
    return result


def source_revision():
    paths = [
        Path(wm.__file__),
        Path(__file__),
        Path(review.__file__),
        ROOT / "web/field/gt_scoring.py",
        ROOT / "web/field/ground_truth.py",
        ROOT / "scripts/det_v5/appearance_replay.py",
        ROOT / "web/field/window_student.py",
        ROOT / "web/field/calibration.py",
        *ROOT.glob("scripts/hindsight*.py"),
        *ROOT.glob("web/field/hindsight/*.py"),
        *ROOT.glob("web/students/*.py"),
    ]
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "commit": rev.stdout.strip(),
        "source": h.digest({str(p.relative_to(ROOT)): h.file_hash(p) for p in paths}),
    }


def discover(match):
    """Only infer a run when there is exactly one completed capture."""
    candidates = []
    for path in sorted(RUNS.glob("*/job.json")):
        try:
            job = read(path)
        except (OSError, ValueError):
            continue
        if (
            job.get("match_key") == match
            and job.get("status") == "done"
            and (
                (capture.HOME / job["job_id"] / "manifest.json").is_file()
                or (path.parent / "bundle/manifest.json").is_file()
            )
        ):
            candidates.append(path.parent)
    if len(candidates) != 1:
        raise ValueError(
            f"found {len(candidates)} captured runs, specify run explicitly"
        )
    return candidates[0]


def inputs(entry, revision):
    match = entry["match"]
    event = match.split("_")[0]
    run = Path(entry["run"]) if "run" in entry else discover(match)
    video = Path(entry["video"]) if "video" in entry else local_video_for(match)
    if not video:
        raise ValueError("missing cached recording, provide video")
    if entry.get("device", "cuda") not in ("cuda", "cpu"):
        raise ValueError("device must be cuda or cpu")
    uploads = Path(entry.get("uploads", "web/uploads"))
    job = read(run / "job.json")
    jid = job["job_id"]
    if not re.fullmatch(r"[\w-]+", jid) or job["match_key"] != match:
        raise ValueError("job ID or match mismatch")
    meta_path = run / "meta.json"
    if not meta_path.exists():
        meta_path = ROOT / "web/replays" / jid / "meta.json"
    meta = read(meta_path)
    summary = meta["summary"]
    if any(
        r.get("status") == "mirrored"
        for r in (summary.get("camera_orientation") or {}).values()
    ):
        raise ValueError("mirrored captures require orientation-aware panel extraction")
    bundle = Path(
        entry.get(
            "bundle",
            run / "bundle" if (run / "bundle").exists() else capture.HOME / jid,
        )
    )
    manifest = read(bundle / "manifest.json")
    wm.check(manifest)
    for side in ("blue", "red"):
        recorded = job["replay"].get(side + "_teams")
        if recorded:
            teams = json.loads(recorded) if isinstance(recorded, str) else recorded
            if any(
                t is not None and manifest["roster"].get(str(t)) != side for t in teams
            ):
                raise ValueError("replay roster conflict")
    periods = {r["label"]: r for r in summary["periods"]}
    stride = manifest["skip"]
    if (
        not {"auto", "teleop"} <= periods.keys()
        or summary["frame_count"] != len(meta["frames"])
        or stride < 1
        or [f["frame_num"] for f in meta["frames"]]
        != [t for a, b in summary["processing_ranges"] for t in range(a, b + 1, stride)]
        or meta["frames"][0]["frame_num"] > periods["auto"]["start_frame"]
        or meta["frames"][-1]["frame_num"] < periods["teleop"]["end_frame"]
    ):
        raise ValueError("partial match or shifted frame grid")
    if (
        manifest["match"] != match
        or manifest["id"] != jid
        or manifest["config"].get("auto_period_only")
        or job["replay"].get("id", jid) != jid
        or job.get("error")
        or (summary.get("timings") or {}).get("sam_view_retries")
        or summary.get("window_labels", {}).get("lineup_failed")
        or manifest["skip"] != round(manifest["fps"] / summary["fps"])
        or manifest["summary"].get("warnings")
        or manifest["summary"].get("corners", {})
        != {
            k: v.get("version_id")
            for k, v in (summary.get("corner_calibration") or {}).items()
        }
        or manifest["summary"].get("periods") != summary.get("periods")
        or manifest["summary"].get("camera_orientation")
        != summary.get("camera_orientation")
        or not wm.panels.same_fps(wm.replay_from_meta(meta).src_fps, manifest["fps"])
    ):
        raise ValueError("capture, timeline or calibration mismatch")
    info = video_info(video, manifest["fps"], meta["frames"])
    if (
        info["fingerprint"] != manifest["fingerprint"]
        or h.file_hash(video) != manifest["video_sha256"]
    ):
        raise ValueError("video mismatch")
    files = {
        "job": run / "job.json",
        "meta": meta_path,
        "capture": bundle / "manifest.json",
        "layout": uploads / f"composite_layout_{event}.json",
        "s4": MODELS / "s4_embedder.pt",
    }
    for c in manifest["chunks"]:
        if (
            not re.fullmatch(r"\d{5}\.jsonl\.gz", c["name"])
            or h.file_hash(bundle / c["name"]) != c["sha256"]
        ):
            raise ValueError("capture chunk checksum mismatch")
    for p in uploads.glob(f"calibration_{event}_*__*.json"):
        files[p.name] = p
    extra = entry.get("extra", False)
    if type(extra) is not bool or (
        not extra
        and any(k in entry for k in ("corner_reads", "coverage_reads", "robot_weights"))
    ):
        raise ValueError("supplemental inputs require extra=true")
    if entry.get("coverage_reads") and entry.get("robot_weights"):
        raise ValueError("robot_weights only applies to new coverage reads")
    for key in ("reads", "corner_reads", "coverage_reads", "robot_weights"):
        if key in entry:
            files[key] = Path(entry[key])
    if "reads" not in files or (
        extra and not {"corner_reads", "coverage_reads"} <= files.keys()
    ):
        files.update(bumper=BUMPER_WEIGHTS, digits=MODELS / "s1_digits.pt")
    if entry.get("participation", "conservative") not in ("conservative", "weighted"):
        raise ValueError("Invalid participation mode")
    provenance = {
        "participation": entry.get("participation", "conservative"),
        "match": match,
        "revision": revision,
        "extra": extra,
        "device": entry.get("device", "cuda"),
        "job": jid,
        "video": manifest["video_sha256"],
        "layout": layout_for_event(event),
        "hashes": {k: h.file_hash(p) for k, p in files.items()},
    }
    return meta, manifest, video, info, uploads, files, provenance


def solve_once(folder, files, bundle, video, uploads, manifest, provenance):
    cache = folder / "solution"
    if cache.exists():
        receipt = read(cache / "receipt.json")
        if receipt["inputs"] != provenance:
            raise ValueError("inputs or code changed, use a fresh output directory")
        for name, sha in receipt["outputs"].items():
            if h.file_hash(cache / name) != sha:
                raise ValueError("cached output changed")
        return True
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        for key in ("job", "meta"):
            (stage / f"{key}.json").symlink_to(files[key].resolve())
        args = [
            str(stage),
            str(video),
            "--bundle",
            str(bundle),
            "--uploads",
            str(uploads),
            "--out",
            str(stage / "solution"),
            "--device",
            provenance["device"],
            "--participation",
            provenance["participation"],
        ]
        if "reads" not in files:
            h.save(
                stage / "roster.json",
                {
                    a: sorted(t for t, side in manifest["roster"].items() if side == a)
                    for a in ("blue", "red")
                },
            )
            args.extend(["--roster", str(stage / "roster.json")])
        for key in ("reads", "corner_reads", "coverage_reads", "robot_weights"):
            if key in files:
                args.extend(["--" + key.replace("_", "-"), str(files[key])])
        if provenance["extra"] and "coverage_reads" not in files:
            args.append("--recover-coverage")
        wm.run(wm.parse_args(args), paired=True)
        out = stage / "solution"
        hashes = {p.name: h.file_hash(p) for p in out.iterdir()}
        h.save(out / "receipt.json", {"inputs": provenance, "outputs": hashes})
        out.rename(cache)
    return False


def truth(entry, video, info, roster):
    match = entry["match"]
    event = match.split("_")[0]
    if "review_only" in entry:
        if entry["review_only"] is not True or "gt_dir" in entry or "sim_dir" in entry:
            raise ValueError("review_only must be true and exclusive of truth inputs")
        return None, []
    if "sim_dir" in entry:
        from scripts import manta_sim_truth as sim

        if "gt_dir" in entry:
            raise ValueError("choose one truth source")
        try:
            docs = sim.build_gt_docs(match, event, entry["sim_dir"], video, 3, 0.5)
        except SystemExit as exc:
            raise ValueError(str(exc)) from exc
        finally:
            sim.load_truth.cache_clear()
            sim.load_image_truth.cache_clear()
    else:
        base = Path(entry.get("gt_dir", gt.GT_DIR)) / match
        docs = [
            read(p) for p in sorted(base.glob("*.json")) if not p.name.startswith(".")
        ]
        if not docs and "gt_dir" in entry:
            raise ValueError("explicit GT directory contains no annotations for match")
    if len({d["team"] for d in docs}) != len(docs):
        raise ValueError("duplicate truth team")
    kinds = set()
    for doc in docs:
        gt.validate_gt(doc)
        team = doc["team"]
        v = doc["video"]
        if (
            team not in roster
            or doc.get("alliance") not in (None, roster[team])
            or doc["match_key"] != match
            or doc["event_key"] != event
            or v["fingerprint"] != info["fingerprint"]
            or not math.isclose(v["fps"], info["fps"], abs_tol=1e-5)
            or any(
                v.get(k, info[k]) != info[k] for k in ("width", "height", "frame_count")
            )
        ):
            raise ValueError("truth recording, clock or roster mismatch")
        for k in doc["keyframes"]:
            xy = k.get("field_xy")
            if k["frame"] >= info["frame_count"] or (
                k["state"] == "visible"
                and (not xy or len(xy) != 2 or not all(math.isfinite(x) for x in xy))
            ):
                raise ValueError("invalid ground truth frame or position")
        kinds.add(
            "simulation"
            if (doc.get("source") or {}).get("kind") == "manta_sim_truth"
            else "human"
        )
    if len(kinds) > 1:
        raise ValueError("mixed truth sources")
    return next(iter(kinds), None), docs


def compare(arms, docs, match, roster, info, kind):
    outcomes = {}
    sparse = kind in ("blind", "diagnostic")
    rows = list(
        wm.evaluate(
            arms,
            docs,
            match,
            roster,
            info["fingerprint"],
            info["fps"],
            step=0 if sparse else 0.25,
            outcomes=outcomes,
        )
    )
    changes = []
    for row in rows:
        row["source"] = kind
        row["unnamed"] = max(0, row["tracked"] - row["right"] - row["wrong"])
        row["missed"] = 1 - row["tracked"]
        if sparse:
            for k in ("wrong_s", "switches", "false_continuations"):
                row[k] = None
        for k in RATES:
            row[k + "_pp"] = 100 * (row[k] - rows[0][k])
        row["regression"] = (
            row["right_pp"] < 0 or row["wrong_pp"] > 0 or row["tracked_pp"] < 0
        )
        for (team, frame), before in outcomes["delivered"].items():
            after = outcomes[row["arm"]][team, frame]
            if before != after:
                changes.append(
                    {
                        "source": kind,
                        "arm": row["arm"],
                        "team": team,
                        "frame": frame,
                        "before": before,
                        "after": after,
                    }
                )
    return rows, changes


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["split"], r["event"], r["source"], r["arm"]].append(r)
    for (split, event, source, arm), group in sorted(groups.items()):
        yield dict(
            split=split,
            event=event,
            source=source,
            arm=arm,
            matches=len(group),
            samples=sum(r["samples"] for r in group),
            regressions=sum(r["regression"] for r in group),
            **{
                k: statistics.mean(r[k] for r in group)
                for metric in RATES
                for k in (metric, metric + "_pp")
            },
        )


def process(entry, args, revision):
    match = entry["match"]
    folder = h.private(args.out / match)
    folder.mkdir(exist_ok=True)
    meta, manifest, video, info, uploads, files, provenance = inputs(entry, revision)
    roster = manifest["roster"]
    source, docs = truth(entry, video, info, roster)
    if docs:
        h.validate_source(
            meta,
            info["fps"],
            info["fingerprint"],
            docs,
            simulated=source == "simulation",
        )
    cached = solve_once(
        folder, files, files["capture"].parent, video, uploads, manifest, provenance
    )
    cache = folder / "solution"
    timings = read(cache / "inputs.json")
    paths = read(cache / "paths.json")
    arms = {"delivered": meta, "measured": wm.measured(paths), "whole": paths}
    if provenance["extra"]:
        extra = read(cache / "extra.json")
        arms.update(extra_measured=wm.measured(extra), extra=extra)
    job = read(files["job"])
    result = {
        "match": match,
        "event": match.split("_")[0],
        "split": entry.get("split", "unspecified"),
        "cached": cached,
        "provenance": h.digest(provenance),
        "source": source,
        "review": {},
        "wall_final_s": job.get("wall_final_s"),
        "prepare_s": timings["prepare_s"],
        "solve_s": timings["solve_s"],
        "extra_solve_s": timings["extra_solve_s"],
    }
    for name in ("whole", "extra"):
        if name in arms:
            audit = arms[name]["participation"]
            result.setdefault("participation", {})[name] = {
                **audit,
                "teams": {
                    team: {k: v for k, v in info.items() if k != "intervals"}
                    for team, info in audit["teams"].items()
                },
            }
    rows, changes = [], []
    if docs:
        result["truth_sha256"] = h.digest(docs)
        rows, changes = compare(arms, docs, match, roster, info, source)
    else:
        plans = review.sample(
            arms, roster, provenance["video"], args.seed, args.blind, args.targeted
        )
        for kind, tasks in plans.items():
            data = review.packet(match, kind, provenance["video"], tasks, roster)
            stem = f"{match}-{kind}"
            packet_path = folder / f"{kind}.json"
            html = folder / f"{kind}.html"
            if packet_path.exists() and read(packet_path) != data:
                raise ValueError(
                    "review sample changed, use original settings or a fresh directory"
                )
            if tasks and not html.exists():
                temp = folder / f"{kind}.tmp"
                review.export(temp, video, data)
                temp.replace(html)
            write(packet_path, data)
            saved = folder / f"{kind}-labels.json"
            incoming = args.labels / f"{stem}.json" if args.labels else None
            answers = (
                read(saved) if saved.exists() else {"id": data["id"], "labels": {}}
            )
            if incoming and incoming.is_file():
                new = read(incoming)
                if not answers["labels"].keys() <= new["labels"].keys():
                    raise ValueError("label import would discard prior answers")
                answers = new
            marks, stats = review.import_labels(
                data, answers, review.projector(match, meta["summary"], uploads), info
            )
            stats.update(packet=data["id"], labels=h.digest(answers))
            if answers["labels"]:
                write(saved, answers)
            result["review"][kind] = stats
            if marks and stats["answered"] == stats["requested"]:
                scores, diff = compare(arms, marks, match, roster, info, kind)
                rows.extend(scores)
                changes.extend(diff)
    for row in rows:
        row.update(event=result["event"], split=result["split"])
    write(folder / "changes.json", changes)
    result["status"] = (
        "scored" if any(r["source"] != "diagnostic" for r in rows) else "unscored"
    )
    return result, rows


def table(path, rows):
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, newline=""
    ) as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    os.replace(f.name, path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path, help="JSON list of {match, run, ...}")
    p.add_argument("--out", type=h.private, required=True)
    p.add_argument(
        "--labels", type=Path, help="directory of exported packet JSON files"
    )
    p.add_argument("--seed", type=int, default=2102)
    p.add_argument("--blind", type=int, default=24)
    p.add_argument("--targeted", type=int, default=8)
    args = p.parse_args(argv)
    if not 1 <= args.blind <= 200 or not 0 <= args.targeted <= 100:
        p.error("use 1–200 blind and 0–100 targeted samples per match")
    if args.labels and not args.labels.is_dir():
        p.error("missing labels directory")
    entries = read(args.manifest)
    if not isinstance(entries, list) or not entries:
        p.error("expected a nonempty JSON list")
    seen, splits = set(), {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("match"), str):
            p.error("each entry needs a match string")
        match = entry["match"]
        split = entry.get("split", "unspecified")
        if (
            not re.fullmatch(r"[0-9]{4}[a-zA-Z0-9-]+_[a-zA-Z0-9-]+", match)
            or match in seen
            or entry.keys() - OPTIONS
            or split not in ("holdout", "development", "unspecified")
        ):
            p.error("invalid or duplicate match, split, or unsupported option")
        seen.add(match)
        if splits.setdefault(match.split("_")[0], split) != split:
            p.error("one event cannot span development and holdout")
    if args.out.exists() and not args.out.is_dir():
        p.error("output must be a directory")
    args.out.mkdir(parents=True, exist_ok=True)
    revision = source_revision()
    records, rows = [], []
    for entry in entries:
        start = time.monotonic()
        match = entry["match"]
        try:
            record, scores = process(entry, args, revision)
            rows.extend(scores)
        except Exception as exc:  # noqa: BLE001 - isolate each failed match in the report
            record = {
                "match": match,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        record["elapsed_s"] = time.monotonic() - start
        records.append(record)
        print(match, record["status"], record.get("error", ""), flush=True)
        for kind, stats in record.get("review", {}).items():
            if stats["answered"] < stats["requested"]:
                print(
                    f"  {stats['answered']}/{stats['requested']} answered · {match}/{kind}.html"
                )
        if record["status"] == "scored":
            for score in scores:
                print(
                    f"  {score['source']} {score['arm']} · n={score['samples']} · "
                    f"right {score['right']:.1%} ({score['right_pp']:+.1f} pp) · "
                    f"wrong {score['wrong']:.1%} ({score['wrong_pp']:+.1f} pp)"
                    + (" · regression" if score["regression"] else "")
                )
    events = list(summarize(rows))
    table(args.out / "matches.csv", rows)
    table(args.out / "events.csv", events)
    write(
        args.out / "report.json",
        {
            "version": 1,
            "revision": revision,
            "manifest": h.file_hash(args.manifest),
            "seed": args.seed,
            "blind": args.blind,
            "targeted": args.targeted,
            "jobs": records,
            "matches": rows,
            "events": events,
        },
    )
    return int(any(r["status"] == "failed" for r in records))


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", YOLO_OFFLINE="true")
    raise SystemExit(main())
