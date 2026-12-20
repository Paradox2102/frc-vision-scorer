"""Reproducible, read-only archive experiment. Run with python -m scripts.hindsight."""

import argparse
import hashlib
import json
import math
import os
import sqlite3
import time
from collections import Counter
from contextlib import closing, suppress
from dataclasses import asdict
from pathlib import Path

from launcher.dev import replay_issues
from scripts import score_ground_truth as gt
from web.field.hindsight import archive
from web.field.hindsight.evidence import SCHEMA, Config

HOME = gt.REPO / ".parallax-dev/hindsight"
MATCHES = ("2026cur_qm8", "2026casnd_qm14", "2026hop_qm45", "2025hop_qm2")


def private(path):
    path = Path(path).resolve()
    if not path.is_relative_to(HOME) or path == HOME:
        raise ValueError("use a new path under .parallax-dev/hindsight")
    return path


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def file_hash(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def save(path, data):
    path = private(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as dest:
        json.dump(data, dest, separators=(",", ":"), allow_nan=False)


def load(path, expected=None):
    data = json.loads(private(path).read_text())
    if expected and digest(data) != expected:
        raise ValueError("changed cache or input")
    return data


def health(row, summary, roster):
    if row["status"] != "complete":
        raise ValueError("incomplete replay")
    if Counter(roster.values()) != {"red": 3, "blue": 3}:
        raise ValueError("missing roster")
    if issues := list(replay_issues(summary)):
        raise ValueError(" ".join(issues))
    wl = summary.get("window_labels") or {}
    student = wl.get("student") or {}
    timing = summary.get("timings") or {}
    config = summary.get("config") or {}
    if not wl.get("windows") or wl.get("deadline_partial") or student.get("fallback"):
        raise ValueError("missing, partial or fallback labels")
    if timing.get("jev.errors") or timing.get("jev.quota_errors"):
        raise ValueError("failed requests")
    if summary.get("timer_gate_fallback") or not summary.get("calibration_version"):
        raise ValueError("missing calibration or timer")
    backend = summary.get("tracking_backend_used")
    if (backend and backend != config.get("tracking_backend", "sam3")) or not (
        timing.get("sam3_tracking") or timing.get("sam_views_wall")
    ):
        raise ValueError("backend mismatch or missing SAM timing")
    reader = student.get("reader") or wl.get("reader")
    if config.get("window_labels_reader") not in (None, reader):
        raise ValueError("reader mismatch")
    warnings = []
    if not backend or not reader or not config.get("tracking_backend"):
        warnings.append("historical backend or reader not fully recorded")
    if summary.get("degradation_warnings"):
        warnings.append("other degradation warning")
    for side in ("blue", "red"):
        recorded = set(json.loads(row[side + "_teams"] or "[]"))
        expected = {k for k, v in roster.items() if v == side}
        if not recorded - {None} <= expected:
            raise ValueError("roster conflict")
        if recorded != expected:
            warnings.append("partial replay lineup")
    return backend, reader, warnings


def validate_source(meta, fps, fp, docs, *, simulated=False):
    if (
        not fp
        or not fps
        or not math.isfinite(fps)
        or fps <= 0
        or not docs
        or any(d["video"].get("fingerprint") != fp for d in docs)
    ):
        raise ValueError("missing or mismatched video fingerprint")
    s = meta["summary"]
    periods = {p["label"]: p for p in s["periods"]}
    if not {"auto", "teleop"} <= periods.keys() or len(meta["frames"]) != s["frame_count"]:
        raise ValueError("incomplete periods or frames")
    start = periods["auto"]["start_frame"]
    if simulated:
        # The clock classifier can lag the first simulated field. Keep the
        # delivered grid intact, but verify its origin against the simulator.
        if (
            periods["auto"].get("true_start_frame") != 0
            or not meta["frames"]
            or meta["frames"][0]["frame_num"] != 0
            or not all(
                d.get("source", {}).get("kind") == "manta_sim_truth"
                and d["keyframes"] and d["keyframes"][0]["frame"] == 0
                and all(k.get("src") == "sim" for k in d["keyframes"])
                for d in docs
            )
        ):
            raise ValueError("unverified simulated time origin")
        start = 0
    if any(d.get("match_t0_frame") != start or abs(fps - d["video"]["fps"]) > 0.01 for d in docs):
        raise ValueError("shifted auto or frame rate")
    frames = [f["frame_num"] for f in meta["frames"]]
    ranges = s["processing_ranges"]
    stride = round(fps / s["fps"])
    if (
        not ranges
        or not frames
        or stride < 1
        or frames != [t for a, b in ranges for t in range(a, b + 1, stride)]
    ):
        raise ValueError("shifted or incomplete source grid")
    if frames[0] > start or frames[-1] < periods["teleop"]["end_frame"]:
        raise ValueError("partial processing range")


def score_original(job, meta_path=None):
    score = gt.score_replay(
        job, details=True, force=False, score_shift_m=0, meta_path=str(meta_path) if meta_path else None
    )
    if score.get("error") or score["warnings"] or not score["headline"]["n_processed"]:
        raise ValueError("invalid baseline or alignment")
    return {k: score[k] for k in ("robots", "aggregate", "identity", "window")}


def inputs(row):
    job = row["id"]
    match = row["match_key"]
    path = gt.REPLAYS_DIR / job / "meta.json"
    diag = gt.REPO / "web/uploads" / f"diagnostic_{job}.jsonl"
    video = gt._resolve(row["source_video_path"])
    if not video:
        raise ValueError("missing video")
    intervals = archive.segments(gt.DB_PATH, job)
    docs = gt.list_gt(match)
    roster = gt.match_roster(match)
    hashes = {
        "meta": file_hash(path),
        "diagnostic": file_hash(diag) if diag.exists() else None,
        "segments": digest([asdict(a) for a in intervals]),
        "roster": digest(roster),
        "video": file_hash(video),
        "gt": digest(docs),
    }
    return hashes, path, diag, video, intervals, docs, roster


def check_original(entry):
    row = gt.replay_row(entry["id"])
    if (
        row["status"] != "complete"
        or row["match_key"] != entry["match"]
        or inputs(row)[0] != entry["hashes"]
    ):
        raise ValueError("changed original input")


def subset(d, keys):
    return {k: d[k] for k in keys.split() if k in d}


def snapshot(row, folder, cfg, seen):
    job = row["id"]
    if row["status"] != "complete":
        raise ValueError("incomplete replay")
    path = gt.REPLAYS_DIR / job / "meta.json"
    raw_meta = path.read_bytes()
    meta = json.loads(raw_meta)
    s = meta["summary"]
    backend, reader, warnings = health(row, s, gt.match_roster(row["match_key"]))
    hashes, path, diag, video, assignments, docs, roster = inputs(row)
    if hashes["meta"] != hashlib.sha256(raw_meta).hexdigest():
        raise ValueError("changed replay during inventory")
    if row["frame_count"] != len(meta["frames"]) or not assignments:
        raise ValueError("incomplete rows or identity segments")
    fps, fp = gt._probe_fps(video), gt.video_fingerprint(video)
    validate_source(meta, fps, fp, docs)
    cuts, mode = archive.boundaries(diag, cfg)
    if mode != "exact":
        warnings.append(mode + " boundaries")
    corners = s.get("corner_calibration") or {}
    epochs = sorted(
        {
            seg[k]
            for c in corners.values()
            for seg in c.get("segments", [])
            for k in ("from_frame", "until_frame")
            if seg.get(k) is not None
        }
    )
    if len(corners) != 2 or any(c.get("status") == "dropped" for c in corners.values()):
        warnings.append("missing or dropped corner calibration")
    # Only the scorer needs team_number. Never export a config, requests,
    # annotations' notes, raw diagnostic log, path or crop to a compute host.
    shadow = {
        "summary": subset(s, "periods processing_ranges fps frame_count"),
        "frames": [
            {
                **subset(f, "frame_num i t"),
                "robots": [subset(r, "slot team_number field_pos state view") for r in f["robots"]],
            }
            for f in meta["frames"]
        ],
    }
    truth = [
        {
            **subset(d, "team alliance station match_t0_frame"),
            "video": subset(d["video"], "fps fingerprint"),
            "keyframes": [subset(k, "frame state field_xy") for k in d["keyframes"]],
        }
        for d in docs
    ]
    packet = {
        "meta": shadow,
        "epochs": epochs,
        "roster": roster,
        "fps": fps,
        "fingerprint": fp,
        "boundaries": [asdict(b) for b in cuts],
        "assignments": [asdict(a) for a in assignments],
    }
    content = digest(packet)
    if content in seen:
        raise ValueError("duplicate input")
    packet["evaluation"] = truth
    cached = folder / (content + ".json")
    save(cached, packet)
    if load(cached) != packet:
        raise ValueError("round trip changed rows")
    baseline = score_original(job)
    if baseline != score_original(job, cached_shadow(folder, content, shadow)):
        raise ValueError("shadow changed samples or scores")
    calls = s.get("window_labels_digit_calls") or {}
    entry = {
        "id": job,
        "match": row["match_key"],
        "created": row["created_at"],
        "hashes": hashes,
        "packet": digest(packet),
        "content": content,
        "baseline": digest(baseline),
        "backend": backend,
        "sam_seconds": s["timings"].get("sam3_tracking"),
        "reader": reader,
        "settings_hash": digest(s.get("config")),
        "warnings": warnings,
        "diagnostic": True,
        "boundaries": mode,
        "calibration": s["calibration_version"],
        "corners": {k: subset(v, "status version_id") for k, v in corners.items()},
        "windows": s["window_labels"]["windows"],
        "fingerprints": len(calls.get("fingerprints") or {}),
        "cache_windows": len(calls.get("calls") or {}),
        "video_fingerprint": fp,
        "adjustment": s.get("output_center_push"),
        "fill": bool(s.get("label_fill")),
    }
    check_original(entry)
    seen.add(content)
    return entry


def cached_shadow(folder, content, shadow):
    path = folder / (content + ".baseline.json")
    save(path, shadow)
    if load(path) != shadow:
        raise ValueError("changed baseline geometry or identity")
    return path


def inventory(out, per_match):
    out = private(out)
    folder = out.with_suffix(".inputs")
    if out.suffix != ".json" or out.exists() or per_match < 1:
        raise ValueError("need fresh manifest and positive repeat count")
    folder.mkdir(parents=True, exist_ok=False)
    chosen, exclusions, seen = [], [], set()
    cfg = Config()
    with closing(sqlite3.connect(gt.DB_PATH.as_uri() + "?mode=ro", uri=True)) as con:
        con.row_factory = sqlite3.Row
        for match in MATCHES:
            count = 0
            for row in con.execute(
                "SELECT * FROM replays WHERE match_key=? ORDER BY created_at DESC,id", (match,)
            ):
                if count >= per_match:
                    reason = "older than selection"
                else:
                    try:
                        entry = snapshot(row, folder, cfg, seen)
                    except (ValueError, KeyError, FileNotFoundError) as exc:
                        reason = str(exc)
                    else:
                        chosen.append(entry)
                        count += 1
                        continue
                exclusions.append({"id": row["id"], "match": match, "reason": reason})
            print(match, count, "verified baselines", flush=True)
    save(out, {"schema": SCHEMA, "config": asdict(cfg), "entries": chosen, "excluded": exclusions})


def experiment(packet, cfg, dest, hidden=()):
    import resource

    from web.field.hindsight.confidence import resolve
    from web.field.hindsight.evidence import Assignment, Boundary
    from web.field.hindsight.fragments import build, graph
    from web.field.hindsight.project import project
    from web.field.hindsight.solver import Problem

    start = time.monotonic()
    deadline = start + cfg.budget_s
    meta = packet["meta"]
    samples, rows = archive.observations(meta, packet["fps"])
    cuts = [Boundary(**b) for b in packet["boundaries"]]
    fs = build(rows, cuts, packet["epochs"], cfg)
    edges = graph(fs, cfg)
    assignments = [Assignment(**a) for a in packet["assignments"]]
    reads, counts = archive.retained(meta, fs, assignments, packet["roster"], cfg)
    if hidden:
        if set(hidden) - {r.ref for r in reads}:
            raise ValueError("unknown read reference")
        reads = [r for r in reads if r.ref not in hidden]
        counts["masked"] = len(set(hidden))
    frozen = {
        "schema": SCHEMA,
        "samples": [asdict(t) for t in samples],
        "fragments": [{"id": f.id, "reasons": f.reasons, "rows": [r.key for r in f.rows]} for f in fs],
        "links": [asdict(e) for e in edges],
        "reads": [asdict(r) for r in reads],
        "counts": counts,
    }
    save(dest / "graph.json", frozen)
    if len({r.burst for r in reads}) < cfg.min_reads:
        raise ValueError("inconclusive: too few independent reads")
    result = {
        "fragments": len(fs),
        "candidates": len(edges),
        "counts": counts,
        "cuts": dict(Counter(k for f in fs for k in f.reasons)),
        "graph": digest(frozen),
    }
    for label, links in (("control", []), ("candidate", edges)):
        before = time.monotonic()
        sol = resolve(Problem(fs, links, reads, tuple(packet["roster"]), cfg), deadline=deadline)
        elapsed = time.monotonic() - before
        shadow, output = project(meta, fs, sol)
        output.update(schema=SCHEMA, graph=result["graph"])
        save(dest / label / "meta.json", shadow)
        save(dest / label / "solution.json", output)
        result[label] = {
            "meta": digest(shadow),
            "solution": digest(output),
            "seconds": elapsed,
            "calls": sol.calls,
            "links": len(sol.links),
            "named": sum(map(bool, sol.names.values())),
        }
    return dict(
        result,
        status="optimal",
        wall_s=time.monotonic() - start,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )


def one_run(job):
    manifest, entry, dest, cfg, detached, hidden = job
    dest.mkdir()
    try:
        if not detached:
            check_original(entry)
        packet = load(manifest.with_suffix(".inputs") / (entry["content"] + ".json"), entry["packet"])
        packet.pop("evaluation")
        if digest(packet) != entry["content"]:
            raise ValueError("packet content changed")
        result = experiment(packet, cfg, dest, hidden)
        if not detached:
            check_original(entry)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        result = {"status": "incomplete", "error": str(exc)}
    save(dest / "result.json", result)
    # A detached worker must still return its result if the SSH client closes.
    with suppress(BrokenPipeError):
        print(dest.name, result["status"], result.get("error", result.get("wall_s")), flush=True)
    return result


def solve(args):
    from concurrent.futures import ProcessPoolExecutor

    manifest = load(args.manifest)
    entries = manifest["entries"]
    if (
        not entries
        or manifest["schema"] != SCHEMA
        or manifest["config"] != asdict(Config())
        or len({e["content"] for e in entries}) != len(entries)
    ):
        raise ValueError("empty, repeated or incompatible inventory")
    selected = list(range(len(entries))) if args.case is None else [args.case]
    if (args.hide_read and args.case is None) or not set(selected) <= set(range(len(entries))):
        raise ValueError("choose one valid --case to mask a read")
    if not math.isfinite(args.budget_s) or args.budget_s <= 0 or args.workers < 1:
        raise ValueError("positive finite time budget and worker count required")
    private(args.out).mkdir(parents=True, exist_ok=False)
    cfg = Config(**dict(manifest["config"], budget_s=args.budget_s))
    save(args.out / "config.json", asdict(cfg))
    jobs = [
        (args.manifest, e, args.out / f"{i:02d}-{e['match']}", cfg, args.detached, args.hide_read)
        for i, e in enumerate(entries)
        if i in selected
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(one_run, jobs))
    save(
        args.out / "index.json",
        {
            "manifest": str(args.manifest.relative_to(HOME)),
            "checksum": digest(manifest),
            "results": results,
            "config": digest(asdict(cfg)),
            "detached": args.detached,
            "cases": selected,
            "masked": args.hide_read,
        },
    )
    if any(r["status"] != "optimal" for r in results):
        raise SystemExit("Incomplete candidate. Do not promote.")


def comparison(folder, entry, packet, result):
    from web.field.hindsight import evaluate

    graph = load(folder / "graph.json", result["graph"])
    metas = {"baseline": packet["meta"]}
    solutions = {}
    for name in ("control", "candidate"):
        metas[name] = load(folder / name / "meta.json", result[name]["meta"])
        solutions[name] = load(folder / name / "solution.json", result[name]["solution"])
        if solutions[name]["graph"] != digest(graph):
            raise ValueError("different graph")
    scores = {}
    for period in ("full", "auto"):
        for radius in (1.0, 0.5):
            arms = {
                name: evaluate.score(packet, entry["match"], meta, period, radius)
                for name, meta in metas.items()
            }
            baseline = arms["baseline"]
            if (
                period == "full"
                and radius == 1
                and digest(subset(baseline, "robots aggregate identity window")) != entry["baseline"]
            ):
                raise ValueError("baseline does not reproduce score_replay")
            view = evaluate.paired(arms, packet, graph)
            view["paths"] = evaluate.paths(baseline, packet, graph, solutions["candidate"])
            scores[f"{period}/{radius}"] = view
    return scores


def compare(args):
    from statistics import mean

    if args.report.suffix != ".md" or args.report.exists() or args.report.with_suffix(".json").exists():
        raise ValueError("use a fresh Markdown report path")
    index = load(args.run / "index.json")
    manifest = private(HOME / index["manifest"])
    records = load(manifest, index["checksum"])
    if digest(load(args.run / "config.json")) != index.get("config", digest(records["config"])):
        raise ValueError("modified solver config")
    if not index["results"] or any(r["status"] != "optimal" for r in index["results"]):
        raise ValueError("incomplete solve cannot enter a comparison")
    summaries, reports = [], []
    cases = index.get("cases", range(len(records["entries"])))
    for i, result in zip(cases, index["results"], strict=True):
        entry = records["entries"][i]
        path = manifest.with_suffix(".inputs") / (entry["content"] + ".json")
        packet = load(path, entry["packet"])
        label = f"{i:02d}-{entry['match']}"
        scores = comparison(args.run / label, entry, packet, result)
        reports.append({"label": label, "match": entry["match"], "scores": scores})
        graph = scores["full/1.0"]["paths"]
        counts = result["counts"]
        reads = sum(n for k, n in counts.items() if k.startswith("kept:")) - counts.get("masked", 0)
        summaries.append(
            f"| {label} | {reads} | {counts.get('ambiguous_cut', 0)} | "
            f"{graph.get('retained', 0)} | {graph.get('available_lost', 0)} | "
            f"{graph.get('pruned', 0)} | {result['wall_s']:.2f} | {result['peak_mib']:.1f} |"
        )
    lines = [
        "# Hindsight archive comparison",
        "",
        "Historical, diagnostic only. No new model calls. Times are source frames in the paired JSON.",
        "Visible keyframes sampled every 0.25 s. Each match has equal weight in the macro mean.",
        "",
        "| Run | Reads | Cut intervals | Retained | Available but lost | Pruned | Wall s | Peak MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *summaries,
    ]
    for key in reports[0]["scores"]:
        lines.extend(
            [
                "",
                "## " + key,
                "",
                "| Run | Arm | Correct % | Wrong s | Unknown s | Missing s | Excluded s | Coverage % |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        groups = {}
        for row in reports:
            for arm, stats in row["scores"][key]["pooled"].items():
                v, c = stats["visible"], stats["counts"]
                values = [
                    100 * c["n_correct"] / c["n_processed"],
                    c["n_wrong"] * 0.25,
                    c["n_unlabeled"] * 0.25,
                    c["n_missing"] * 0.25,
                    (v["n"] - v["n_processed"]) * 0.25,
                    100 * v["coverage"],
                ]
                groups.setdefault(arm, {}).setdefault(row["match"], []).append(values)
                lines.append(
                    f"| {row['label']} | {arm} | " + " | ".join(f"{x:.2f}" for x in values) + " |"
                )
        for arm, matches in groups.items():
            means = [[mean(xs) for xs in zip(*repeats)] for repeats in matches.values()]
            for name, values in [*zip(matches, means), ("Macro", list(map(mean, zip(*means))))]:
                lines.append(f"| {name} | {arm} | " + " | ".join(f"{x:.2f}" for x in values) + " |")
    save(args.report.with_suffix(".json"), reports)
    with args.report.open("x") as dest:
        dest.write("\n".join(lines) + "\n")
    print(len(reports), "paired runs")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inv = commands.add_parser("inventory")
    inv.add_argument("--out", type=private, required=True)
    inv.add_argument("--per-match", type=int, default=2)
    run = commands.add_parser("solve")
    inputs_group = run.add_mutually_exclusive_group(required=True)
    inputs_group.add_argument("--manifest", type=private)
    inputs_group.add_argument("--bundle", type=private)
    run.add_argument("--gt-dir", type=Path, help="Evaluation-only root containing MATCH/TEAM.json")
    run.add_argument("--repeat", action="store_true", help="Check fused solve determinism")
    run.add_argument(
        "--revisit-fast-links", action="store_true",
        help="Leave fused links that require measurement slack open to reassignment",
    )
    run.add_argument("--out", type=private, required=True)
    run.add_argument("--mode", required=True, choices=["archive", "fused"])
    run.add_argument(
        "--detached",
        action="store_true",
        help="Use the verified packets on a compute host without the source DB.",
    )
    run.add_argument("--case", type=int, help="Zero-based manifest entry for a single-case solve")
    run.add_argument(
        "--hide-read", action="append", default=[], help="Mask a retained read by reference"
    )
    run.add_argument("--budget-s", type=float, default=Config().budget_s)
    run.add_argument("--workers", type=int, default=1)
    report = commands.add_parser("compare")
    report.add_argument("--run", type=private, required=True)
    report.add_argument("--report", type=private, required=True)
    audit = commands.add_parser("verify")
    audit.add_argument("--manifest", type=private, required=True)
    summary = commands.add_parser("summarize", help="Aggregate paired fused reports")
    summary.add_argument("--runs", nargs="+", required=True, type=private)
    summary.add_argument("--out", type=private, required=True)
    args = parser.parse_args()
    if args.command == "inventory":
        inventory(args.out, args.per_match)
    elif args.command == "summarize":
        from scripts.hindsight_fused import summarize

        summarize(args.runs, args.out)
    elif args.command == "verify":
        for entry in load(args.manifest)["entries"]:
            check_original(entry)
            folder = args.manifest.with_suffix(".inputs")
            p = load(folder / (entry["content"] + ".json"), entry["packet"])
            load(folder / (entry["content"] + ".baseline.json"), digest(p["meta"]))
        print("Original inputs and cached baselines unchanged")
    elif args.command == "solve":
        if args.mode == "fused":
            if not args.bundle or args.case is not None or args.detached or args.workers != 1:
                parser.error("fused mode requires --bundle and runs one capture at a time")
            from scripts.hindsight_fused import run as solve_fused

            solve_fused(args)
        elif not args.manifest or args.repeat or args.revisit_fast_links or args.gt_dir:
            parser.error("archive mode requires --manifest and no fused options")
        else:
            solve(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
