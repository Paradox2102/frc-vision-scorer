"""Build detached whole-match paths from a verified capture or extended tracker trace."""

import argparse
import itertools
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from launcher.dev import replay_issues
from scripts import hindsight as h
from scripts.det_v5.appearance_replay import extract
from scripts.hindsight_panel_archive import camera_version, endgame_frame, load_camera
from scripts.hindsight_panel_study import cameras, check
from scripts.hindsight_panels import add_corner_reads, coverage_packet, layout
from scripts.hindsight_panels import extract as read_panels
from scripts.showcase_accuracy import gt_run_metrics
from web.field.gt_scoring import replay_from_meta, score_match
from web.field.hindsight import capture, panels
from web.field.hindsight.coverage import recover_coverage
from web.field.hindsight.whole_match import recover_corners
from web.field.hindsight.participation_paths import solve


def validate_native_grid(packet, frames):
    """Legacy full-video scans can cover a superset of the requested frames."""
    sampled = packet.get("sampled_frames")
    step = packet.get("step")
    if (
        packet["version"] != 1
        or "coverage_search" in packet
        or type(step) is not int
        or step < 1
        or (
            "sampled_frames" in packet
            and (sampled != frames or any(type(t) is not int for t in sampled))
        )
    ):
        raise ValueError(
            "Expected a standard panel packet matching tracker frames. Regenerate --reads"
        )
    if sampled is None:
        missing = sum(t % step != 0 for t in frames)
        if missing:
            raise ValueError(
                f"Stale panel scan misses {missing} tracker frames. "
                "Remove reads and supplemental scans from the plan and rerun in a fresh output directory"
            )


def project(match, meta, packet, roster, video, uploads, fps):
    summary = meta["summary"]
    views = layout(uploads, match)
    if packet["views"] != views:
        raise ValueError("Panel layout changed")
    event = match.split("_")[0]
    cutoff = endgame_frame(event, summary)
    # Resolve per read. One corner can move independently of the other.
    main = summary["calibration_version"]
    groups = {("main", main): []}
    for index, r in enumerate(packet["reads"]):
        view = r["view"]
        version = main
        if view != "main":
            version = camera_version(
                summary["corner_calibration"][view], r["frame"], cutoff=cutoff
            )
            if not version:
                continue
        groups.setdefault((view, version), []).append(index)
    grid = {
        "roster": roster,
        "skip": round(fps / summary["fps"]),
        "video_sha256": h.file_hash(video),
        "fps": fps,
    }
    projected = defaultdict(list)
    for (view, version), refs in groups.items():
        cam = load_camera(event, view, version, views[view], uploads=uploads)
        subset = dict(
            packet, reads=[packet["reads"][i] for i in refs], views={view: views[view]}
        )
        rows = panels.project_frames(grid, meta["frames"], subset, {view: cam})
        for t, group in rows.items():
            for r in group:
                r["ref"] = refs[r["ref"]]
                r["epoch"] = version
                projected[t].append(r)
    for group in projected.values():
        group.sort(key=lambda r: r["ref"])
    return projected


def transitions(result, fps):
    prev = {}
    switches = continuations = 0
    for robot in result["robots"]:
        last = None
        for r in robot["samples"]:
            if not r["processed"] or r["state"] != "visible" or not r["slot"]:
                continue
            if last and r["rf"] - last["rf"] <= 0.4 * fps and r["slot"] != last["slot"]:
                switches += 1
            prev.setdefault(r["slot"], []).append((r["rf"], robot["team"]))
            last = r
    for rows in prev.values():
        rows.sort()
        continuations += sum(
            t - s <= 0.4 * fps and a != b for (s, a), (t, b) in itertools.pairwise(rows)
        )
    return switches, continuations


def evaluate(candidates, docs, match, roster, fp, fps, *, step=0.25, outcomes=None):
    if not docs or any(d["video"]["fingerprint"] != fp for d in docs):
        raise ValueError("Need annotations for the same video")
    samples = None
    for name, meta in candidates.items():
        rt = replay_from_meta(meta, src_fps=fps, fingerprint=fp)

        def score(radius, period, rt=rt):
            return score_match(
                docs,
                rt,
                match_key=match,
                eval_step_s=step,
                interp_max_gap_s=1.0 if step else 0.0,
                details=True,
                match_radius_m=radius,
                period=period,
                roster=roster,
            )

        res = score(1, "full")
        keys = {
            (r["team"], s["rf"])
            for r in res["robots"]
            for s in r["samples"]
            if s["processed"] and s["state"] == "visible"
        }
        if samples is None:
            samples = keys
        if (
            keys != samples
            or len(keys) != res["headline"]["n_processed"]
            or any(r["alignment"] != "fingerprint" for r in res["robots"])
        ):
            raise ValueError("Different evaluation samples or alignment")
        if outcomes is not None:
            outcomes[name] = {
                (r["team"], s["rf"]): (
                    "miss"
                    if s["dist"] is None
                    else "unnamed"
                    if not s["team"]
                    else "right"
                    if s["team"] == r["team"]
                    else "wrong"
                )
                for r in res["robots"]
                for s in r["samples"]
                if s["processed"] and s["state"] == "visible"
            }
        rates = gt_run_metrics(res)
        switches, continuations = transitions(res, fps)
        auto = score(1, "auto") if rt.auto else None
        yield {
            "match": match,
            "arm": name,
            "samples": len(keys),
            "tracked": rates["tracked"],
            "right": rates["right_team"],
            "wrong": rates["wrong_team"],
            "wrong_s": rates["misid_s"],
            "median_m": rates["pos_err_med_m"],
            "switches": switches,
            "false_continuations": continuations,
            "strict": gt_run_metrics(score(0.5, "full"))["right_team"],
            "auto": gt_run_metrics(auto)["right_team"]
            if auto and auto["headline"]["n_processed"]
            else None,
        }


def captured_trace(manifest, bundle, job, meta, video):
    """Use fused boxes directly from a checksummed capture, excluding the early seed."""
    check(manifest)
    if (
        job["job_id"] != manifest["id"]
        or manifest["video_sha256"] != h.file_hash(video)
        or manifest["summary"]["calibration_version"]
        != meta["summary"]["calibration_version"]
        or manifest["summary"]["output_center_push"]
        != meta["summary"]["output_center_push"]
        or manifest["summary"]["processing_ranges"]
        != meta["summary"]["processing_ranges"]
    ):
        raise ValueError("Different capture, camera or video")
    for logged, frame in zip(bundle["delivered"][0], meta["frames"], strict=True):
        if (
            logged["frame_num"] != frame["frame_num"]
            or len(logged["robots"]) != len(frame["robots"])
            or any(
                any(
                    row.get(k) != r.get(k) for k in ("slot", "team_number", "field_pos")
                )
                for row, r in zip(logged["robots"], frame["robots"], strict=True)
            )
        ):
            raise ValueError("Delivered rows differ from capture")
    return [
        {
            "frame": u["frame"],
            "det_to_slot": u["assigned"],
            "fused": [
                {
                    "pos": d["pos"],
                    "color": d["color"],
                    "main_box": d["box"],
                    "has_main_box": d["box"] is not None,
                }
                for d in u["dets"]
            ],
        }
        for u in bundle["update"]
        if not u["early"]
    ]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "run",
        type=Path,
        help="Directory with job.json, meta.json and a bundle/ or input.json + trace.json",
    )
    p.add_argument("video", type=Path)
    p.add_argument(
        "--bundle", type=Path, help="Capture directory, defaults to RUN/bundle"
    )
    p.add_argument("--uploads", type=Path, default=Path("web/uploads"))
    p.add_argument(
        "--out",
        type=h.private,
        required=True,
        help="New directory below .parallax-dev/hindsight",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--reads", type=Path, help="Existing hindsight_panels packet for this recording"
    )
    src.add_argument(
        "--roster",
        type=Path,
        help="JSON map from red and blue to lists of team strings",
    )
    corners = p.add_mutually_exclusive_group()
    corners.add_argument(
        "--recover-corners",
        action="store_true",
        help="Rescan both corners for smaller or weaker numbered bumpers",
    )
    corners.add_argument(
        "--corner-reads",
        type=Path,
        help="Reuse corner-reads.json from a previous recovery pass",
    )
    coverage = p.add_mutually_exclusive_group()
    coverage.add_argument(
        "--recover-coverage",
        action="store_true",
        help="Add a 960-pixel scan of all views on the exact tracker frames. Includes corner recovery.",
    )
    coverage.add_argument(
        "--coverage-reads",
        type=Path,
        help="Reuse coverage-reads.json for this recording and tracker grid. Includes corner recovery.",
    )
    p.add_argument(
        "--robot-weights",
        type=Path,
        help="Optional local det_v5 checkpoint for anonymous body detections during --recover-coverage",
    )
    p.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Panel extraction device",
    )
    p.add_argument(
        "--participation", choices=("conservative", "weighted"), default="conservative"
    )
    p.add_argument("--gt-dir", type=Path, help="Optionally score after solving")
    p.add_argument(
        "--ablate",
        action="store_true",
        help="Also solve without S4 or without panel reads",
    )
    a = p.parse_args(argv)
    if a.robot_weights and not a.recover_coverage:
        p.error("--robot-weights requires --recover-coverage")
    if (a.recover_coverage or a.coverage_reads) and not a.corner_reads:
        a.recover_corners = True

    return a


def run(a, *, paired=False):
    """In paired mode keep the standard solution alongside optional recovery."""

    def load(key):
        return json.loads((a.run / (key + ".json")).read_bytes())

    start = time.monotonic()
    job, meta = map(load, ("job", "meta"))
    bundle_dir = a.bundle or a.run / "bundle"
    if a.bundle or bundle_dir.is_dir():
        manifest, bundle = capture.load_bundle(bundle_dir)
        trace = captured_trace(manifest, bundle, job, meta, a.video)
        record = {**manifest, "settings": manifest["config"]}
        files = ["job", "meta"]
    else:
        record, trace = map(load, ("input", "trace"))
        files = ["job", "meta", "input", "trace"]
    match = record["match"]
    summary = meta["summary"]
    fp = h.gt.video_fingerprint(a.video)
    if (
        not fp
        or fp != record["fingerprint"]
        or job["status"] != "done"
        or job["replay"]["status"] != "complete"
        or job["match_key"] != match
        or job["replay"]["match_key"] != match
        or list(replay_issues(summary))
        or summary["tracking_backend_used"] != record["settings"]["tracking_backend"]
        or not summary.get("window_labels")
        or summary["window_labels"].get("request_errors")
        or summary["window_labels"].get("aborted")
        or summary["window_labels"].get("deadline_partial")
        or (summary["window_labels"].get("student") or {}).get("fallback")
        or summary.get("degradation_warnings")
    ):
        raise ValueError(
            "Expected matching final job without fallback, stop or reader errors"
        )
    fps = replay_from_meta(meta).src_fps
    a.out.mkdir(parents=True, exist_ok=False)
    views = layout(a.uploads, match)
    frames = [f["frame_num"] for f in meta["frames"]]
    if a.roster:
        a.reads = a.out / "reads.json"
        roster = json.loads(a.roster.read_bytes())
        read_panels(
            a.video,
            {k: sorted(v) for k, v in roster.items()},
            views,
            a.reads,
            step=round(fps / summary["fps"]),
            device=a.device,
            source_frames=frames,
        )
    packet = json.loads(a.reads.read_bytes())
    validate_native_grid(packet, frames)
    roster = {t: side for side, teams in packet["roster"].items() for t in teams}
    if bundle_dir.is_dir() and manifest["roster"] != roster:
        raise ValueError("Capture and panel rosters differ")
    standard_count = len(packet["reads"])
    standard = packet
    if a.recover_corners:
        a.corner_reads = a.out / "corner-reads.json"
        read_panels(
            a.video,
            packet["roster"],
            views,
            a.corner_reads,
            step=round(fps / summary["fps"]),
            device=a.device,
            corner_search=True,
            source_frames=frames,
        )
    if a.corner_reads:
        corners = json.loads(a.corner_reads.read_bytes())
        if "sampled_frames" not in packet and "sampled_frames" in corners:
            # Native legacy scans have already passed the full-grid check. Keep
            # their original read indices, including reads outside the match.
            if corners["sampled_frames"] != frames:
                raise ValueError("Corner scan does not match tracker frames")
            grid = set(frames)
            if any(r["frame"] not in grid for r in corners["reads"]):
                raise ValueError("Unexpected corner frame")
            del corners["sampled_frames"]
        packet = add_corner_reads(packet, corners)
    if bundle_dir.is_dir() and not summary.get("corner_calibration"):
        if (
            views != packet["views"]
            or endgame_frame(match.split("_")[0], summary) is not None
        ):
            raise ValueError("Bundle mode requires a single fixed panel layout")
        fixed = cameras(a.uploads, match)

        def project_packet(data):
            return panels.projection(manifest, bundle, data, fixed)
    else:

        def project_packet(data):
            return project(match, meta, data, roster, a.video, a.uploads, fps)

    standard_projected = project_packet(standard) if paired and a.corner_reads else None
    projected = project_packet(packet)
    if a.corner_reads:
        projected = recover_corners(
            projected, standard_count, fps, summary["processing_ranges"]
        )
    if a.recover_coverage:
        a.coverage_reads = a.out / "coverage-reads.json"
        read_panels(
            a.video,
            packet["roster"],
            views,
            a.coverage_reads,
            step=round(fps / summary["fps"]),
            device=a.device,
            coverage_frames=frames,
            robot_weights=a.robot_weights,
        )
    if a.coverage_reads:
        extra = coverage_packet(
            packet, json.loads(a.coverage_reads.read_bytes()), frames
        )
        projected = recover_coverage(
            meta,
            trace,
            roster,
            fps,
            projected,
            project_packet(extra),
            len(packet["reads"]),
        )
    packed = extract(trace, a.video, by_detection=True, main_crop=views["main"])
    ready = time.monotonic()

    def solve_packet(data, reads):
        result = solve(meta, trace, roster, fps, packed, reads, mode=a.participation)
        audit = result["participation"]
        grid = set(frames)
        audit["off_grid_tracker_frames"] = 0  # Enforced before projection.
        audit["panel_grid"] = "exact" if "sampled_frames" in data else "legacy_superset"
        for team, evidence in audit["teams"].items():
            candidates = [
                r for r in data["reads"] if r["frame"] in grid and r["team"] == team
            ]
            evidence["raw_exact_boxes"] = sum(r["text"] == team for r in candidates)
            evidence["roster_corrected_boxes"] = sum(
                r["text"] != team for r in candidates
            )
        return result

    paths = solve_packet(packet, projected)
    solved = time.monotonic()
    if standard_projected is not None:
        h.save(a.out / "extra.json", paths)
        start_standard = time.monotonic()
        paths = solve_packet(standard, standard_projected)
        standard_s = time.monotonic() - start_standard
    hashes = {key: h.file_hash(a.run / (key + ".json")) for key in files}
    if bundle_dir.is_dir():
        hashes["manifest"] = h.file_hash(bundle_dir / "manifest.json")
    h.save(a.out / "paths.json", paths)
    h.save(
        a.out / "inputs.json",
        {
            "match": match,
            "fingerprint": fp,
            "roster": roster,
            "hashes": hashes,
            "reads": h.file_hash(a.reads),
            "corner_reads": h.file_hash(a.corner_reads) if a.corner_reads else None,
            "coverage_reads": h.file_hash(a.coverage_reads)
            if a.coverage_reads
            else None,
            "embeddings": len(packed["keys"]),
            "prepare_s": ready - start,
            "solve_s": standard_s if standard_projected is not None else solved - ready,
            "extra_solve_s": solved - ready if standard_projected is not None else None,
        },
    )
    variants = {"delivered": meta, "whole": paths}
    if a.ablate:
        for name, features, reads in [
            ("paths", None, None),
            ("appearance", packed, None),
            ("panels", None, projected),
        ]:
            variants[name] = solve(
                meta, trace, roster, fps, features, reads, mode=a.participation
            )
    variants["measured"] = measured(paths)
    if a.gt_dir:
        docs = [d for d in h.gt.list_gt(match, a.gt_dir) if d.get("keyframes")]
        rows = list(evaluate(variants, docs, match, roster, fp, fps))
        h.save(a.out / "scores.json", rows)
        print(json.dumps(rows, indent=2))


def measured(paths):
    return dict(
        paths,
        frames=[
            dict(f, robots=[r for r in f["robots"] if r["state"] == "visible"])
            for f in paths["frames"]
        ],
    )


def main():
    os.umask(0o077)
    run(parse_args())


if __name__ == "__main__":
    main()
