"""Rescore saved jobs and optional external exports on a common visible sample grid."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import sqlite3
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.score_ground_truth import load_replay, replay_row
from web.field import window_labels as wl
from web.field.auto_calibrate import local_video_for
from web.field.ground_truth import video_fingerprint
from web.field.gt_scoring import ReplayTrack, norm_team, replay_from_meta, score_match

MATCHES = ("2026hop_qm45", "2026casnd_qm14", "2026cur_qm8", "2025hop_qm2")


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def packets(p):
    return subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(p),
            "-map",
            "0:v:0",
            "-c",
            "copy",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ]
    )


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def crab_track(rows, base, measured):
    frames = sorted({int(r["frame"]) for r in rows})
    slots = sorted({str(r["track_id"]) for r in rows})
    ix = {n: i for i, n in enumerate(frames)}
    xy = np.full((len(frames), len(slots), 2), np.nan)
    names = np.full(xy.shape[:2], None, dtype=object)
    seen = set()
    for r in rows:
        n = int(r["frame"])
        check(
            abs(float(r["video_t_s"]) - n / base.src_fps) < 0.001,
            "Crabbots video time mismatch",
        )
        i, j = ix[n], slots.index(str(r["track_id"]))
        check((i, j) not in seen, "duplicate Crabbots slot")
        seen.add((i, j))
        if measured and int(r["pos_source"]) != 0:
            continue
        p = [float(r[k] or "nan") for k in ("x_m", "y_m")]
        if all(map(math.isfinite, p)):
            xy[i, j] = p
            names[i, j] = norm_team(r["team"])
    return ReplayTrack(
        np.array(frames, float),
        slots,
        xy,
        names,
        float(np.median(np.diff(frames))),
        base.ranges,
        base.auto,
        base.src_fps,
        base.fingerprint,
    )


def vision_track(m, f, base, measured):
    a, b = f["tracks_f0"], f["tracks_f1"]
    slots = list(f["tracks"])
    xy = np.full((b - a + 1, len(slots), 2), np.nan)
    names = np.full(xy.shape[:2], None, dtype=object)
    for i, slot in enumerate(slots):
        t = f["tracks"][slot]
        xy[:, i, :] = np.array([t["x"], t["y"]], float).T
        for gap in re.finditer(r"c+|-+", t["pos_state"]):
            if measured or gap[0][0] == "-" or len(gap[0]) > 30:
                xy[gap.start() : gap.end(), i] = np.nan
        names[:, i] = [
            norm_team(m["robots"][slot]["team"]) if g in "CP" else None
            for g in t["id_state"]
        ]
    return ReplayTrack(
        2 * np.arange(a, b + 1, dtype=float),
        slots,
        xy,
        names,
        2,
        base.ranges,
        base.auto,
        base.src_fps,
        base.fingerprint,
    )


def outcomes(result):
    samples = {}
    for robot in result["robots"]:
        team = robot["team"]
        for s in robot["samples"]:
            if s["processed"] and s["state"] == "visible":
                key = team, s["frame"]
                check(key not in samples, "duplicate sample")
                kind = (
                    "miss"
                    if s["slot"] is None
                    else "blank"
                    if s["team"] is None
                    else "ok"
                    if s["team"] == team
                    else "wrong"
                )
                samples[key] = (kind, s["team"])
    return samples


def intervals(samples, fps):
    groups = []
    for (team, n), (kind, label) in sorted(samples.items()):
        if kind != "wrong":
            continue
        if (
            groups
            and groups[-1][:2] == [team, label]
            and n - groups[-1][3] <= math.ceil(fps * 0.375)
        ):
            groups[-1][3] = n
            groups[-1][4] += 1
        else:
            groups.append([team, label, n, n, 1])
    return groups


def summarize(samples, ref, fps):
    check(samples.keys() == ref.keys(), "visible grids differ")
    count = Counter(x[0] for x in samples.values())
    changed = [
        [t, n, *ref[t, n], *v] for (t, n), v in samples.items() if ref[t, n] != v
    ]
    return {
        "counts": [count[k] for k in ("ok", "wrong", "blank", "miss")],
        "wrong": intervals(samples, fps),
        "changed": changed,
    }


def job(name, match, archive=None):
    if archive:
        folder = archive / name
        rec = read(folder / "record.json")
        video = local_video_for(match)
        check(
            rec["match"] == match
            and video
            and video_fingerprint(video) == rec["fingerprint"],
            "archive video mismatch",
        )
        row = {
            "id": rec["job_id"],
            "match_key": match,
            "source_video_path": str(video.resolve()),
        }
        meta = folder / "meta.json"
    else:
        folder = Path(".parallax-dev/runs") / name
        row = replay_row(read(folder / "job.json")["job_id"])
        meta = Path("web/replays") / row["id"] / "meta.json"
    j = read(folder / "job.json")
    check(j["job_id"] == row["id"] and not j.get("error"), "wrong or failed job")
    s = read(meta)["summary"]
    w, t = s["window_labels"], s["timings"]
    check(
        row["match_key"] == match
        and j["ws_status"] == "completed"
        and s["path_source"] == "whole_match"
        and s["tracking_backend_used"] == "detector"
        and s["whole_match"]["status"] == "complete"
        and w["student"]["reader"] == "student_only"
        and not any(
            [
                s["stopped"],
                s.get("degradation_warnings"),
                w.get("lineup_failed"),
                w.get("deadline_partial"),
                w["request_errors"],
                w["aborted"],
                w["student"].get("fallback"),
                w["student"]["jev_digit_calls"],
                t["jev.errors"],
                t.get("jev.quota_errors"),
            ]
        ),
        f"unhealthy job {name}",
    )
    info = {
        "job": name,
        "wall": j["wall_final_s"],
        "vram": j["peak_vram_mib"],
        "timings": t,
        "windows": w,
        "periods": s["periods"],
        "solve": s["whole_match"],
    }
    tracks = [
        load_replay(row, meta_path=meta, whole_match=True, measured_only=x)
        for x in (False, True)
    ]
    if w.get("trial", {}).get("queries"):
        cache = s["window_labels_digit_calls"]
        roster = cache["roster"]
        strong = Counter(
            d[0]
            for calls in cache["calls"].values()
            if (d := wl.digit_decision(calls, roster)) and d[1] >= wl.ANCHOR_MIN_P
        )
        info["anchors"] = [t for t, n in strong.items() if n >= wl.MIN_ANCHORS]
        check(len(info["anchors"]) == w["lineup_rows"], "different lineup card")
    return Path(row["source_video_path"]), info, tracks


def external(args, key, base, docs, video):
    if args.crab and (c := args.crab / "output" / key / "c" / "result.json").exists():
        m = read(c)
        path = args.crab / "inputs" / f"{key}.mp4"
        check(
            m["match_key"] == key
            and digest(path) == m["sha256"]
            and video_fingerprint(path) == docs[0]["video"]["fingerprint"]
            and math.isclose(base.src_fps, m["fps"])
            and m["frame_count"] == docs[0]["video"]["frame_count"],
            "Crabbots source mismatch",
        )
        if digest(video) != m["sha256"]:
            check(packets(video) == packets(path), "video streams differ")
        table = c.with_name("tracks.parquet")
        if table.with_suffix(".csv").exists():
            table = table.with_suffix(".csv")
            with table.open() as fh:
                rows = list(csv.DictReader(fh))
        else:
            import pyarrow.parquet as pq

            rows = pq.read_table(table).to_pylist()
        yield (
            "crab",
            {"source": m, "table": digest(table)},
            [crab_track(rows, base, x) for x in (False, True)],
        )
    if args.vision and (p := args.vision / f"{key}-meta.json").exists():
        frames = args.vision / f"{key}-frames.json"
        m, f = read(p), read(frames)
        with sqlite3.connect("file:frc_scorer.db?mode=ro", uri=True) as db:
            yt = db.execute(
                "select tba_video_key from matches where tba_match_key=?", (key,)
            ).fetchone()[0]
        check(
            key == m["id"] == f["id"]
            and yt
            and yt == m["youtube"]["id"]
            and not m["youtube"]["offset_s"]
            and not m["broadcast_stalls"]["cuts"]
            and math.isclose(base.src_fps, 2 * m["fps"])
            and f["fps"] == m["fps"]
            and abs(2 * m["frames"] - docs[0]["video"]["frame_count"]) <= 1
            and {str(d["team"]) for d in docs}
            == {str(r["team"]) for r in m["robots"].values()}
            and base.auto
            and abs(m["events"]["match_start"] * 2 - base.auto[0]) < base.src_fps,
            "Vision Scout alignment unverified",
        )
        yield (
            "vision",
            {"export": m["exported_at"], "meta": digest(p), "frames": digest(frames)},
            [vision_track(m, f, base, x) for x in (False, True)],
        )


def audit_queries(trial, docs, base, match, anchors):
    """Assign truth to pre-solve slots spatially. Never infer truth from solver IDs."""
    queries = trial.get("queries") or {}
    owner = {
        (slot, fn): str(wid) for wid, (slot, nums, *_) in queries.items() for fn in nums
    }
    frames = [
        {
            "frame_num": n,
            "robots": [
                {"slot": slot, "team_number": owner.get((slot, n)), "field_pos": xy}
                for slot, xy in rows
            ],
        }
        for n, rows in trial["observations"]
    ]
    rt = replay_from_meta(
        {"frames": frames}, src_fps=base.src_fps, fingerprint=base.fingerprint
    )
    rt.auto, rt.ranges = base.auto, base.ranges
    result = score_match(docs, rt, details=True, match_key=match)
    votes = defaultdict(Counter)
    for (team, _), (_, wid) in outcomes(result).items():
        if wid is not None:
            votes[wid][team] += 1
    counts = Counter()
    for wid, (_, _, decision, _, accepted, answer) in queries.items():
        observed = votes[str(wid)]
        kind = ("none" if decision == "none" else "name") if accepted else "review"
        if len(observed) != 1:
            result = "mixed" if observed else "unscored"
        else:
            team = next(iter(observed))
            if answer is None:
                result = "missed_positive" if team in anchors else "absent"
            else:
                result = "correct" if team == answer else "wrong"
        counts[kind + "_" + result] += 1
    return {"counts": dict(counts), "votes": dict(votes)}


def score_frozen(folder, key, base, compare):
    with gzip.open(folder / f"{key}.json.gz", "rt") as stream:
        frozen = json.load(stream)
    for arm in ("routine", "names", "both", "corroborated", "skip"):
        run = frozen["runs"][arm]
        snapshot = run["paths"]

        def track(snapshot=snapshot):
            return replay_from_meta(
                snapshot, src_fps=base.src_fps, fingerprint=base.fingerprint
            )

        paths = track()
        for f in snapshot["frames"]:
            f["robots"] = [r for r in f["robots"] if r["state"] == "visible"]
        info = {
            "queries": frozen["judge"],
            "avoided": run["saved"] if arm != "skip" else frozen["judge"],
        }
        compare(f"{key}-fixed-{arm}", info, [paths, track()])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--crab", type=Path)
    ap.add_argument("--vision", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--matches", nargs="+", default=MATCHES)
    ap.add_argument("--jobs", nargs="+", default=["{}-routine", "{}-main"])
    ap.add_argument(
        "--archive", type=Path, help="Directory of extracted replay bundles"
    )
    ap.add_argument(
        "--frozen",
        type=Path,
        help="Results from scripts.lineup.frozen, indexed by match",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for key in args.matches:
        run_match(args, key)


def run_match(args, key):
    docs = [
        read(p) for p in sorted((Path("data/eval/ground_truth") / key).glob("*.json"))
    ]
    refs = {}

    def compare(name, info, tracks):
        start = time.monotonic()
        for mode, rt in zip(("paths", "observations"), tracks, strict=True):
            check(
                (rt.ranges, rt.auto, rt.src_fps, rt.fingerprint)
                == (base.ranges, base.auto, base.src_fps, base.fingerprint),
                "job input or clock changed",
            )
            for radius in (1, 0.5):
                result = score_match(
                    docs, rt, details=True, match_key=key, match_radius_m=radius
                )
                check(
                    not result["warnings"]
                    and all(
                        x["alignment"] == "fingerprint"
                        or x["alignment"] == "match_t0"
                        and d["match_t0_frame"] == rt.auto[0]
                        for x, d in zip(result["robots"], docs, strict=True)
                    ),
                    "unverified alignment",
                )
                samples = outcomes(result)
                tag = f"{mode}-{radius}"
                info[tag] = summarize(
                    samples, refs.setdefault(tag, samples), rt.src_fps
                )
                print(key, name, tag, *info[tag]["counts"])
        info["rescore_seconds"] = time.monotonic() - start
        (args.out / f"{name}.json").write_text(json.dumps(info, indent=2))

    if args.frozen:
        video, _, tracks = job(key + "-skip", key, args.archive)
        base = tracks[0]
        score_frozen(args.frozen, key, base, compare)
        return

    for i, pattern in enumerate(args.jobs):
        name = pattern.format(key)
        path, info, tracks = job(name, key, args.archive)
        if i == 0:
            base = tracks[0]
            video = path
        if "anchors" in info:
            info["audit"] = audit_queries(
                info["windows"]["trial"], docs, base, key, info["anchors"]
            )
        compare(name, info, tracks)
    for name, info, tracks in external(args, key, base, docs, video):
        compare(f"{name}-{key}", info, tracks)


if __name__ == "__main__":
    main()
