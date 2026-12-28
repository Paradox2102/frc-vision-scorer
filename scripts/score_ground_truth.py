"""Score pipeline replays against hand-annotated ground-truth robot tracks.

The native evaluator in web/bench aligns hand labels from
data/eval/ground_truth/<match_key>/<team>.json with the replay's frames.

Usage
-----
    .venv/bin/python scripts/score_ground_truth.py --match-key 2026cur_qm8
    .venv/bin/python scripts/score_ground_truth.py --replay 392e78f2 --period auto
    .venv/bin/python scripts/score_ground_truth.py --match-key 2026cur_qm8 --all-replays 6

Importable: ``score_replay(replay_id, period=..., ...) -> dict`` (``{"error": ...}``
on failure, like scripts/ab_qm8.score) for A/B harnesses.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deploy.runpod.native_eval import evaluate  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
GT_DIR = REPO / "data/eval/ground_truth"
DB_PATH = REPO / "frc_scorer.db"
REPLAYS_DIR = REPO / "web" / "replays"
_COLS = "id, created_at, match_key, source_video_path, meta_path, status"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _resolve(stored: Optional[str]) -> Optional[Path]:
    """Stored paths may point into another worktree (.worktrees/main-server/...);
    those dirs are symlinks to the same files, so fall back to this repo."""
    if not stored:
        return None
    p = Path(stored)
    if p.exists():
        return p
    s = str(p)
    for marker in ("/web/uploads/", "/web/replays/", "/data/"):
        if marker in s:
            cand = REPO / (marker.strip("/") + "/" + s.split(marker, 1)[1])
            if cand.exists():
                return cand
    return None


def _db() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise SystemExit(f"DB not found: {DB_PATH}")
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def replay_row(replay_id: str) -> dict:
    """Replay row by id or unique id prefix."""
    con = _db()
    rows = con.execute(f"SELECT {_COLS} FROM replays WHERE id LIKE ? ORDER BY created_at DESC",
                       (replay_id + "%",)).fetchall()
    con.close()
    if not rows:
        raise LookupError(f"no replay {replay_id!r}")
    if len(rows) > 1 and rows[0]["id"] != replay_id:
        raise LookupError(f"replay prefix {replay_id!r} is ambiguous ({len(rows)} rows)")
    return dict(rows[0])


def latest_replays(match_key: str, n: int = 1) -> list[dict]:
    con = _db()
    rows = con.execute(f"SELECT {_COLS} FROM replays WHERE match_key = ? AND status = 'complete' "
                       "ORDER BY created_at DESC LIMIT ?", (match_key, n)).fetchall()
    con.close()
    return [dict(r) for r in rows]


def _probe_fps(path: Path) -> Optional[float]:
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return float(fps) if fps and fps > 1 else None
    except Exception:
        return None


def match_roster(match_key: str) -> dict:
    """{team: alliance} from the TBA roster in the DB (covers no-show teams that
    have no GT doc, so a label of theirs is classified cross/same alliance)."""
    return evaluate("roster", DB_PATH.resolve(), match_key)


def list_gt(match_key: str, gt_dir: Path = GT_DIR) -> list:
    return evaluate("labels", Path(gt_dir).resolve(), match_key)


def video_fingerprint(path) -> str:
    return evaluate("fingerprint", Path(path).resolve())


def _shift_meta(meta: dict, event_key: str, match_key: str, offset_m: float) -> dict:
    if not offset_m:
        return meta
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "meta.json"
        path.write_text(json.dumps(meta))
        return evaluate("shift", path, match_key, offset_m)


def replay_from_meta(meta: dict, *, src_fps=None, fingerprint=None):
    """Expose the native replay arrays to NumPy-based research scripts."""
    from types import SimpleNamespace

    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "meta.json"
        path.write_text(json.dumps(meta))
        row = evaluate("replay-track", path, "--fps", src_fps or 0)
    shape = (len(row["frame_nums"]), len(row["slots"]))
    row["xy"] = np.asarray(row["xy"], dtype=float).reshape(*shape, 2)
    row["teams"] = np.asarray(row["teams"], dtype=object).reshape(shape)
    row["frame_nums"] = np.asarray(row["frame_nums"], dtype=float)
    row["ranges"] = list(map(tuple, row["ranges"]))
    row["auto"] = tuple(row["auto"]) if row["auto"] else None
    row["fingerprint"] = fingerprint
    return SimpleNamespace(**row)


def load_replay(row: dict, score_shift_m: float = 0.0, meta_path=None, *, whole_match=False, measured_only=False):
    path = Path(meta_path) if meta_path else REPLAYS_DIR / row["id"] / "meta.json"
    if not meta_path and not path.exists():
        path = _resolve(row.get("meta_path"))
    if path is None or not path.exists():
        raise FileNotFoundError(f"meta.json missing for replay {row['id']}")
    if measured_only and not whole_match:
        raise ValueError("Use --measured-only with --whole-match.")
    if whole_match:
        meta = evaluate("whole-meta", path.resolve(), row["id"], row.get("match_key") or "",
                        *(["--measured-only"] if measured_only else []))
    else:
        meta = json.loads(path.read_text())
    key = row.get("match_key") or ""
    if score_shift_m:
        meta = _shift_meta(meta, key.split("_")[0], key, score_shift_m)
    video = _resolve(row.get("source_video_path"))
    return replay_from_meta(
        meta, src_fps=_probe_fps(video) if video else None,
        fingerprint=video_fingerprint(video) if video else None,
    )


def score_replay(replay_id: str, *, period: str = "full", match_radius_m: float = 1.0,
                 gt_dir: Path = GT_DIR, force: bool = False, eval_step_s: float = 0.25,
                 lag_ms: float = 0.0, details: bool = False,
                 gt_docs: Optional[list] = None, score_shift_m: float = 0.0,
                 meta_path: Optional[str] = None, whole_match: bool = False,
                 measured_only: bool = False) -> dict:
    """Score one replay against its match's GT. Never raises for expected
    failures (no GT, alignment, missing files): returns ``{"error": ...}``."""
    try:
        row = replay_row(replay_id)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = _resolve(row.get("source_video_path"))
            if source:
                row["source_video_path"] = str(source.resolve())
            meta = REPLAYS_DIR / row["id"] / "meta.json"
            if meta.exists():
                row["meta_path"] = str(meta.resolve())
            path = directory / "row.json"
            path.write_text(json.dumps(row))
            args = [
                "score", "--replay-json", path,
                "--gt-dir", Path(gt_dir).resolve(), "--db", DB_PATH.resolve(),
                "--period", period, "--match-radius", match_radius_m,
                "--eval-step", eval_step_s, "--lag-ms", lag_ms,
                "--score-shift", score_shift_m,
            ]
            if gt_docs is not None:
                docs_path = directory / "labels.json"
                docs_path.write_text(json.dumps(gt_docs))
                args.extend(["--gt-docs", docs_path])
            if meta_path:
                args.extend(["--meta", Path(meta_path).resolve()])
            if whole_match:
                args.append("--whole-match")
            if measured_only:
                args.append("--measured-only")
            if force:
                args.append("--force")
            if details:
                args.append("--details")
            result = evaluate(*args)
            if meta_path:
                result["params"]["meta"] = str(meta_path)
            return result
    except (LookupError, OSError, ValueError) as exc:
        if str(exc).startswith("no ground truth for "):
            return {"replay_id": row["id"], "match_key": row["match_key"],
                    "created_at": row["created_at"], "error": str(exc)}
        return {"replay_id": replay_id, "error": str(exc)}


# --------------------------------------------------------------------------- #
# Printing
# --------------------------------------------------------------------------- #
def _f(v, nd=2, pct=False):
    if v is None:
        return "-"
    return f"{100 * v:.0f}%" if pct else f"{v:.{nd}f}"


def print_robots(res: dict) -> None:
    print(f"\nreplay {res['replay_id'][:8]}  {res['match_key']}  {res['created_at']}  "
          f"period={res['params']['period']} window={res['window']} "
          f"radius={res['params']['match_radius_m']} step={res['params']['eval_step_s']}s "
          f"lag={res['params']['lag_ms']}ms")
    for w in res["warnings"]:
        print(f"  WARNING: {w}")
    hdr = (f"{'team':>6} {'pos':>4} {'align':>11} {'n':>5} {'proc':>5} {'cov':>5} "
           f"{'errM':>5} {'errP90':>6} {'lblOK':>6} {'wrong':>6} {'unlbl':>6} "
           f"{'lblPres':>7} {'lblFar':>6} {'sw':>3} {'slot':>8}  est(n/cov/err)  unk")
    print(hdr)
    for r in res["robots"]:
        v, e = r["visible"], r["estimated"]
        pos = f"{(r['alliance'] or '?')[0].upper()}{r['station'] or '?'}"
        slot = f"{v['main_slot']}:{_f(v['main_slot_share'], pct=True)}" if v["main_slot"] else "-"
        est = f"{e['n']}/{_f(e['coverage'], pct=True)}/{_f(e['err']['mean'])}" if e["n"] else "-"
        print(f"{r['team']:>6} {pos:>4} {r['alignment']:>11} {v['n']:>5} {v['n_processed']:>5} "
              f"{_f(v['coverage'], pct=True):>5} {_f(v['err']['mean']):>5} "
              f"{_f(v['err']['p90']):>6} {_f(v['label_correct'], pct=True):>6} "
              f"{_f(v['label_wrong'], pct=True):>6} {_f(v['unlabeled'], pct=True):>6} "
              f"{_f(v['label_present'], pct=True):>7} {_f(v['label_on_wrong_robot'], pct=True):>6} "
              f"{v['slot_switches']:>3} {slot:>8}  {est:<14} {r['n_unknown']}")
    print("  " + agg_line(res))
    print("  " + identity_line(res))
    for r in res["robots"]:
        i = r["identity"]
        print(f"    {r['team']:>6}  lost {i['lost_s']:5.1f}s/{i['lost_episodes']:2d} eps (max {i['longest_lost_s']:4.1f}s)  "
              f"misID {i['misid_s']:5.1f}s (cross {i['misid_cross_s']:5.1f} / same {i['misid_same_s']:5.1f})  "
              f"wrong-colour slot {_f(i['wrong_colour_rate'], pct=True)} (own {_f(i['wrong_colour_own_half'], pct=True)} / opp {_f(i['wrong_colour_opp_half'], pct=True)})")


def identity_line(res: dict) -> str:
    i = res["identity"]
    return (f"IDENTITY: lost {i['lost_s']:.1f}s in {i['lost_episodes']} eps (max {i['longest_lost_s']:.1f}s)  "
            f"misID {i['misid_s']:.1f}s (cross {i['misid_cross_s']:.1f} / same {i['misid_same_s']:.1f})  "
            f"wrong-colour slot {_f(i['wrong_colour_rate'], pct=True)} "
            f"(own half {_f(i['wrong_colour_own_half'], pct=True)} / opp half {_f(i['wrong_colour_opp_half'], pct=True)})")


def agg_line(res: dict) -> str:
    a = res["headline"]
    return (f"AGG visible: robots={a['n_robots']} n={a['n_processed']} cov={_f(a['coverage'], pct=True)} "
            f"err mean/med/p90={_f(a['err']['mean'])}/{_f(a['err']['median'])}/{_f(a['err']['p90'])} "
            f"lblOK={_f(a['label_correct'], pct=True)} wrong={_f(a['label_wrong'], pct=True)} "
            f"unlbl={_f(a['unlabeled'], pct=True)} lblFar={_f(a['label_on_wrong_robot'], pct=True)} "
            f"switches={a['slot_switches']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--replay", help="replay id (or unique prefix)")
    g.add_argument("--match-key", help="score the latest complete replay of this match")
    ap.add_argument("--all-replays", type=int, default=0, metavar="N",
                    help="with --match-key: score the N most recent replays, one row each")
    ap.add_argument("--period", choices=("full", "auto"), default="full")
    ap.add_argument("--match-radius", type=float, default=1.0)
    ap.add_argument("--eval-step", type=float, default=0.25,
                    help="evaluate GT on this time grid in seconds (0 = every keyframe)")
    ap.add_argument("--lag-ms", type=float, default=0.0,
                    help="shift follow-sourced GT keyframes earlier by lag_ms * playback rate")
    ap.add_argument("--gt-dir", default=str(GT_DIR))
    ap.add_argument("--score-shift", type=float, default=0.0, metavar="M",
                    help="push pipeline positions M metres away from the main camera before "
                         "scoring (0.475 = half a robot: removes the near-bumper-edge bias so "
                         "position error isn't counted as a lost track)")
    ap.add_argument("--meta", default=None, metavar="FILE",
                    help="with --replay: score this meta.json (e.g. an offline relabel) "
                         "instead of the replay's own")
    ap.add_argument("--whole-match", action="store_true")
    ap.add_argument("--measured-only", action="store_true")
    ap.add_argument("--json", help="write full results JSON here")
    ap.add_argument("--details", action="store_true", help="include per-sample records in --json")
    ap.add_argument("--force", action="store_true",
                    help="assume identity frame alignment when videos differ (LOUD warning)")
    a = ap.parse_args()
    if a.meta and not a.replay:
        ap.error("--meta needs --replay")

    kw = dict(period=a.period, match_radius_m=a.match_radius, gt_dir=Path(a.gt_dir),
              force=a.force, eval_step_s=a.eval_step, lag_ms=a.lag_ms, details=a.details,
              score_shift_m=a.score_shift, meta_path=a.meta,
              whole_match=a.whole_match, measured_only=a.measured_only)
    if a.replay:
        ids = [a.replay]
    else:
        rows = latest_replays(a.match_key, max(1, a.all_replays))
        if not rows:
            raise SystemExit(f"no complete replays for {a.match_key}")
        ids = [r["id"] for r in rows]
    results = [score_replay(i, **kw) for i in ids]

    if len(results) == 1:
        r = results[0]
        if "error" in r:
            raise SystemExit(f"ERROR: {r['error']}")
        print_robots(r)
    else:
        print(f"{'replay':>8} {'created':>19}  aggregate (visible)")
        for r in results:
            if "error" in r:
                print(f"{r['replay_id'][:8]:>8} {'':>19}  ERROR: {r['error']}")
                continue
            per = " ".join(f"{x['team']}:{_f(x['visible']['coverage'], pct=True)}/"
                           f"{_f(x['visible']['label_correct'], pct=True)}"
                           for x in r["robots"])
            warn = "  [WARN]" if r["warnings"] else ""
            print(f"{r['replay_id'][:8]:>8} {r['created_at']:>19}  {agg_line(r)}{warn}")
            print(f"{'':>29}cov/lblOK  {per}")
    if a.json:
        Path(a.json).write_text(json.dumps(results if len(results) > 1 else results[0], indent=1))
        print(f"\njson -> {a.json}")


if __name__ == "__main__":
    main()
