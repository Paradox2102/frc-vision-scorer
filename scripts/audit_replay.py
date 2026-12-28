#!/usr/bin/env python
"""Replay auditor: estimate the mis-ID rate of a stored replay's team labels
with no hand annotation.

A stratified sample of (frame, slot) moments is drawn from the replay; for each
one a crop of the robot at the slot's tracked spot is cut at native resolution
from EVERY camera view that sees it (main + both corners), deinterlaced,
upscaled and tick-marked. A blind judge (Claude Code subagents following
data/eval/audit/JUDGE_BRIEF.md, or Jev via the ``jev`` subcommand) names the
team or abstains. Mis-ID estimate = judge-confident disagreements with the
pipeline label / judge-confident labelled samples, weighted by slot-time.

Subcommands
-----------
    sample  --replay <id> [--n 150 --seed 0]
            -> data/eval/audit/<match_key>_<replay8>/{audit.json, samples.jsonl,
               items.jsonl, items/<sample_id>/{item.json, main.jpg, ...}}
    jev     --audit <dir> [--mode multi|views] [--out answers_jev.jsonl]
            Jev as the judge (CALLS THE JEV API, ~1 cent per 150 items).
    score   --audit <dir> --answers <file.jsonl> [--min-conf 0.7]
            Judge coverage, agreement, estimated mis-ID (and seconds), per slot /
            team; against hand GT when the match has it (2026cur_qm8), the
            calibration table.

Answers file (JSONL), one row per item:
    {"sample_id": "s012", "team": "2637" | "none" | "unsure" | "no_robot",
     "confidence": 0.0-1.0 | "high" | "medium" | "low"}
``none``: a robot is there and its digits are legible but they are not a listed
team; ``unsure``: a robot is there, team not determinable; ``no_robot``: no robot
at the marked spot.

The native evaluator uses the window-label stage's geometry (web/bench): the slot's
field_pos is pushed half a robot away from the MAIN camera (the pipeline tracks
the near bumper edge), the footprint centre at 0.10 m is projected into each
view with the calibration version in force when the job ran
(scripts/build_track_truth.job_views), and the crop side is 150 px + 0.5 x the
projected width of a 0.95 m bumper in that view.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from deploy.runpod.native_eval import evaluate  # noqa: E402

AUDIT_ROOT = REPO / "data" / "eval" / "audit"
GT_RADIUS_M = 1.0
SNAP_R_BW = 1.5
SNAP_MARGIN = 1.5
CONF_WORDS = {"high": 0.9, "medium": 0.7, "med": 0.7, "low": 0.4}
DEFAULT_MIN_CONF = 0.7
UNLABELLED_FRAC = 0.10
AUTO_MIN_SHARE = 0.20


# Importable helpers for external research notebooks and historical reports.
# The CLI below executes its sampling, inference and scoring in Blood.
def period_of(frame_num: int, periods: list) -> Optional[str]:
    """'auto' / 'teleop' (the summary period whose processing range holds the
    frame), or None outside every processed period."""
    for p in periods or []:
        a = p.get("processing_start_frame", p.get("start_frame"))
        b = p.get("processing_end_frame", p.get("end_frame"))
        if a is not None and b is not None and a <= frame_num <= b:
            return str(p.get("label") or "match")
    return None


def slot_units(frames: list, periods: list) -> list:
    """Every (frame, slot) moment with a field position inside a processed
    period. A slot label repeated within one frame gets a ``#2`` suffix (as in
    gt_scoring.replay_from_meta); ``dup`` is that ordinal (1-based)."""
    out = []
    for i, f in enumerate(frames):
        fn = f.get("frame_num")
        if fn is None:
            continue
        per = period_of(int(fn), periods) if periods else "match"
        if per is None:
            continue
        seen: Counter = Counter()
        for r in f.get("robots") or []:
            pos = r.get("field_pos")
            if not r.get("slot") or not pos or len(pos) < 2 or pos[0] is None or pos[1] is None:
                continue
            seen[r["slot"]] += 1
            k = seen[r["slot"]]
            team = r.get("team_number")
            out.append({"idx": i, "frame": int(fn), "slot": r["slot"], "dup": k,
                        "slot_key": r["slot"] if k == 1 else f"{r['slot']}#{k}",
                        "alliance": r.get("alliance"),
                        "team": None if team in (None, "") else str(team),
                        "xy": (float(pos[0]), float(pos[1])), "period": per})
    return out


def stratum_of(u: dict) -> str:
    """Labelled units stratify by (period, slot); unlabelled ones by period only."""
    if u["team"] is None:
        return f"unlabelled|{u['period']}"
    return f"{u['period']}|{u['slot']}"


def allocate(sizes: dict, n: int, min_each: int = 1) -> dict:
    """Split ``n`` over strata proportionally to ``sizes`` (largest remainder),
    each non-empty stratum getting at least ``min(min_each, size)`` and none
    more than its size."""
    keys = [k for k in sorted(sizes) if sizes[k] > 0]
    if not keys or n <= 0:
        return {k: 0 for k in sizes}
    n = min(n, sum(sizes[k] for k in keys))
    out = {k: min(min_each, sizes[k]) for k in keys}
    if sum(out.values()) >= n:                     # n too small for the floor
        order = sorted(keys, key=lambda k: (-sizes[k], k))
        out = {k: 0 for k in keys}
        for k in order[:n]:
            out[k] = 1
        return {**{k: 0 for k in sizes}, **out}
    while sum(out.values()) < n:
        left = n - sum(out.values())
        open_ = [k for k in keys if out[k] < sizes[k]]
        tot = sum(sizes[k] for k in open_)
        quota = {k: left * sizes[k] / tot for k in open_}
        add = {k: min(int(quota[k]), sizes[k] - out[k]) for k in open_}
        if sum(add.values()) == 0:               # hand out by largest remainder
            k = max(open_, key=lambda k: (quota[k] - int(quota[k]), sizes[k], k))
            add[k] = 1
        for k, a in add.items():
            out[k] += a
    return {**{k: 0 for k in sizes}, **out}


def systematic(seq: list, k: int, rng: random.Random) -> list:
    """``k`` items spread evenly over ``seq`` (already time-ordered): one per
    equal-width bin, at a random offset shared by all bins."""
    n = len(seq)
    if k <= 0 or n == 0:
        return []
    if k >= n:
        return list(seq)
    step = n / k
    off = rng.uniform(0, step)
    return [seq[min(n - 1, int(off + j * step))] for j in range(k)]


def plan_sample(units: list, n: int, seed: int = 0, unlabelled_frac: float = UNLABELLED_FRAC,
                auto_min_share: float = AUTO_MIN_SHARE) -> tuple[list, dict]:
    """Stratified sample. Returns (samples, strata) where strata[key] = {"N":
    units in the stratum, "n": sampled}. Unlabelled units get
    ``unlabelled_frac`` of n (by period, proportional). Labelled units: auto gets
    at least ``auto_min_share`` of the labelled draw, then every (period, slot)
    stratum a proportional share with a floor of 1; systematic over time within
    each stratum. Sample ids are assigned in a shuffled order, so they say
    nothing about stratum or time."""
    rng = random.Random(seed)
    by: dict = defaultdict(list)
    for u in units:
        by[stratum_of(u)].append(u)
    for v in by.values():
        v.sort(key=lambda u: (u["frame"], u["slot_key"]))
    lab_keys = [k for k in by if not k.startswith("unlabelled|")]
    unl_keys = [k for k in by if k.startswith("unlabelled|")]
    n_unl = min(sum(len(by[k]) for k in unl_keys), int(round(n * unlabelled_frac)))
    n_lab = n - n_unl
    per_period: dict = defaultdict(int)
    for k in lab_keys:
        per_period[k.split("|")[0]] += len(by[k])
    period_n = allocate(dict(per_period), n_lab, min_each=1)
    if "auto" in period_n and len(period_n) > 1 and per_period["auto"]:
        want = min(per_period["auto"], max(period_n["auto"], int(round(auto_min_share * n_lab))))
        rest = {p: c for p, c in per_period.items() if p != "auto"}
        period_n = {"auto": want, **allocate(rest, n_lab - want, min_each=1)}
    alloc: dict = {}
    for p, m in period_n.items():
        alloc.update(allocate({k: len(by[k]) for k in lab_keys if k.split("|")[0] == p}, m))
    alloc.update(allocate({k: len(by[k]) for k in unl_keys}, n_unl, min_each=1))
    picks = []
    for k in sorted(alloc):
        for u in systematic(by[k], alloc[k], rng):
            picks.append({**u, "stratum": k})
    rng.shuffle(picks)
    for j, s in enumerate(picks):
        s["sample_id"] = f"s{j:03d}"
    strata = {k: {"N": len(by[k]), "n": alloc.get(k, 0)} for k in sorted(by)}
    return picks, strata


# --------------------------------------------------------------------------- #
# Pure: answers and scoring math
# --------------------------------------------------------------------------- #

def parse_conf(c) -> float:
    if c is None:
        return 0.0
    if isinstance(c, str):
        s = c.strip().lower()
        if s in CONF_WORDS:
            return CONF_WORDS[s]
        try:
            c = float(s)
        except ValueError:
            return 0.0
    c = float(c)
    if c > 1.0:                                   # 0-100 scale
        c /= 100.0
    return max(0.0, min(1.0, c))


def parse_answer(row: dict, roster: set) -> dict:
    """-> {"kind": "team"|"none"|"unsure"|"no_robot"|"invalid", "team", "conf"}.
    A team outside the roster counts as ``none`` (legible, not listed)."""
    t = row.get("team")
    t = None if t is None else str(t).strip()
    conf = parse_conf(row.get("confidence"))
    if t is None or t == "" or t.lower() in ("unsure", "unknown", "null"):
        return {"kind": "unsure", "team": None, "conf": conf}
    tl = t.lower()
    if tl in ("no_robot", "norobot", "no robot"):
        return {"kind": "no_robot", "team": None, "conf": conf}
    if tl in ("none", "other"):
        return {"kind": "none", "team": None, "conf": conf}
    if tl.startswith("frc"):
        t = t[3:]
    if t in roster:
        return {"kind": "team", "team": t, "conf": conf}
    return {"kind": "none", "team": None, "conf": conf}


def sample_weights(samples: list, strata: dict, frame_period_s: float) -> dict:
    """sample_id -> slot-seconds it stands for: N_stratum / n_present x period.
    ``samples`` are the judgeable ones (an item with no usable view drops out
    and its stratum's weight is spread over the rest)."""
    present = Counter(s["stratum"] for s in samples)
    return {s["sample_id"]: strata[s["stratum"]]["N"] / present[s["stratum"]] * frame_period_s
            for s in samples}


def ratio(pairs: list) -> Optional[float]:
    """Weighted rate from [(weight, is_hit)]; None when the weight sum is 0."""
    den = sum(w for w, _ in pairs)
    return None if den <= 0 else sum(w for w, h in pairs if h) / den


def misid_estimate(recs: list, min_conf: float) -> dict:
    """``recs``: labelled samples with "w", "pipe" (pipeline team), "ans"
    (parse_answer) and "stratum". Rates are slot-time weighted."""
    judged = [r for r in recs if r.get("ans")]
    conf = [r for r in judged if r["ans"]["kind"] == "team" and r["ans"]["conf"] >= min_conf]
    phantom = [r for r in judged if r["ans"]["kind"] == "no_robot" and r["ans"]["conf"] >= min_conf]
    out = {
        "n_items": len(recs), "n_judged": len(judged), "n_confident": len(conf),
        "n_no_robot": len(phantom),
        "coverage": ratio([(r["w"], r in conf) for r in judged]),
        "coverage_unw": (len(conf) / len(judged)) if judged else None,
        "misid": ratio([(r["w"], r["ans"]["team"] != r["pipe"]) for r in conf]),
        "misid_unw": (sum(r["ans"]["team"] != r["pipe"] for r in conf) / len(conf)) if conf else None,
        "n_disagree": sum(r["ans"]["team"] != r["pipe"] for r in conf),
        "no_robot_rate": ratio([(r["w"], r in phantom) for r in judged]),
        "labelled_s": sum(r["w"] for r in recs),
    }
    out["misid_s"] = None if out["misid"] is None else out["misid"] * out["labelled_s"]
    return out


def bootstrap_ci(recs: list, min_conf: float, reps: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> Optional[tuple]:
    """Stratified bootstrap CI of ``misid_estimate(...)['misid']``: resample
    items with replacement within each stratum, keep each item's weight."""
    by: dict = defaultdict(list)
    for r in recs:
        by[r["stratum"]].append(r)
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        boot = []
        for v in by.values():
            boot += [v[rng.randrange(len(v))] for _ in v]
        m = misid_estimate(boot, min_conf)["misid"]
        if m is not None:
            vals.append(m)
    if len(vals) < reps // 2:
        return None
    vals.sort()
    lo = vals[int(alpha / 2 * len(vals))]
    hi = vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]
    return lo, hi


def breakdown(recs: list, key: str, min_conf: float) -> dict:
    """{value of r[key]: (confident n, disagreements, weighted wrong rate)}."""
    by: dict = defaultdict(list)
    for r in recs:
        if r.get("ans") and r["ans"]["kind"] == "team" and r["ans"]["conf"] >= min_conf:
            by[r[key]].append(r)
    return {k: (len(v), sum(r["ans"]["team"] != r["pipe"] for r in v),
                ratio([(r["w"], r["ans"]["team"] != r["pipe"]) for r in v]))
            for k, v in sorted(by.items(), key=lambda kv: str(kv[0]))}


def gt_match(slot_key: str, pipe_xy: dict, gt_xy: dict, radius: float = GT_RADIUS_M):
    """Which GT robot the pipeline slot ``slot_key`` is on at one moment.
    ``pipe_xy``: {slot_key: (x, y)} for every pipeline slot then (shifted like
    the GT scorer); ``gt_xy``: {team: (x, y)} for every GT robot with a
    position. One Hungarian assignment (cost = distance, gated at ``radius``),
    so two slots can't both claim one robot. Returns (team or None, distance
    to the nearest GT robot or None)."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if slot_key not in pipe_xy or not gt_xy:
        return None, None
    slots, teams = list(pipe_xy), list(gt_xy)
    D = np.array([[math.hypot(pipe_xy[s][0] - gt_xy[t][0], pipe_xy[s][1] - gt_xy[t][1])
                   for t in teams] for s in slots])
    near = float(D[slots.index(slot_key)].min())
    C = np.where(D <= radius, D, 1e6)
    rows, cols = linear_sum_assignment(C)
    for r, c in zip(rows, cols):
        if slots[r] == slot_key and D[r, c] <= radius:
            return teams[c], near
    return None, near


def calibration_table(recs: list, bins=(0.0, 0.5, 0.7, 0.9, 1.01)) -> list:
    """Judge team answers on GT-matched samples, by confidence bin:
    [(lo, hi, n, n_right)]."""
    out = []
    for lo, hi in zip(bins, bins[1:]):
        v = [r for r in recs if r.get("gt") and r.get("ans") and r["ans"]["kind"] == "team"
             and lo <= r["ans"]["conf"] < hi]
        out.append((lo, hi, len(v), sum(r["ans"]["team"] == r["gt"] for r in v)))
    return out


# --------------------------------------------------------------------------- #
# Geometry and crops
# --------------------------------------------------------------------------- #

def snap_to_detection(t: dict, dets: list, r_bw: float = SNAP_R_BW,
                      margin: float = SNAP_MARGIN) -> Optional[tuple]:
    """``dets``: [(cx, cy)] detection box centres in the view. The one centre
    within ``r_bw`` bumper widths of the projected target, if it is unique
    (runner-up >= ``margin`` x farther); else None. Returns (cx, cy, dist_bw)."""
    if not dets or not t or not t.get("bumper_px"):
        return None
    bw = float(t["bumper_px"])
    ds = sorted((math.hypot(cx - t["u"], cy - t["v"]) / bw, cx, cy) for cx, cy in dets)
    d0, cx, cy = ds[0]
    if d0 > r_bw:
        return None
    if len(ds) > 1 and ds[1][0] < margin * max(d0, 0.25):
        return None
    return cx, cy, d0


def dets_near(view_dets: dict, frame: int, max_df: int) -> Optional[list]:
    """Detections of the processed frame nearest ``frame`` within ``max_df``."""
    if not view_dets:
        return None
    if frame in view_dets:
        return view_dets[frame]
    best = min(view_dets, key=lambda f: (abs(f - frame), f))
    return view_dets[best] if abs(best - frame) <= max_df else None


def load_replay_inputs(replay_id: str, meta_path: Optional[str] = None) -> dict:
    """Replay row, meta (``meta_path`` overrides the replay's own meta.json,
    e.g. an offline relabel: labels from it, positions are the same), video,
    views, roster and fps."""
    from scripts.score_ground_truth import DB_PATH, REPLAYS_DIR, _probe_fps, _resolve, replay_row
    row = replay_row(replay_id)
    if meta_path:
        meta_p = Path(meta_path)
    else:
        meta_p = REPLAYS_DIR / row["id"] / "meta.json"
        if not meta_p.exists():
            meta_p = _resolve(row.get("meta_path"))
    if meta_p is None or not meta_p.exists():
        raise SystemExit(f"meta.json missing for replay {row['id']}"
                         + (f" (--meta {meta_path})" if meta_path else ""))
    video = _resolve(row.get("source_video_path"))
    meta = json.loads(meta_p.read_text())
    mk = row["match_key"]
    data = evaluate("audit-inputs", mk, row.get("created_at") or "", DB_PATH, REPO / "web/uploads")
    views = data["views"]
    red, blue = data["roster"]["red"], data["roster"]["blue"]
    fps = _probe_fps(video) if video else None
    return {"row": row, "meta": meta, "video": video, "views": views, "red": red,
            "blue": blue, "fps": fps or 60.0}


def read_jsonl(p: Path) -> list:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def write_jsonl(p: Path, rows: list) -> None:
    with open(p, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


# --------------------------------------------------------------------------- #
# sample
# --------------------------------------------------------------------------- #

def jev_to_answer(probs: Optional[dict], roster: list) -> dict:
    """Jev option probabilities -> answer row fields (team, confidence)."""
    if not probs:
        return {"team": "unsure", "confidence": 0.0, "error": True}
    top = max(probs, key=lambda k: (probs[k], k))
    p = float(probs[top])
    if top in roster:
        team = top
    elif top in ("not_robot", "printed"):
        team = "no_robot"
    elif top == "other":
        team = "none"
    else:
        team = "unsure"
    return {"team": team, "confidence": round(p, 4)}


def fuse_views(per_view: dict, roster: list) -> dict:
    """Per-view probability dicts -> one answer: the view whose top option is
    most confident wins, unless two views confidently (>= 0.5) name different
    teams (then unsure)."""
    answers = {n: jev_to_answer(p, roster) for n, p in per_view.items() if p}
    if not answers:
        return {"team": "unsure", "confidence": 0.0, "error": True}
    teams = {a["team"] for a in answers.values() if a["team"] in roster and a["confidence"] >= 0.5}
    if len(teams) > 1:
        return {"team": "unsure", "confidence": 0.0, "conflict": sorted(teams)}
    team_ans = [a for a in answers.values() if a["team"] in roster]
    if team_ans:
        return dict(max(team_ans, key=lambda a: a["confidence"]))
    return dict(max(answers.values(), key=lambda a: a["confidence"]))


def cmd_sample(args) -> None:
    options = [
        "--replay", args.replay, "--n", args.n, "--seed", args.seed,
        "--unlabelled-frac", args.unlabelled_frac,
        "--auto-min-share", args.auto_min_share,
    ]
    for name in ("out", "meta", "ground_center_offset"):
        value = getattr(args, name, None)
        if value is not None:
            options.extend(["--" + name.replace("_", "-"), value])
    result = evaluate("audit-sample", *options)
    out = Path(args.out) if args.out else AUDIT_ROOT / (
        result["match_key"] + "_" + result["replay"][:8]
    )
    samples = read_jsonl(out / "samples.jsonl")
    usable = [s for s in samples if s["views"]]
    counts = Counter(v for sample in samples for v in sample["views"])
    skipped = Counter(
        f"{view} {target['why']}" for sample in samples
        for view, target in sample["targets"].items() if not target["ok"]
    )
    print(f"Audit {result['match_key']} · {len(usable)}/{len(samples)} usable samples · {out}")
    print("Views", dict(counts))
    if skipped:
        print("Skipped views", dict(skipped))


def cmd_jev(args) -> None:
    options = ["--audit", args.audit, "--mode", args.mode, "--limit", args.limit]
    if args.out:
        options.extend(["--out", args.out])
    stats = evaluate("audit-jev", *options)
    print(f"Jev {args.mode} · {stats.get('requests', 0)} requests · "
          f"{stats.get('request_errors', 0)} errors · {stats['items']} items")
    if stats.get("cost_cents"):
        print(f"Estimated cost ${stats['cost_cents'] / 100:.4f}")
    print(stats["path"])


def _pct(v) -> str:
    return "-" if v is None else f"{100 * v:.1f}%"


def cmd_score(args) -> None:
    options = [
        "--audit", args.audit, "--answers", args.answers,
        "--min-conf", args.min_conf, "--report",
    ]
    if args.no_gt:
        options.append("--no-gt")
    if args.dump:
        options.extend(["--dump", args.dump])
    if getattr(args, "json", None):
        options.extend(["--json", args.json])
    report = evaluate("audit-score", *options)
    score = report["score"]
    lab = report["labelled"]
    unlabelled = report["unlabelled"]
    print(f"Audit {score['audit']} · {score['match_key']} · {score['replay'][:8]} · "
          f"confidence threshold {score['min_conf']}")
    print(f"{report['sampled']} sampled · {lab['n_items']} labelled · "
          f"{unlabelled['n_items']} unlabelled · {report['answers']} answered")
    print("Judge answers", report["kinds"])
    print(f"Labelled judge coverage {_pct(lab['coverage'])} "
          f"({lab['n_confident']}/{lab['n_judged']} items)")
    lo, hi = score.get("ci") or (None, None)
    print(f"Estimated mis-ID {_pct(score['misid'])} · 95% interval {_pct(lo)}–{_pct(hi)} · "
          f"unweighted {_pct(lab['misid_unw'])}")
    print(f"{lab['n_disagree']} disagreements · {report['cross']} across alliances · "
          f"{lab['n_disagree'] - report['cross']} within an alliance")
    if score["misid_s"] is not None:
        print(f"About {score['misid_s']:.0f} of {lab['labelled_s']:.0f} labelled slot-seconds")
    print(f"Judge saw no robot {_pct(lab['no_robot_rate'])} of labelled time")
    for key in ("slot", "pipe", "period"):
        print(key, "  ".join(
            f"{k} {d}/{n} ({_pct(r)})" for k, (n, d, r) in sorted(report[key].items())
        ))
    if unlabelled["n_items"]:
        print(f"Unlabelled · {unlabelled['n_judged']} judged · "
              f"team named {_pct(unlabelled['coverage'])} · "
              f"no robot {_pct(unlabelled['no_robot_rate'])}")
        print(f"Label coverage {_pct(score['label_coverage'])} of slot-time")
    gt = report["truth"]
    if gt:
        print(f"Hand labels matched {gt['matched']}/{lab['n_items']} labelled samples")
        print(f"Pipeline vs truth · {_pct(gt['pipeline_misid'])} wrong ({gt['wrong']} items)")
        print(f"Judge vs truth · {gt['judge_correct']}/{gt['confident']} confident answers right")
        print(f"On confident samples, estimated mis-ID {_pct(gt['judge_misid'])}, "
              f"actual mis-ID {_pct(gt['confident_misid'])}")
        print(f"{gt['false_alerts']} false alarms · {gt['misses']} missed errors · "
              f"{gt['both_wrong']} both wrong")
        print(f"{gt['abstentions']} abstentions included {gt['abstention_errors']} label errors")
        print(f"Unmatched samples with no robot reported {gt['unmatched_no_robot']}/{gt['unmatched']}")
        print("Confidence bin       n    right     accuracy")
        for low, high, n, correct in gt["calibration"]:
            print(f"[{low:.2f}, {min(high, 1.0):.2f})    {n:5d}    {correct:5d}     "
                  f"{_pct(correct / n) if n else '-'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="draw a sample and cut the item crops")
    s.add_argument("--replay", required=True, help="replay id or unique prefix")
    s.add_argument("--n", type=int, default=150)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--unlabelled-frac", type=float, default=UNLABELLED_FRAC)
    s.add_argument("--auto-min-share", type=float, default=AUTO_MIN_SHARE)
    s.add_argument("--ground-center-offset", type=float, default=None,
                   help="near-edge -> centre offset already in the replay's positions "
                        "(default: from the replay: ground_center_offset_m + output push)")
    s.add_argument("--out", default=None, help="audit dir (default data/eval/audit/<mk>_<id8>)")
    s.add_argument("--meta", default=None,
                   help="take the labels from this meta.json (e.g. an event_relabel output); "
                        "positions, video and views stay the replay's")
    j = sub.add_parser("jev", help="Jev as the judge (calls the Jev API)")
    j.add_argument("--audit", required=True)
    j.add_argument("--mode", choices=("multi", "views"), default="multi",
                   help="multi: one request with every view; views: one request per view, fused")
    j.add_argument("--out", default=None)
    j.add_argument("--limit", type=int, default=0)
    c = sub.add_parser("score", help="score a judge answers file")
    c.add_argument("--audit", required=True)
    c.add_argument("--answers", required=True)
    c.add_argument("--min-conf", type=float, default=DEFAULT_MIN_CONF)
    c.add_argument("--no-gt", action="store_true")
    c.add_argument("--dump", default=None, help="write per-item rows (JSONL) here")
    c.add_argument("--json", default=None, help="write the estimates (JSON) here")
    args = ap.parse_args()
    try:
        {"sample": cmd_sample, "jev": cmd_jev, "score": cmd_score}[args.cmd](args)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
