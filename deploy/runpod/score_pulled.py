"""Score a downloaded replay locally using the native Blood evaluator.

Manta observations come only from the local cache. The evaluator reads the
replay JSON files directly and opens the roster database in read-only mode.
Only the optional --audit-dir step can request a hosted Jev audit.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

if __package__:
    from .native_eval import ROOT as REPO, evaluate
else:
    from native_eval import ROOT as REPO, evaluate


def main_checkout() -> Path:
    try:
        common = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
        p = Path(common)
        if not p.is_absolute():
            p = (REPO / p).resolve()
        return p.parent
    except Exception:
        return REPO


def score(argv: list, root: Path) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-json", required=True, help="pod replay row (id, match_key, ...) as JSON file")
    ap.add_argument("--meta", required=True, help="pulled meta.json")
    ap.add_argument("--video", required=True, help="local copy of the source video (GT fingerprint/fps)")
    ap.add_argument("--match", type=int, default=8, help="qual match number for the Manta score")
    ap.add_argument("--score-shift", type=float, default=0.475)
    ap.add_argument("--event", default=None, help="event for the Manta score (default: the match key's)")
    ap.add_argument("--no-manta", action="store_true", help="skip the Manta score (no cached truth)")
    ap.add_argument("--period", choices=("full", "auto"), default="full",
                    help="hand-GT scoring period (auto for auto_period_only jobs)")
    ap.add_argument("--audit-dir", default=None,
                    help="ALSO run the Jev label audit (scripts/audit_replay.py sample + jev + score; "
                         "CALLS THE JEV API, ~$0.25) into this dir")
    ap.add_argument("--audit-n", type=int, default=150)
    ap.add_argument("--ground-center-offset", type=float, default=None,
                    help="near-edge -> centre offset already in the positions (audit crops; "
                         "default: from the replay: ground_center_offset_m + output push)")
    a = ap.parse_args(argv)
    gt_dir = REPO / "data/eval/ground_truth"
    if not gt_dir.is_dir():
        gt_dir = root / "data/eval/ground_truth"
    replay = [
        "--root", root.resolve(), "--replay-json", Path(a.replay_json).resolve(),
        "--meta", Path(a.meta).resolve(), "--video", Path(a.video).resolve(),
    ]
    options = [
        "--gt-dir", gt_dir, "--period", a.period, "--score-shift", a.score_shift,
        "--match", a.match,
    ]
    if a.event:
        options.extend(["--event", a.event])
    if a.no_manta:
        options.append("--no-manta")
    result = evaluate("pulled", *replay, *options)
    if a.audit_dir:
        directory = Path(a.audit_dir).resolve()
        answers = directory / "answers_jev_multi.jsonl"
        try:
            if not (directory / "items.jsonl").exists():
                sample = ["--n", a.audit_n, "--out", directory]
                if a.ground_center_offset is not None:
                    sample.extend(["--ground-center-offset", a.ground_center_offset])
                evaluate("audit-sample", *replay, *sample)
            if not answers.exists():
                evaluate("audit-jev", "--audit", directory, "--mode", "multi", "--out", answers, cwd=root)
            result["audit"] = evaluate(
                "audit-score", "--audit", directory, "--answers", answers,
                "--no-gt", "--json", directory / "audit_score.json",
            )
        except (OSError, ValueError) as exc:
            result["audit"] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    return result


def main() -> int:
    try:
        print(json.dumps(score(sys.argv[1:], main_checkout())))
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
