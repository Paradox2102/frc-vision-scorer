"""Read saved detections and labels, substitute one function in memory, compare all output."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from launcher.dev import replay_issues
from web.field.gt_scoring import replay_from_meta
from web.field.hindsight import whole_match as scorer

from .paths import bind
from .reference import original

whole_match = original("hindsight.whole_match")


def load(run, roster_dir):
    def read(name):
        return json.loads((run / f"{name}.json").read_bytes())

    record, job, meta = map(read, ("input", "job", "meta"))
    match = record["match"]
    summary = meta["summary"]
    labels = summary.get("window_labels")
    if (
        job["status"] != "done"
        or job["replay"]["status"] != "complete"
        or job["match_key"] != match
        or job["replay"]["match_key"] != match
        or list(replay_issues(summary))
        or summary["tracking_backend_used"] != record["settings"]["tracking_backend"]
        or not labels
        or labels.get("deadline_partial")
        or (labels.get("student") or {}).get("fallback")
        or summary.get("degradation_warnings")
    ):
        raise ValueError("Expected a complete archived job with healthy final labels")
    packet = json.loads((roster_dir / f"{match}.json").read_bytes())
    roster = {str(t): side for side, teams in packet["roster"].items() for t in teams}
    return match, (meta, read("trace"), roster, replay_from_meta(meta).src_fps)


def compare(native, args):
    # Retain graph building, conflict resolution and output assembly. Only
    # switch the forward pass in this single-process benchmark.
    methods = [("Python", whole_match.best_paths), ("Native", native)]
    times = {name: [] for name, _ in methods}
    expected = None
    passes = 0
    for run in range(5):
        for name, method in methods:
            calls = 0

            def counted(links, scores, method=method):
                nonlocal calls
                calls += 1
                return method(links, scores)

            with patch.object(whole_match, "best_paths", counted):
                start = perf_counter()
                result = whole_match.solve(*args)
                elapsed = perf_counter() - start
            if expected is None:
                expected, passes = result, calls
            if result != expected or calls != passes or not calls:
                raise AssertionError("Mismatch in output or pass count")
            if run:
                times[name].append(elapsed)
        methods.reverse()
    if scorer.solve(*args) != expected:
        raise AssertionError(
            "End-to-end conflict resolution differs from the reference"
        )
    return passes, median(times["Python"]), median(times["Native"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument(
        "roster_dir", type=Path, help="Directory containing MATCH.json roster packets"
    )
    parser.add_argument("runs", type=Path, nargs="+", help="Extended trace directories")
    args = parser.parse_args()
    native = bind(args.library)
    for run in args.runs:
        match, inputs = load(run, args.roster_dir)
        count, ref, port = compare(native, inputs)
        print(
            f"{match} matched in {count} passes, median Python {ref:.4f} s, native {port:.4f} s",
            flush=True,
        )
