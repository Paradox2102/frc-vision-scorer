"""Cache local hand-label scores. Never use a model's confidence as accuracy."""

import hashlib
import json
import math
import re
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

from launcher import dev

from .jarvis import MATCH, ROOT

SCORER = ROOT / "web/field/gt_scoring.py"

METRICS = ("label_correct", "label_wrong", "coverage", "error_m", "misid_s")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def valid(row):
    if (
        not isinstance(row, dict)
        or type(row.get("processed")) is not int
        or row["processed"] <= 0
    ):
        return False
    for field in METRICS:
        value = row.get(field)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            return False
    return all(row[k] <= 1 for k in METRICS[:3])


def measure(meta, record, docs):
    from web.field.gt_scoring import replay_from_meta, score_match

    if not docs or any(
        d["match_key"] != record["match"] or not d.get("team") or not d.get("keyframes")
        for d in docs
    ):
        return None
    track = replay_from_meta(meta, fingerprint=record["fingerprint"])
    score = score_match(docs, track, match_key=record["match"])
    if score["warnings"]:
        return None
    h = score["headline"]
    return {
        "processed": h["n_processed"],
        "label_correct": h["label_correct"],
        "label_wrong": h["label_wrong"],
        "coverage": h["coverage"],
        "error_m": h["err"]["mean"],
        "misid_s": score["identity"]["misid_s"],
    }


def read_local(root, relative):
    path = root / relative
    if path.resolve() != path.absolute() or not path.is_file():
        raise ValueError("Expected local replay files")
    return path.read_bytes()


def cached_score(root, name, replay, match):
    """Best effort on import and on subsequent plans, including older runs."""
    if not (
        isinstance(name, str)
        and re.fullmatch(r"[A-Za-z0-9_-]+", name)
        and isinstance(replay, str)
        and re.fullmatch(r"[A-Za-z0-9-]+", replay)
        and isinstance(match, str)
        and MATCH.fullmatch(match)
    ):
        return None
    try:
        folder = Path(".parallax-dev/runs") / name
        record = json.loads(read_local(root, folder / "input.json"))
        report = json.loads(read_local(root, folder / "job.json"))
        if (
            record["match"] != match
            or report["job_id"] != replay
            or not record["fingerprint"]
        ):
            return None
        settings = record["settings"].copy()
        if (
            settings["tracking_backend"] != "sam3"
            or not settings["window_labels"]
            or any(
                settings.get(k)
                for k in (
                    "auto_period_only",
                    "field_wireframe_overlay",
                    "parallel_analysis",
                )
            )
        ):
            return None
        labels = Path("data/eval/ground_truth") / match
        sources = [
            read_local(ROOT, f.relative_to(ROOT))
            for f in sorted((ROOT / labels).glob("*.json"))
            if not f.name.startswith(".")
        ]
        if not sources:
            return None
        raw = read_local(root, Path("web/replays") / replay / "meta.json")
        # Invalidate on replay, label, scoring implementation or input changes.
        signature = digest(
            [
                1,
                record,
                report,
                *[
                    hashlib.sha256(blob).hexdigest()
                    for blob in (
                        raw,
                        *sources,
                        SCORER.read_bytes(),
                    )
                ],
            ]
        )
        cache = ROOT / ".parallax-dev/accuracy"
        path = cache / (replay + ".json")
        for location in dict.fromkeys((ROOT, root)):
            try:
                saved = json.loads(read_local(location, path.relative_to(ROOT)))
                if (
                    saved["signature"] == signature
                    and valid(saved["score"])
                    and re.fullmatch(r"[0-9a-f]{64}", saved["cohort"])
                ):
                    return saved
            except (OSError, ValueError, KeyError, TypeError):
                pass
        meta = json.loads(raw)
        summary = dev.verify(report, record, meta=meta, replay_dir=root / "web/replays" / replay)
        if summary.get("tracking_backend_used") != "sam3" or summary.get(
            "degradation_warnings"
        ):
            return None
        cohort = [
            match,
            record["fingerprint"],
            summary["calibration_version"],
            report["replay"]["red_teams"],
            report["replay"]["blue_teams"],
        ]
        if not all(cohort):
            return None
        # Small GPUs may need to unload the judge during tracking.
        settings.pop("judge_phase_exclusive", None)
        score = measure(meta, record, [json.loads(blob) for blob in sources])
        if not valid(score):
            return None
        result = {
            "signature": signature,
            "score": score,
            "cohort": digest([cohort, settings, score["processed"]]),
        }
        if not cache.is_symlink() and not cache.parent.is_symlink():
            try:
                cache.mkdir(parents=True, exist_ok=True, mode=0o700)
                with tempfile.NamedTemporaryFile(
                    mode="w", dir=cache, delete=False
                ) as f:
                    json.dump(result, f, allow_nan=False)
                try:
                    Path(f.name).replace(path)
                finally:
                    Path(f.name).unlink(missing_ok=True)
            except OSError:
                pass  # Read-only checkout. Still use the score for this plan.
        return result
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        ImportError,
        ArithmeticError,
        RuntimeError,
    ):
        return None


def comparable(samples, devices):
    """Pool only cohorts that cover the same largest set of available devices."""
    groups = defaultdict(lambda: defaultdict(list))
    for device, result in samples:
        if device in devices:
            groups[result["cohort"]][device].append(result["score"])
    sets = {frozenset(group) for group in groups.values()}
    if not sets:
        return {}, "No verified hand-label scores"
    largest = max(map(len, sets))
    choices = [group for group in sets if len(group) == largest]
    if len(choices) != 1:
        return {}, "No unique comparable set of devices. Narrow the match or provider."
    selected = choices[0]
    common = [g for g in groups.values() if g.keys() == selected]
    result = {}
    for device in selected:
        rows = [r for g in common for r in g[device]]
        # Give each comparable input the same weight, regardless of repeat count.
        result[device] = {
            k: statistics.median(
                statistics.median(r[k] for r in g[device]) for g in common
            )
            for k in METRICS
        }
        result[device].update(
            runs=len(rows), processed=sum(r["processed"] for r in rows)
        )
    return result, None
