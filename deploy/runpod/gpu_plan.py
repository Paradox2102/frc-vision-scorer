"""Compare offers using local history. No job submission or provider mutations."""

import json
import math
import os
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

from . import cloud_accounts, gpu_accuracy, lambda_cloud, marketplace, training_times
from .cloud_provider import PROVIDERS
from .jarvis import ROOT

NAMES = {slug: name for slug, (name, _) in cloud_accounts.PROVIDERS.items()}


def device(offer):
    # Keep PCIe and SXM SKUs separate even when their marketing names match.
    sku = offer.get("sku", offer["gpu"])
    return f"{offer['provider'].split()[0].lower()}/{sku}/{offer['vram']}"


def worktrees():
    """Only consult registered local checkouts of this repository."""
    yield ROOT
    try:
        listing = subprocess.check_output(
            ["git", "-C", str(ROOT), "worktree", "list", "--porcelain", "-z"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return
    for record in listing.split(b"\0\0"):
        name, *fields = record.split(b"\0")
        if (
            not name.startswith(b"worktree ")
            or b"bare" in fields
            or any(field.startswith(b"prunable") for field in fields)
        ):
            continue
        root = Path(os.fsdecode(name.removeprefix(b"worktree ")))
        if root != ROOT and root.is_absolute():
            yield root


def history():
    """Read individual snapshots without following links or copying private data."""
    seen = set()
    for root in worktrees():
        folder = root / ".parallax-dev/cloud"
        if folder.parent.is_symlink() or folder.is_symlink():
            continue
        for path in folder.glob("*/job.json"):
            try:
                if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
                    continue
                job = json.loads(path.read_bytes())
                if (
                    not isinstance(job, dict)
                    or job.get("stage") != "Complete"
                    or job.get("tasks")
                ):
                    continue
                identity = job.get("id") or path.parent.name
                if not isinstance(identity, str) or identity in seen:
                    continue
                start, end = job["rental_start"], job["released"]
                if not all(
                    type(t) in (float, int) and math.isfinite(t) for t in (start, end)
                ):
                    continue
                if not 0 <= start < end:
                    continue
                key = device(job["offer"])
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                AttributeError,
                OverflowError,
            ):
                continue
            seen.add(identity)
            yield root, job, key, end - start


def timings(args):
    training = args.workload == "training"
    if training and args.match:
        raise ValueError("Use training measurements instead of --match.")
    if args.training_profile and not training:
        raise ValueError("--training-profile requires training.")
    samples = defaultdict(list)
    scores = []
    if training:
        for key, seconds in training_times.samples(ROOT, args.training_profile):
            samples[key].append(seconds)
    scored = set()
    for root, job, key, seconds in history():
        if training:
            if (
                job.get("workload") != "training"
                or job.get("training_profile") != args.training_profile
            ):
                continue
        else:
            config = job.get("config")
            if (
                job.get("workload", "inference") not in ("inference", "evaluation")
                or not isinstance(job.get("match"), str)
                or not job["match"]
                or (args.match and job["match"] != args.match)
                or job.get("analysis_mode", "standard") != "standard"
                or not isinstance(config, dict)
                or config.get("tracking_backend", "sam3") != "sam3"
                or any(v for k, v in config.items() if k != "tracking_backend")
                or job.get("benchmark")
            ):
                continue
            score = gpu_accuracy.cached_score(
                root, job.get("id"), job.get("replay"), job["match"]
            )
            if score and job["replay"] not in scored:
                scored.add(job["replay"])
                scores.append((key, score))
        # A recovered replay can still be scored even if reconciliation took hours.
        deadline = job.get("deadline")
        if deadline is None and "minutes" in job:
            minutes = job["minutes"]
            if type(minutes) not in (int, float) or not math.isfinite(minutes):
                continue
            deadline = job["rental_start"] + minutes * 60
        if deadline is not None and (
            type(deadline) not in (int, float)
            or not math.isfinite(deadline)
            or job["released"] > deadline
        ):
            continue
        if not (
            job.get("failed_at") or job.get("cleanup_failed") or job.get("key_pending")
        ):
            samples[key].append(seconds)
    result = {
        key: (statistics.median(values), len(values)) for key, values in samples.items()
    }
    for measurement in args.seconds:
        try:
            key, value = measurement.rsplit("=", 1)
            seconds = float(value)
            if not key or not 0 < seconds < math.inf:
                raise ValueError
        except ValueError:
            raise ValueError("Expected --seconds DEVICE=positive_seconds") from None
        result[key] = (seconds, 0)
    return result, scores


def rank(rows, scores, args):
    production = args.mode == "production"
    require_score = (
        production or args.min_correct is not None or args.max_wrong is not None
    )
    evidence, warning = gpu_accuracy.comparable(scores, {r["device"] for r in rows})
    if args.workload == "training":
        warning = None
    elif evidence and min(a["runs"] for a in evidence.values()) < 2:
        warning = "Only one scored run for at least one device. Treat accuracy as provisional."
    for row in rows:
        acc = evidence.get(row["device"])
        row["accuracy"] = acc
        row["eligible"] = not require_score or bool(
            acc
            and (args.min_correct is None or acc["label_correct"] >= args.min_correct)
            and (args.max_wrong is None or acc["label_wrong"] <= args.max_wrong)
        )
    if args.goal == "speed":
        metric = "seconds"
    elif any(row["seconds"] for row in rows):
        metric = "usd"
    else:
        metric = "rate"

    def order(row):
        acc = row["accuracy"]
        quality = (
            (
                -acc["label_correct"],
                acc["label_wrong"],
                -acc["coverage"],
                acc["error_m"],
                acc["misid_s"],
            )
            if acc
            else (math.inf,)
        )
        value = row[metric] if row[metric] is not None else math.inf
        priority = (quality, value) if production else (value, quality)
        return (
            not row["eligible"],
            priority,
            row["rate"],
            row["spot"],
            row["device"],
            row["region"],
        )

    rows.sort(key=order)
    best = (
        rows[0]
        if rows and rows[0]["eligible"] and rows[0][metric] is not None
        else None
    )
    return best, "accuracy" if production else metric, warning


def plan(args):
    minimum = args.min_vram
    if minimum is None:
        minimum = 48 if args.workload == "training" else 24
    if minimum < 24 or (
        args.max_hourly is not None and not 0 < args.max_hourly < math.inf
    ):
        raise ValueError("Require at least 24 GB and a positive finite hourly limit.")
    for threshold in (args.min_correct, args.max_wrong):
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError("Accuracy limits must be fractions from 0 to 1.")
    if args.workload == "training" and (
        args.mode == "production"
        or args.min_correct is not None
        or args.max_wrong is not None
    ):
        raise ValueError("Match accuracy cannot rank training jobs.")
    times, scores = timings(args)
    status, rows = {}, []
    for provider, name in NAMES.items():
        if args.provider not in ("auto", provider):
            continue
        try:
            if provider == "lambda" and not lambda_cloud.token():
                status[provider] = "Set LAMBDA_API_KEY in the private scorer .env"
                continue
            if provider == "jarvis" and getattr(args, "jarvis_vm", False):
                offers = PROVIDERS[name].rates(vm=True)
            else:
                offers = PROVIDERS[name].rates()
            eligible = [
                offer
                for offer in offers
                if offer["available"] > 0
                and offer["vram"] >= minimum
                and offer["currency"] == "USD"
                and 0 < offer["rate"] < math.inf
                and (args.max_hourly is None or offer["rate"] <= args.max_hourly)
                and (args.allow_spot or not offer["spot"])
            ]
        except marketplace.Unavailable as exc:
            status[provider] = str(exc)
            continue
        except (
            OSError,
            subprocess.SubprocessError,
            lambda_cloud.Unavailable,
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
        ):
            status[provider] = (
                "Rate lookup failed. Check provider login and connection."
            )
            continue
        status[provider] = f"{len(eligible)} eligible of {len(offers)} available offers"
        for offer in eligible:
            key = device(offer)
            seconds, count = times.get(key, (None, 0))
            cost = offer["rate"] * seconds / 3600 if seconds else None
            rows.append(
                dict(
                    offer, device=key, seconds=seconds, usd=cost, history_samples=count
                )
            )

    best, basis, warning = rank(rows, scores, args)
    return {
        "mode": args.mode,
        "goal": args.goal,
        "accuracy_warning": warning,
        "workload": args.workload,
        "min_vram": minimum,
        "providers": status,
        "basis": basis,
        "recommendation": best,
        "offers": rows,
    }


def display(args):
    result = plan(args)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for name, message in result["providers"].items():
            print(name, message)
        label = {
            "accuracy": f"hand-label accuracy, then {args.goal}",
            "seconds": "fastest measured time",
            "usd": "estimated workload cost (measured devices first)",
            "rate": "hourly rate (no eligible timings)",
        }[result["basis"]]
        print(f"{args.workload}, ≥{result['min_vram']} GB, ranked by {label}")
        if result["accuracy_warning"]:
            print(result["accuracy_warning"])
        for row in result["offers"]:
            mark = "*" if row is result["recommendation"] else " "
            kind = "spot" if row["spot"] else "on-demand"
            estimate = (
                f"  {row['seconds']:.0f}s ~${row['usd']:.2f}"
                if row["seconds"]
                else "  unmeasured"
            )
            if row["history_samples"]:
                estimate += f"  (history n={row['history_samples']})"
            elif row["seconds"]:
                estimate += "  (manual)"
            if row["accuracy"]:
                a = row["accuracy"]
                estimate += (
                    f"  ID {a['label_correct']:.2%} correct, {a['label_wrong']:.2%} wrong,"
                    f" coverage {a['coverage']:.2%} (scored n={a['runs']})"
                )
            elif args.workload != "training":
                estimate += "  no comparable score"
            if not row["eligible"]:
                estimate += "  excluded"
            print(
                f"{mark} {row['device']} {row['region']} {kind} "
                f"${row['rate']:.2f}/h{estimate}"
            )
        if not result["recommendation"]:
            print(
                "No eligible recommendation. Check limits, capacity, timings or accuracy evidence."
            )
    return 0 if result["recommendation"] else 1
