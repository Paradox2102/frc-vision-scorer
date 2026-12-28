"""Read-only development planner. No job submission or provider mutations."""

import json
import math
import os
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

from . import lambda_cloud, training_times
from .cloud_provider import PROVIDERS
from .jarvis import ROOT

NAMES = {"jarvis": "Jarvis Labs", "lambda": "Lambda Cloud"}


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
            yield job, key, end - start


def timings(args):
    training = args.workload == "training"
    if training and args.match:
        raise ValueError("Use training measurements instead of --match.")
    if args.training_profile and not training:
        raise ValueError("--training-profile requires training.")
    samples = defaultdict(list)
    if training:
        for key, seconds in training_times.samples(ROOT, args.training_profile):
            samples[key].append(seconds)
    for job, key, seconds in history():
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
                or any(config.values())
            ):
                continue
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
    return result


def plan(args):
    minimum = args.min_vram
    if minimum is None:
        minimum = 48 if args.workload == "training" else 24
    if minimum < 24 or (
        args.max_hourly is not None and not 0 < args.max_hourly < math.inf
    ):
        raise ValueError("Require at least 24 GB and a positive finite hourly limit.")
    times = timings(args)
    status, rows = {}, []
    for provider, name in NAMES.items():
        if args.provider not in ("auto", provider):
            continue
        try:
            if provider == "lambda" and not lambda_cloud.token():
                status[provider] = "Set LAMBDA_API_KEY in the private scorer .env"
                continue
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

    # Missing measurements must never look like zero runtime or free compute.
    if args.goal == "speed":
        basis = "seconds"
    elif any(row["seconds"] for row in rows):
        basis = "usd"
    else:
        basis = "rate"
    rows.sort(
        key=lambda r: (
            r[basis] if r[basis] is not None else math.inf,
            r["rate"],
            r["spot"],
            r["device"],
            r["region"],
        )
    )
    best = rows[0] if rows and rows[0][basis] is not None else None
    return {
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
            "seconds": "fastest measured time",
            "usd": "estimated workload cost (measured devices first)",
            "rate": "hourly rate (no eligible timings)",
        }[result["basis"]]
        print(f"{args.workload}, ≥{result['min_vram']} GB, ranked by {label}")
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
            print(
                f"{mark} {row['device']} {row['region']} {kind} "
                f"${row['rate']:.2f}/h{estimate}"
            )
        if not result["recommendation"]:
            print("No eligible recommendation. Check limits, capacity or timings.")
    return 0 if result["recommendation"] else 1
