"""Read-only development planner. No job submission or provider mutations."""

import json
import math
import statistics
import subprocess
from collections import defaultdict

from . import lambda_cloud
from .cloud_provider import PROVIDERS
from .jarvis import ROOT

NAMES = {"jarvis": "Jarvis Labs", "lambda": "Lambda Cloud"}


def device(offer):
    # Keep PCIe and SXM SKUs separate even when their marketing names match.
    sku = offer.get("sku", offer["gpu"])
    return f"{offer['provider'].split()[0].lower()}/{sku}/{offer['vram']}"


def timings(args):
    samples = defaultdict(list)
    if args.match:
        if args.workload == "training":
            raise ValueError(
                "Use training measurements with --seconds instead of --match."
            )
        for path in (ROOT / ".parallax-dev/cloud").glob("*/job.json"):
            job = json.loads(path.read_text())
            if (
                job["stage"] == "Complete"
                and job["match"] == args.match
                and job.get("analysis_mode", "standard") == "standard"
                and not any(job["config"].values())
            ):
                seconds = job["released"] - job["rental_start"]
                if 0 < seconds < math.inf:
                    samples[device(job["offer"])].append(seconds)
    result = {key: statistics.median(values) for key, values in samples.items()}
    for measurement in args.seconds:
        try:
            key, value = measurement.rsplit("=", 1)
            seconds = float(value)
            if not key or not 0 < seconds < math.inf:
                raise ValueError
        except ValueError:
            raise ValueError("Expected --seconds DEVICE=positive_seconds") from None
        result[key] = seconds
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
            seconds = times.get(key)
            cost = offer["rate"] * seconds / 3600 if seconds else None
            rows.append(dict(offer, device=key, seconds=seconds, usd=cost))

    # Missing measurements must never look like zero runtime or free compute.
    if args.goal == "speed":
        basis = "seconds"
    elif rows and all(row["seconds"] for row in rows):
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
            "usd": "estimated workload cost",
            "rate": "hourly rate (incomplete timing coverage)",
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
            print(
                f"{mark} {row['device']} {row['region']} {kind} "
                f"${row['rate']:.2f}/h{estimate}"
            )
        if not result["recommendation"]:
            print("No eligible recommendation. Check limits, capacity or timings.")
    return 0 if result["recommendation"] else 1
