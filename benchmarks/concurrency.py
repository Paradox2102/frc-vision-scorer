"""Summarize the paired Curie replay trials separately from single-camera presets."""

import csv
import math
import re
from collections import defaultdict
from statistics import median

# The source footage hosts are documented in CONCURRENCY.md. The preset
# reports sometimes ran on different machines with the same GPU name.
PROVIDERS = {
    "3090": "local",
    "5090": "vast",
    "PRO 6000": "vast",
    "A40": "runpod",
    "L40S": "runpod",
    "A100": "runpod",
}


def trials(path):
    """Keep different CPU quotas and different job counts separate."""
    groups = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as data:
        for line, row in enumerate(csv.DictReader(data), 2):
            if not (
                re.fullmatch(r"[A-Za-z0-9 ]+", row["gpu"])
                and (row["cpus"] or "").isdigit()
                and row["clip"] in ("A", "B", "C")
                and row["jobs"] in ("1", "2")
                and row["parallel"] in ("0", "1")
                and 1 <= int(row["views"]) <= int(row["requested"]) <= 3
                and int(row["frames"]) == (570 if row["clip"] == "C" else 120)
                and int(row["reads"]) > 0
                and row["retries"] == row["errors"] == "0"
                and 0 <= int(row["named"]) <= int(row["observations"])
                and all(
                    0 < float(row[key]) < math.inf
                    for key in (
                        "batch_s",
                        "tracking_s",
                        "analysis_s",
                        "job_s",
                        "peak_mib",
                    )
                )
                and all(
                    re.fullmatch("[0-9a-f]{16}", row[k])
                    for k in ("positions", "ids", "events", "scores")
                )
            ):
                raise ValueError(f"Incomplete replay trial at {path}:{line}")
            groups[(row["gpu"], row["cpus"])].append(row)
    return groups


def paired(rows, parallel, metric):
    # Give both excerpts equal weight even when one has more repeats.
    totals = []
    for clip in ("A", "B"):
        samples = [
            float(r[metric])
            for r in rows
            if r["jobs"] == r["requested"] == "1"
            and r["clip"] == clip
            and r["parallel"] == parallel
        ]
        if not samples:
            raise ValueError(f"Missing paired analysis control for clip {clip}")
        totals.append(median(samples))
    return sum(totals)


def summaries(path):
    """Share the measured comparisons between the launcher and the public table."""
    for (device, cpus), rows in trials(path).items():
        gpu = "RTX " + device if device in ("3090", "5090", "PRO 6000") else device
        analysis = [paired(rows, p, "analysis_s") for p in ("0", "1")]
        tracking = []
        for views in ("1", "2", "3"):
            times = [
                float(r["tracking_s"])
                for r in rows
                if r["jobs"] == r["parallel"] == "1"
                and r["clip"] == "A"
                and r["requested"] == r["views"] == views
            ]
            tracking.append(median(times) if times else None)
        minute = [
            {
                "workers": int(r["views"]),
                "tracking": float(r["tracking_s"]),
                "labels": float(r["job_s"]),
                "peak": int(r["peak_mib"]) / 1024,
                "named": f"{r['named']} / {r['observations']}",
            }
            for r in sorted(rows, key=lambda r: r["views"])
            if r["clip"] == "C"
        ]
        queue = None
        groups = defaultdict(list)
        for row in rows:
            groups[row["batch"]].append(row)
        pairs = {}
        for batch in groups.values():
            if len(batch) == 1 and batch[0]["jobs"] == "1":
                continue
            if (
                {r["clip"] for r in batch} != {"A", "B"}
                or len(batch) != 2
                or len(
                    {
                        (r["jobs"], r["parallel"], r["requested"], r["batch_s"])
                        for r in batch
                    }
                )
                != 1
            ):
                raise ValueError(f"Inconsistent batch for {gpu}, {cpus} CPUs")
            b, a = batch
            if b["clip"] == "B" and b["parallel"] == "1":
                pairs[b["jobs"]] = (b, a)
        if "2" in pairs:
            serial, overlap = pairs["1"], pairs["2"]
            limit = serial[0]["requested"]
            if overlap[0]["requested"] != limit:
                raise ValueError(f"Mismatched camera limits for {gpu}")
            one, two = (float(p[0]["batch_s"]) for p in (serial, overlap))
            cameras = [
                " / ".join(r["views"] for r in pair) for pair in (serial, overlap)
            ]
            peak = max(int(r["peak_mib"]) for r in overlap) / 1024
            queue = {
                "limit": int(limit),
                "cameras": cameras,
                "one": one,
                "two": two,
                "saved": 1 - two / one,
                "peak": peak,
            }
        yield {
            "gpu": gpu,
            "provider": PROVIDERS.get(device, "other"),
            "cpus": int(cpus),
            "analysis": analysis,
            "tracking": tracking,
            "queue": queue,
            "minute": minute,
        }


def render(path):
    lines = [
        "",
        "## Real footage",
        "",
        "Times in seconds. See the [trial design, limits and recommendations](CONCURRENCY.md) and [per-job data](concurrency.csv).",
        "",
        "Analysis sums the median loop time for each of two clips with one camera worker and one job. Tracking uses clip A with parallel analysis and the indicated number of actual camera workers. A reduced worker count never counts as a result for the requested setting.",
        "",
        "| GPU | CPUs | Analysis off | Analysis on | Tracking 1 | Tracking 2 | Tracking 3 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    batches = [
        "",
        "The next table compares the same two clips submitted in the same order, with parallel analysis and the same camera limit. The camera columns give the actual worker counts on B and A. Peak memory is sampled across the whole GPU during the two-job batch.",
        "",
        "| GPU | CPUs | Limit | Cameras, serial | Cameras, overlap | One job | Two jobs | Time saved | Peak GiB |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    longer = [
        "",
        "### One-minute camera test",
        "",
        "Curie C with one job, parallel analysis and 570 samples. The table lists actual camera workers. Time to labels includes all stages of the job.",
        "",
        "| GPU | CPUs | Workers | Tracking | Time to labels | Peak GiB | Named observations |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in summaries(path):
        host = [result["gpu"], str(result["cpus"])]
        analysis = [f"{t:.1f}" for t in result["analysis"]]
        tracking = [f"{t:.1f}" if t is not None else "—" for t in result["tracking"]]
        lines.append("| " + " | ".join([*host, *analysis, *tracking]) + " |")
        if queue := result["queue"]:
            cells = [
                *host,
                str(queue["limit"]),
                *queue["cameras"],
                f"{queue['one']:.1f}",
                f"{queue['two']:.1f}",
                f"{queue['saved']:.1%}",
                f"{queue['peak']:.1f}",
            ]
            batches.append("| " + " | ".join(cells) + " |")
        for row in result["minute"]:
            cells = [
                *host,
                str(row["workers"]),
                f"{row['tracking']} s",
                f"{row['labels']} s",
                f"{row['peak']:.1f}",
                row["named"],
            ]
            longer.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines + batches + longer) + "\n"
