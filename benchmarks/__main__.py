"""Regenerate the public table or check it without modifying the checkout."""

import argparse
from pathlib import Path

from launcher.config import MODES
from launcher.reports import medians, peak_mib, records

from . import concurrency

ROOT = Path(__file__).resolve().parents[1]


def render(rows):
    lines = [
        "# Hardware results",
        "",
        "Each time is the median of three warm runs tracking three moving targets in a 20-second synthetic clip on one camera. Lower is faster. These measurements exclude the reader, detection, video decoding and match analysis.",
        "",
        "Peak MiB is the largest PyTorch allocation across the nine runs. The Apple Silicon benchmark uses Metal and does not collect this reading. A dash (—) means the measurement is unavailable.",
        "",
        "See the [protocol and contribution guide](README.md). Click a GPU for its raw measurements and driver details.",
        "",
        "| GPU | Provider | Profile | Runtime | CPUs | Speed (5 fps) | Balanced (10 fps) | Detail (15 fps) | Peak MiB | Version |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    micro = [
        "",
        "## Component tests",
        "",
        "Detector time is per frame. Loading covers 16 JPEGs at the suggested worker count. HUD times cover 12 frames. All values are in milliseconds.",
        "",
        "| GPU | Runtime | Cameras / jobs | Detector | Loaders | Load | HUD serial | HUD parallel |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in rows:
        hw = row["hardware"]
        gpu = f"[{hw['gpu']}](results/{name})"
        if row["tracking"]:
            times = medians(row["tracking"])
            peak = peak_mib(row["tracking"])
            cells = [
                gpu,
                row["provider"],
                row["profile"],
                row["runtime"],
                str(hw["cpus"]),
                *(f"{times[k]:.2f} s" for k in MODES),
                str(peak) if peak is not None else "—",
                row["version"],
            ]
            lines.append("| " + " | ".join(cells) + " |")
        m = row["micro"]
        n = str(m["frame_workers"])
        cells = [
            gpu,
            row["runtime"],
            f"{row['cameras']} / {row['jobs']}",
            m["detector_ms"],
            n,
            m["load_ms"][n],
            m["hud_ms"]["serial"],
            m["hud_ms"].get("parallel", "—"),
        ]
        micro.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(lines + micro) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = ROOT / "benchmarks/RESULTS.md"
    table = render(records(ROOT)) + concurrency.render(
        target.with_name("concurrency.csv")
    )
    if args.check:
        if target.read_text(encoding="utf-8") != table:
            raise SystemExit("Benchmark table is stale. Run python -m benchmarks")
    else:
        target.write_text(table, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
