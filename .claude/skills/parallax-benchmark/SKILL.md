---
name: parallax-benchmark
description: Benchmark Parallax on the user's GPU, reproduce the standardized SAM 3 presets and prepare a hardware report for review.
---

Before selecting benchmark compute, automatically run `./parallax dev gpu inference --json` under the GPU selection rules in AGENTS.md. Preserve any requested hardware target. Use only measurements of the same benchmark and preset for speed comparisons.

Use benchmarks/README.md. Stay on the selected hardware. A provider flag only labels the report.

1. Check `./parallax config` and `./parallax doctor --models` for the intended runtime. Avoid competing jobs. Distinguish launch or reader failures from the tracker checks needed here.
2. From the root run `./parallax benchmark --presets --export hardware.json` with a new filename. For Docker add `--runtime docker`. For the short detector, loader and HUD test omit `--presets`. Leave saved tuning alone unless requested.
3. Report GPU, CPUs, runtime and medians for the three single-camera synthetic workloads. For actual match latency use `./parallax dev run` and time through final labels. For paired queue throughput see benchmarks/CONCURRENCY.md.
4. Review the exported fields locally. Share only on request. For a results PR use a unique lowercase filename under benchmarks/results/, run `python -m benchmarks` then `python -m benchmarks --check` and include the generated table. Do not edit samples.
