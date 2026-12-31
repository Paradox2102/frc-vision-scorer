# What the one-pass engine needs

Measured on 31 December 2026 with 2026casnd QM14 (171 s, 60 pictures a second) and 2025gal QM41 on a Ryzen 5 7600X and an RTX 3090. The small
machines are the same computer with fewer cores and a cap on graphics memory. No smaller card was tried.

| Run | Time | Graphics memory | GPU busy | CPU | RAM |
|---|---|---|---|---|---|
| 2026, everything free | 98 to 108 s | 1.8 GB | 13 to 29%, desktop included | 2.6 cores | 4 GB |
| 2026, 4 cores, at most 3.5 GB | 102 s | 1.8 GB | 26% | 2.6 cores | 4 GB |
| 2026, 2 cores, at most 3.5 GB | 120 s | 1.8 GB | 24% | 2.2 cores | 4 GB |
| 2025, everything free | 46 s | 2.4 GB | 38% | 2.6 cores | 5 GB |
| 2026 with the announcer | 122 s | 13.2 GB | 37% | 2.9 cores | 13 GB |

- The time goes into decoding the recording on one processor thread. The graphics card waits most of the time.
- Tesseract starts a thread per core and spins. Without `OMP_THREAD_LIMIT=1` the two-core run took 1,079 s (`web/field/onepass/job.py`).
- On a Mac every Tesseract start used to copy the memory map of the whole scorer and stall it. `web/tesseract_start.py` prevents that.
- The engine takes the best chip it finds: CUDA (NVIDIA, or AMD with ROCm), Apple's Metal, else the processor. On the processor alone it needs about
  4 s for a second of a match on this Ryzen, so some 12 minutes a match. It found the same robots as the RTX 3090 (665 of 666 sightings in 5 s of a match).
  **Metal and ROCm are untested.**

## Try it on a Mac

With an [Apple Silicon install](installation.md#apple-silicon-macs) in place:

```bash
git fetch origin && git switch onepass-engine && git lfs pull
```

Restart the app with one pass as the default engine:

```bash
TRACKING_BACKEND=onepass FRC_HOST=127.0.0.1 .venv/bin/python web/app.py
```

Load an event with calibrated cameras and process a 2026 match as usual. Or leave the default alone and choose **One pass** under
**Tracking backend** in the classic scorer's debug mode. The finished replay links to **Layers and announcer calls**. The announcer itself needs the
local language model, which needs CUDA, so on a Mac it is skipped. 2025 matches run from `scripts/onepass/reefscape_run.py`, not from the app.

Worth sending back: the log's `[onepass]` lines, the time of the match, and whether paths and shots look like the ones from the NVIDIA machine.
