# What the one-pass engine needs

Measured on 31 December 2026 with 2026casnd QM14 (171 s, 60 pictures a second) and 2025gal QM41 on a Ryzen 5 7600X and an RTX 3090. The small
machines are the same computer with fewer cores and a cap on graphics memory. No smaller card was tried.

| Run | Time | Graphics memory | GPU busy | CPU | RAM |
|---|---|---|---|---|---|
| 2026, everything free | 98 to 108 s | 1.8 GB | 13 to 29%, desktop included | 2.6 cores | 4 GB |
| 2026, 4 cores, at most 3.5 GB | 102 s | 1.8 GB | 26% | 2.6 cores | 4 GB |
| 2026, 2 cores, at most 3.5 GB | 120 s | 1.8 GB | 24% | 2.2 cores | 4 GB |
| 2025, everything free | 46 s | 2.4 GB | 38% | 2.6 cores | 5 GB |
| 2026 with the announcer | 94 s | 4.1 GB | 19% | 2.8 cores | 4.3 GB |
| 2026 with the announcer, at most 3.5 GB | 111 s | 2.8 GB | 16% | 2.5 cores | 4.7 GB |
| 2025 with the announcer | 43 s | 4.9 GB | 34% | 2.9 cores | 5 GB |
| 2025 with the announcer, at most 3.5 GB | 51 s | 2.8 GB | 29% | 2.4 cores | 5.2 GB |
| 2026 on the processor alone, no announcer | 1,073 s, other work running | none | | 5.3 cores | 3.8 GB |

So a graphics card with 4 GB and 8 GB of RAM should do, announcer included. With less than 6 GB free he is heard after the engine is done, not beside it.

- The time goes into decoding the recording on one processor thread. The graphics card waits most of the time.
- Tesseract starts a thread per core and spins. Without `OMP_THREAD_LIMIT=1` the two-core run took 1,079 s (`web/field/onepass/job.py`).
- The engine takes the best chip it finds: CUDA (NVIDIA, or AMD with ROCm), Apple's Metal, else the processor. On the processor alone a
  whole match took 18 minutes on this Ryzen and gave 9,081 positions, against 9,080 on the RTX 3090.
  Metal is [measured below](#on-a-mac). **ROCm is untested.**

## On a Mac

Measured on 31 December 2026 on an M5 Pro (15 processor cores, 16 graphics cores, 24 GB) with macOS 27.3 and PyTorch 2.15. Both matches have three
cameras. Processor and graphics share one memory, so the last column holds everything.

| Run | Time | SAM 3 on the same Mac | GPU busy | CPU | Memory, Metal included |
|---|---|---|---|---|---|
| 2026cur QM8 (171 s, 60 pictures a second) | 102 to 103 s | 63 min | 81 to 85% | 1.9 cores | 11 to 12 GB |
| 2026cur QM8 with the announcer | 130 s | | 81% | 1.6 cores | 12 GB |
| 2025hop QM2 (161 s, 30 pictures a second), paths and names only | 108 s | 38 min | 84% | 1.7 cores | 15 GB |
| 2025hop QM2 with the announcer, paths and names only | 141 s | | 80% | 1.4 cores | 15 GB |

| Hand labels, within 1 m | One pass: correct / wrong / missed | SAM 3: correct / wrong / unnamed / missed |
|---|---|---|
| 2026cur QM8, 3,085 marks | 2,740 / 26 / 319 | 2,050 / 28 / 536 / 471 |
| 2025hop QM2, 2,960 marks | 2,846 / 23 / 91 | 2,324 / 12 / 301 / 323 |

- Here the graphics chip is the limit, not decoding. Under steady load it slows by about a tenth after 15 seconds.
- Metal holds 5 to 7 GB, of which about 0.5 GB is in use at a time. The rest is PyTorch's cache. A Mac with 16 GB is untested.
- Metal and the processor gave the same 241 robots and 153 bumper reads in 2.5 s of QM8. The processor alone needed
  about 4.6 s for a second of the match.
- Every Tesseract start used to copy the memory map of the whole scorer and stall it. Both matches took about 160 s. With `web/tesseract_start.py` the
  results are identical at the times above.
- The engine alone on QM8, warm, best of two (`scripts/onepass/timing.py`): 79 s for robots only, 81 s with shots, 85 s with headings too and 86 s with
  the scoreboard. A job adds loading, the camera check, the ball counter and saving.
- The announcer is heard after the engine is done: 27 and 32 s for Whisper, 0.4 s for the reader. The engine lets its memory go first, so the job
  needs 5 to 6 GB by then and the peak stays where it was. Paths are identical with and without him.
- Not tried on a Mac: 2025 pieces and climbs (`scripts/onepass/reefscape_run.py`), and shot credit against the NVIDIA machine.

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
**Tracking backend** in the classic scorer's debug mode. The finished replay links to **Layers and announcer calls**. The announcer
is heard after the engine is done. The first time Whisper is downloaded (1.6 GB). 2025 matches run from `scripts/onepass/reefscape_run.py`, not from the app.

Worth sending back from another Mac: its memory, the log's `[onepass]` lines, the time of the match, and whether paths and shots look like the ones
from the NVIDIA machine.
