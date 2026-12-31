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
- The engine is written for NVIDIA cards. AMD, Apple and processor-only are not supported yet.
