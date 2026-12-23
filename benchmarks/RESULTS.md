# Hardware results

Each time is the median of three warm runs tracking three moving targets in a 20-second synthetic clip on one camera. Lower is faster. These measurements exclude the reader, detection, video decoding and match analysis.

Peak MiB is the largest PyTorch allocation across the nine runs. The Apple Silicon benchmark uses Metal and does not collect this reading. A dash (—) means the measurement is unavailable.

See the [protocol and contribution guide](README.md). Click a GPU for its raw measurements and driver details.

| GPU | Provider | Profile | Runtime | CPUs | Speed (5 fps) | Balanced (10 fps) | Detail (15 fps) | Peak MiB | Version |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| [NVIDIA GeForce RTX 3090](results/2026-12-18-3090-docker.json) | local | nvidia-24gb | docker | 12 | 24.23 s | 48.37 s | 72.90 s | 6018 | 2026.1.0.0 |
| [NVIDIA GeForce RTX 3090](results/2026-12-18-3090-native.json) | local | nvidia-24gb | native | 12 | 24.23 s | 48.31 s | 72.87 s | 6018 | 2026.1.0.0 |
| [NVIDIA GeForce RTX 4090](results/2026-12-18-4090-native.json) | vast | nvidia-24gb | native | 8 | 11.87 s | 23.80 s | 35.90 s | 6018 | 2026.1.0.0 |
| [NVIDIA GeForce RTX 5090](results/2026-12-18-5090-native.json) | vast | nvidia-32gb | native | 31 | 7.17 s | 14.30 s | 21.50 s | 6018 | 2026.1.0.0 |
| [NVIDIA A100-SXM4-80GB](results/2026-12-18-a100-native.json) | runpod | nvidia-80gb | native | 21 | 10.41 s | 20.73 s | 30.67 s | 6020 | 2026.1.0.0 |
| [NVIDIA A40](results/2026-12-18-a40-native.json) | runpod | nvidia-48gb | native | 8 | 20.21 s | 40.83 s | 61.34 s | 6020 | 2026.1.0.0 |
| [NVIDIA GB10](results/2026-12-18-gb10-native.json) | vast | nvidia-spark | native | 20 | 37.64 s | 75.38 s | 113.09 s | 6024 | 2026.1.0.0 |
| [AMD Instinct MI350 OAM](results/2026-12-18-mi350-docker.json) | runpod | amd-rocm | docker | 28 | 10.76 s | 21.51 s | 32.52 s | 6166 | 2026.1.0.0 |
| [AMD Instinct MI350 OAM](results/2026-12-18-mi350-native-fixed.json) | runpod | amd-rocm | native | 28 | 10.88 s | 21.60 s | 32.36 s | 6166 | 2026.1.0.0 |

## Component tests

Detector time is per frame. Loading covers 16 JPEGs at the suggested worker count. HUD times cover 12 frames. All values are in milliseconds.

| GPU | Runtime | Cameras / jobs | Detector | Loaders | Load | HUD serial | HUD parallel |
|---|---|---:|---:|---:|---:|---:|---:|
| [NVIDIA GeForce RTX 3090](results/2026-12-18-3090-docker.json) | docker | 1 / 1 | 7.417 | 8 | 28.541 | 17.913 | 16.759 |
| [NVIDIA GeForce RTX 3090](results/2026-12-18-3090-native.json) | native | 1 / 1 | 6.876 | 8 | 28.381 | 25.833 | 16.676 |
| [NVIDIA GeForce RTX 4090](results/2026-12-18-4090-native.json) | native | 1 / 1 | 7.541 | 8 | 57.208 | 37.816 | 36.195 |
| [NVIDIA GeForce RTX 5090](results/2026-12-18-5090-native.json) | native | 1 / 1 | 3.896 | 8 | 19.607 | 12.948 | 11.796 |
| [NVIDIA A100-SXM4-80GB](results/2026-12-18-a100-native.json) | native | 1 / 1 | 6.5 | 16 | 28.607 | 33.407 | 31.323 |
| [NVIDIA A40](results/2026-12-18-a40-native.json) | native | 1 / 1 | 8.076 | 1 | 211.759 | 33.495 | 30.454 |
| [NVIDIA GB10](results/2026-12-18-gb10-native.json) | native | 1 / 1 | 5.989 | 16 | 27.132 | 10.947 | 12.021 |
| [AMD Instinct MI350 OAM](results/2026-12-18-mi350-docker.json) | docker | 1 / 1 | 5.114 | 16 | 18.581 | 17.351 | 17.338 |
| [AMD Instinct MI350 OAM](results/2026-12-18-mi350-native-fixed.json) | native | 1 / 1 | 4.948 | 16 | 16.701 | 16.481 | 16.07 |
| [AMD Instinct MI350 OAM](results/2026-12-18-mi350-native.json) | native | 1 / 1 | 4.675 | 16 | 16.957 | 16.26 | 16.008 |

## Real footage

Times in seconds. See the [trial design, limits and recommendations](CONCURRENCY.md) and [per-job data](concurrency.csv).

Analysis sums the median loop time for each of two clips with one camera worker and one job. Tracking uses clip A with parallel analysis and the indicated number of actual camera workers. A reduced worker count never counts as a result for the requested setting.

| GPU | CPUs | Analysis off | Analysis on | Tracking 1 | Tracking 2 | Tracking 3 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 12 | 42.6 | 29.4 | 89.7 | — | — |
| RTX 3090 | 4 | 42.8 | 38.0 | 88.2 | — | — |
| RTX 5090 | 16 | 25.0 | 20.1 | 29.2 | 28.3 | — |
| RTX PRO 6000 | 31 | 24.9 | 19.5 | 23.3 | 22.5 | 24.0 |
| A40 | 8 | 86.9 | 83.7 | 86.6 | 79.2 | — |
| L40S | 14 | 58.5 | 45.4 | 55.5 | 54.1 | — |
| A100 | 14 | 64.3 | 60.0 | 67.5 | 63.0 | 67.7 |

The next table compares the same two clips submitted in the same order, with parallel analysis and the same camera limit. The camera columns give the actual worker counts on B and A. Peak memory is sampled across the whole GPU during the two-job batch.

| GPU | CPUs | Limit | Cameras, serial | Cameras, overlap | One job | Two jobs | Time saved | Peak GiB |
|---|---:|---:|---|---|---:|---:|---:|---:|
| RTX PRO 6000 | 31 | 3 | 3 / 3 | 3 / 3 | 111.9 | 81.6 | 27.1% | 37.7 |
| A40 | 8 | 2 | 2 / 2 | 2 / 2 | 524.3 | 349.6 | 33.3% | 29.9 |
| L40S | 14 | 3 | 2 / 2 | 2 / 2 | 230.5 | 198.0 | 14.1% | 29.5 |
| A100 | 14 | 3 | 3 / 3 | 3 / 3 | 341.9 | 237.5 | 30.5% | 37.0 |

### One-minute camera test

Curie C with one job, parallel analysis and 570 samples. The table lists actual camera workers. Time to labels includes all stages of the job.

| GPU | CPUs | Workers | Tracking | Time to labels | Peak GiB | Named observations |
|---|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | 31 | 1 | 78.69 s | 160.8 s | 25.0 | 2147 / 2859 |
| RTX PRO 6000 | 31 | 2 | 68.63 s | 150.8 s | 32.5 | 2137 / 2859 |
| RTX PRO 6000 | 31 | 3 | 66.9 s | 145.9 s | 37.7 | 2151 / 2859 |
