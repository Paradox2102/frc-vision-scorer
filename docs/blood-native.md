# Running Parallax in Blood

This guide covers the `codex/parallax-blood` worktree. The earlier [cloud comparison](blood-pipeline.md) measured a Python application using shared libraries. This branch starts three native programs. The [full-match comparison](blood-validation.md) covers detector performance, tracking accuracy and the differences in team credit. The [code map](code-map.md) follows a job from the launcher to the export.

| Executable under `.parallax-dev/blood/` | Blood entry point | Responsibilities |
|---|---|---|
| `launcher` | `launch.main` | Hardware detection, installation, saved profiles, browser and desktop UI, diagnostics, updates, benchmarks and evaluation |
| `parallax` | `host.main` | HTTP, WebSockets, scheduling, calibration, tracking, identity, game rules, persistence, video, reports, export and annotation |
| `judge` | `judge.main` | Local Gemma and Whisper endpoints, image and audio preparation, choice probabilities and transcript timing |

## Build

Use the checkout root. The validated build host is Linux x86-64. Install [Anomaly Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25) with its bundled files on PATH. The [CI workflow](../.github/workflows/ci.yml) records the release checksum and system packages. For Ubuntu 24.04, install the native dependencies before the first launch.

```sh
sudo apt install clang-18 git git-lfs curl unzip ffmpeg tesseract-ocr libapriltag3 \
  libsqlite3-dev zlib1g-dev libopencv-dev libavcodec-dev libavformat-dev libavutil-dev libswscale-dev
export BLOOD_CC=clang-18
blood --version
bash web/host/build.sh
./parallax --version
./parallax dev list
```

The workspace pins compiler and dependency versions. The build fetches packages and compiles each entry point with the lock file frozen. The root launcher automatically rebuilds outdated binaries on a source checkout. After switching branches, deleting source files or changing the compiler, run the explicit build again and restart the scorer. The native adapters link to the host's SQLite, OpenCV and FFmpeg libraries. Build inside the target image or on a compatible machine. Check the [Docker instructions](../deploy/docker/README.md) before reusing an image. The Linux desktop window can use WebKitGTK 4.1, with a browser fallback.

Follow the [hardware instructions](installation.md) for model access, LFS and the GPU-specific Python environments. The Blood launcher itself can open and print settings without those environments.

```sh
./parallax config
./parallax install --dry-run
./parallax doctor --models
./parallax start
```

The [first match](development.md#first-match) uses a second terminal in the same checkout. The direct foreground command `./parallax native` bypasses the profile resolver and reads the process environment and project `.env`. It binds to `127.0.0.1:8004` by default. The scorer has no login. Keep the ports private.

## From detections to team paths

New jobs run `tracking_backend=detector` and `whole_match=true`. The [whole-match guide](whole-match-jobs.md) explains the comparison commands, optional masks and how to interpret measured and estimated positions.

1. [Camera tracking](../web/host/tracking.blood) detects and links robots in each view. The preview uses live slots. The scorer saves each fused detection and its assignment, including evidence without a live assignment.
2. [Evidence gathering](../web/host/whole_evidence.blood) decodes the selected source frames again, using the calibration active at each timestamp. It shares that decode between the bumper detector, PARSeq and S4. The model worker returns boxes, digit scores, token IDs and appearance vectors.
3. [The solver](../web/identity/whole_solver.blood) scores competing paths across the match. The [delivery pass](../web/host/whole_delivery.blood) maps solved paths to roster stations. It uses the original detection coordinates for fuel attribution and translates each score event from its processed index to the corresponding source frame.
4. [Finalization](../web/host/results.blood) writes the replay, review evidence, autonomous paths and sidecars before rendering. The default deferred renderer uses the corrected labels. With both deferred rendering and orientation off, the recorded video retains the live preview. Review the final paths in the replay data.
5. The [scouting loader](../web/insights/) uses the solved positions and the same replay's fuel data. The saved `whole_match.json` retains the solver's original segment IDs and survives later manual corrections.

Check `summary.whole_match.status` and `summary.path_source` after completion. A stopped job or a missing match selection skips the solve. Missing roster teams, checkpoints or evidence leave the tracker replay usable with a warning. An explicit `"whole_match":true` in a `pod-job` config requires the result for a successful benchmark. Select `"whole_match":false` for tracker-only analysis.

## Model boundary

At `79d1f58aa` on main, `web/` contained 94,002 Python lines and `launcher/` contained 3,748. The native branch at `b53821743` has 2,942 Python lines across 16 model files and no Python launcher modules. That removes 97.0% of the Python lines in those two directories, including comments and blank lines. The count includes tracked source only. Feature coverage requires separate tests. The minimum size of the bindings depends on the model libraries.

The authoritative list is [model-files.txt](../web/host/model-files.txt). Each process receives a specific operation, tensors or image bytes and the relevant model settings. A fixture can replace that transport and run through the same native tracking, scoring, SQLite and rendering code. The manifest test checks both tracked Python files under `web/` and `launcher/` and the contents of a clean distribution.

| Python modules under `web/` | Reason for keeping them |
|---|---|
| `model_worker.py`, `model_bench.py`, `model_device.py` | Model loading, device selection, tensor transport, detector, embedding and OCR inference, accelerator measurements |
| `mask_model.py`, `field/sam3_*.py`, `rocm_attention.py` | SAM 2 and SAM 3 predictor state, checkpoints, tensor operations and accelerator compatibility |
| `student_models.py`, `students/parseq.py`, `students/field_keypoints.py` | Network architectures and inference for bumper digits, appearance and calibration points |
| `frc_judge/worker.py`, `inference/vlm_worker.py`, `hud/appearance_worker.py` | Local language, speech and appearance model operations |
| `launch/model_probe.py` | Inspect the selected Python environment and exercise real accelerator kernels in a separate process |

The model libraries include PyTorch, Ultralytics, Meta SAM, Transformers and PEFT. The scorer sends requests through local pipes. Local services also use loopback HTTP. Hosted readers and outbound integrations retain their own configuration. Leaving `JEV_URL` unset selects the local Gemma judge. An explicitly empty URL selects hosted Jev and requires credentials. Check the active settings before sending any data to a remote reader.

In a linked worktree the launcher can borrow the main checkout's model files and virtual environments. Use `PARALLAX_MODEL_ROOT` and `PARALLAX_MODEL_PYTHON` to select them explicitly. The worktree owns its database, local settings, uploads and replays. Keep those directories independent. Use distinct ports for simultaneous services.

## Distribute a build

```sh
bash web/host/bundle.sh /absolute/path/to/new-directory
```

Use a new, private directory. The script copies the native programs, launch scripts, model manifest entries and tracked assets. Supply the model root and interpreter separately. Credentials, uploads, database, LFS model weights, Python environments, logs and the test reference are excluded. The source-free bundle can run inference with those dependencies available. Use a source checkout for updates, development and training.

The repository still contains Python for test harnesses, training, offline research, deployment administration and historical comparisons. The public website and these developer tools are separate from the distributed scorer. Browser pages still use HTML, CSS and JavaScript. C and C++ adapters connect Blood to native libraries and the window system.

## Verify

```sh
(cd web && blood check --frozen && blood test --frozen && blood lint --frozen)
bash tests/cpu.sh
./parallax benchmarks --check
python -S -m scripts.contributor_docs --check
node --test tests/scouting_examples.test.mjs
```

Install the [test environment](testing.md) first. The historical test suite reads a pinned Git archive. Only that suite requires the three legacy shared libraries. It never services requests from the native application. For a real match, wait for final labels, examine `degradation_warnings`, check `window_labels.aborted` and `window_labels.lineup_failed`, and compare against the hand tracks with `./parallax dev evaluate --latest`.

For camera concurrency, use [the isolated tracking comparison](../deploy/runpod/README.md#repeating-the-tracking-benchmark). For hand labeling, use `./parallax native annotate` for tracks or `./parallax native boxes` for negative crops. Both bind to loopback and store edits locally. Use a copy of the labels for experiments.
