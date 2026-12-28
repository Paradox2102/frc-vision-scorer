# What the regression tests cover

[CPU regressions](../.github/workflows/ci.yml) runs on pull requests, pushes to main, manual dispatch and release builds. GitHub compiles the Blood workspace and runs Blood and Python 3.12 tests on Linux. It skips LFS downloads and installs a small [test environment](../tests/requirements-ci.txt) without PyTorch. Tests use generated frames, small field fixtures, temporary Git repositories and simulated service responses.

| Check | Example regression it catches |
|---|---|
| Field geometry, radar and fusion | A corner observation shifts a stationary robot, or two views duplicate a robot |
| Tracking with scripted predictions | An occluded track changes teams or a spurious detection teleports it |
| Identity and window labels | A bad reader response assigns the next team's number to the wrong robot |
| Ground-truth scoring | A change in alignment or interpolation silently changes the accuracy metric |
| Contributor workflow | A stale skill copy, incorrect settings reference, identical A/B arms or a failed reader counted as a successful comparison |
| Launcher and deployment | Unsafe concurrency, keys in process arguments, inconsistent CLI and browser settings, or overwriting a modified checkout |
| Desktop and web UI in headless Chromium | Incorrect preset timings, missing comparison data, a broken issue link or installing after canceling |
| [Scouting import examples](scouting-export/README.md) | Missing teams, distance counted across tracking gaps or outdated example output |
| Release and community data | A malformed version, invalid timing, unexpected report field, or stale comparison table |

Follow the [native build guide](blood-native.md#build) first. `tests/cpu.sh` builds the executables and the legacy comparison libraries as needed. Run the same tests from the repository root. Use a Python 3.12 virtual environment with Git, Git LFS, Node and Docker Compose available.

```bash
uv venv --python 3.12 .venv-ci
uv pip install --python .venv-ci/bin/python -r tests/requirements-ci.txt
source .venv-ci/bin/activate
python -m playwright install --only-shell chromium
bash tests/cpu.sh
./parallax benchmarks --check
python -m scripts.contributor_docs --check
node --check launcher/launcher.js
node --test tests/scouting_examples.test.mjs
PARALLAX_GPU_ACCESS=toolkit docker compose config --quiet
PARALLAX_GPU_ACCESS=host docker compose config --quiet
PARALLAX_GPU_ACCESS=rocm docker compose config --quiet
PARALLAX_GPU_ACCESS=rocm-kfd docker compose config --quiet
```

The [browser test](../tests/test_launcher_browser.py) starts a loopback launcher with temporary preferences, an example GPU and simulated GitHub responses. It checks the displayed timings against recorded reports and exercises the installation dialog. [Git update tests](../tests/test_launcher_releases.py) use temporary local repositories to verify fast-forwards and rejected updates. CI checks Compose configuration for each GPU access method. It never rents hardware or measures GPU speed.

## Current tests and the Python reference

Run `(cd web && blood check && blood test && blood lint)` for the native packages. The `tests/test_native_*.py` tests launch compiled binaries in private temporary directories with generated media, model fixtures and loopback servers. Run `bash tests/cpu.sh` for those tests and the separate regression suite. The historical suite alone cannot validate a change to the native application.

`tests/with-reference.sh` extracts the Python scorer, launcher and benchmark code at `79d1f58aad4f007879eb049f907a1a24117bedbf` into an ignored directory. This revision includes the detector and whole-match defaults. Use `bash tests/with-reference.sh python -m pytest -q tests/test_gt_scoring.py` for an offline comparison.

The [native two-camera job](../tests/test_native_whole_match.py) checks the detector default, a complete solve and a missing-model fallback. The [paired replay test](../tests/test_whole_match_oracle.py) verifies that changing the roster slot moves the review labels and draw log with the physical observation. Run both comparisons against a current native build.

```sh
python -m pytest -q tests/test_native_whole_match.py tests/test_native_student_worker.py
bash tests/with-reference.sh python -m pytest -q tests/test_whole_match_oracle.py
```

The PARSeq tensor test needs the model environment. It creates a small temporary network with random weights. For the historical application checks, use `bash tests/with-reference.sh /path/to/reference/bin/python -m pytest -q tests/test_whole_match_scorer.py`.

For the shared library ABI tests, run `bash tests/with-reference.sh --blood-abi python -m pytest -q tests/test_blood_pipeline.py`. That suite uses the Python adapters from `24efc1efbc08eb3929cd4118ae0ad53027cf16dd` with the current Blood libraries. The CPU suite runs both references in separate processes. A fresh checkout needs both commits in local Git history to run it.

The optional full Python reference needs the model packages and [additional historical dependencies](../tests/requirements-reference.txt), including FastAPI. Keep those in a separate reference environment. For instance, run `bash tests/with-reference.sh /path/to/reference/bin/python -m pytest -q tests/test_gdrive_upload.py` to check the old uploader against its fake Drive transport. The native application and the CPU allowlist do not need that environment.

The [test selection](../tests/cpu.sh) excludes one constructor integration test that imports the full ML server. Use the full development environment and the reference runner for additional historical tests. Stop the local vLLM reader first because a lifecycle test can stop it. The SAM 2 streaming precomputation test has a known failure in the full suite.

## Launcher checks on Windows

For changes to the hardware table or launcher UI, run these commands in
PowerShell from the repository root with Python 3.12 installed. The tests
simulate the scorer host and use a temporary checkout. They need no GPU,
Docker, administrator privileges or symlinks.

```powershell
py -3.12 -m venv .venv-ci
.\.venv-ci\Scripts\python.exe -m pip install pytest==8.4.2 python-dotenv==1.2.2 playwright==1.57.0
.\.venv-ci\Scripts\python.exe -m playwright install --only-shell chromium
.\.venv-ci\Scripts\python.exe -m pytest -q --noconftest tests/test_launcher_tools.py tests/test_launcher_browser.py
.\.venv-ci\Scripts\python.exe -m benchmarks --check
```

`--noconftest` leaves out the shared image fixtures that import OpenCV and
NumPy. The full CPU suite above still runs on Linux.

## Server startup

The native `./parallax install` includes pytest. For an older or manually created
environment missing pytest, run `uv pip install --python .venv/bin/python pytest==8.4.2`.
Then run the startup check with the full dependencies.

```bash
.venv/bin/python -m pytest tests/test_app_startup.py
```

On a fresh A40 and A100, the first frame export and tracking workers could race while importing Torchvision, causing a fallback to Kalman. This test starts a clean interpreter and checks that Torchvision operators are available before any job begins.

## Checks that need hardware

The [development guide](development.md) walks through a real match and a scored comparison.

1. Run `./parallax doctor --models` with the chosen runtime. It exercises accelerator arithmetic, torchvision, SAM 3, the bumper detector, PARSeq and the local judge when selected.
2. Use [the preset benchmark](../benchmarks/README.md) to compare one camera across machines. Check peak memory and the individual timings.
3. Process a representative match and inspect the replay for tracking fallback, camera alignment, team labels and missing output. For changes that could affect accuracy, repeat the [ground-truth comparison](pipeline.md#how-its-tested) with the same settings and roster. CPU tests cannot establish accuracy, GPU performance or reliable concurrency.

For Docker parity use the same machine, video, calibrated event, model weights and reader. Run one runtime at a time. Compare the status endpoint, replay and labels as well as elapsed time. Keep test data separate from production event results.

## RTX 3090 deployment comparison

On December 18, 2026, we tested the native and x86-64 Docker runtimes on one RTX 3090 with isolated checkouts, matching weights and cached models. Both passed SAM 3, PARSeq and local Gemma inference. Docker used the [host driver configuration](../deploy/docker/README.md#gpu-access) selected by the launcher on a machine without the NVIDIA Container Toolkit. Both servers reported ready and exposed identical OpenAPI schemas with 90 paths.

For the replay test we used seconds 11–17 of `2026cur_qm8` at Speed, with three calibrated camera views, local Gemma and the announcer disabled. The clip lacked the full match countdown, so the timer used its fallback range. Both deployments processed 15 samples per view, covering the final three seconds. Both runs produced identical replay frame data, including 24 robot observations, and the same five events. Both rendered all 15 HUD frames with zero decode mismatches. The encoded videos differed slightly (FFmpeg SSIM 0.9965). Raw digit probabilities and stage timings varied.

With serial analysis, repeat jobs took 72.2 seconds native and 69.7 seconds in Docker. A separate repeat after enabling automatic parallel analysis used two analysis workers in both runtimes. It took 79.4 seconds native and 76.2 seconds in Docker, with matching frames and events again, zero reader errors and the same video similarity. Startup and caching affect these short runs. For a more repeatable timing comparison, the [three-run tracking medians](../benchmarks/RESULTS.md) differed by less than 0.13% on each preset. This evidence covers a short replay and isolated tracking. A full match, sustained concurrency, ARM64 Docker inference and pulling a published image remain separate checks.

## AMD and ARM64

On December 18, 2026, a Vast.ai Linux ARM64 host identifying as NVIDIA GB10 completed all nine [native tracking trials](../benchmarks/results/2026-12-18-gb10-native.json) on PyTorch 2.10 with CUDA 13.0. It reported shared memory and 20 CPUs. We verified the GPU and architecture. The machine's chassis, full matches, local Gemma and ARM64 Docker remain unverified.

### AMD Instinct MI350X

On December 18, 2026, RunPod supplied a gfx950 GPU with 288 GiB of memory, an AMD EPYC 9755 host and a 28-CPU quota. We verified the target with PyTorch and the card model with Linux sysfs. PyTorch's display name was only `AMD Radeon Graphics`.

**Docker deployment.** RunPod pulled the [ROCm image](../deploy/docker/Dockerfile.rocm) built locally. We verified every layer and the image configuration against the local build. RunPod supplied the devices and started SSH for the test. We copied the checkout and verified the model hashes, then ran the service as UID 1000 with access to the render and KFD devices. Setting the CPU thread budget before importing PyTorch fixed a separate oversubscription problem in the diagnostic. The image passed GPU arithmetic, torchvision NMS, SAM 3, bumper detection and PARSeq. The ROCm service command served both `/` and `/api/status` with HTTP 200. We used a placeholder reader token for startup and made no hosted reads. RunPod ran the image directly. The local Compose device check used a Ryzen 7600X integrated GPU, whose gfx1036 target is absent from the pinned wheel. It now fails with a clear diagnostic before attempting GPU arithmetic.

**Tracking stall.** Both the native provider environment and the Docker image stalled in SAM 3 propagation. In Docker, PyTorch 2.10.0 with ROCm 7.1 completed Speed, then stopped at 166/200 frames in Balanced. The GPU stayed busy with about 8.3 GiB in use. Repeating the experiment with [PyTorch 2.13](https://pytorch.org/get-started/previous-versions/) stalled at 166/200 on ROCm 7.1 and 82/100 on ROCm 7.2. Earlier changes to attention and SDMA had also failed to produce a complete run.

The asynchronous trace stopped at a score read. [Serializing kernel launches](https://rocm.docs.amd.com/projects/HIP/en/docs-7.1.1/reference/env_variables.html) with `AMD_SERIALIZE_KERNEL=3` located the stall in [SAM 3's local propagation kernel](https://github.com/facebookresearch/sam3/blob/8e451d5eb43c817b64ae7577fb7b9ae223db88a9/sam3/perflib/triton/connected_components.py#L444) during mask cleanup. The [gfx950 workaround](../web/field/sam3_rocm.py) labels binary masks with OpenCV on the CPU using eight-neighbor connectivity. It returns the labels and component areas to the original GPU. Other architectures and the optional `cc_torch` backend keep their existing behavior.

**Isolated reproduction.** We saved the 406 mask batches from a 200-frame Balanced run and replayed them directly through the component function without loading the tracker. The original kernel completed one pass and hung at batch 93 of the second pass. The trace again pointed to `_local_prop_kernel`. This isolates the failing operation, though the underlying compiler or hardware cause remains unknown. The OpenCV path completed all three passes. We checked every batch on the first pass against eight-connected SciPy component areas and found no pixel differences. All 21 tests in `tests/test_sam3_rocm.py` and `tests/test_rocm_attention.py` passed on the GPU host.

**Results.** The [Docker preset report](../benchmarks/results/2026-12-18-mi350-docker.json) uses the first complete run with the fix and the pinned dependencies. The two fresh processes kept all three targets in every one of 3,600 timed frames. The [native retest](../benchmarks/results/2026-12-18-mi350-native-fixed.json) used the launcher's install steps in a clean virtual environment on a separate RunPod Ubuntu 24.04 pod with the same GPU type, driver and CPU quota. It passed all nine trials. Native and the first Docker medians differed by at most 1.1%. Both suggested 16 frame loaders and serial HUD drawing for one camera and one job.

| MI350X test | Speed | Balanced | Detail |
|---|---:|---:|---:|
| Docker, first run | 10.762 s | 21.508 s | 32.520 s |
| Docker, repeat | 10.808 s | 21.890 s | 32.352 s |
| Native | 10.875 s | 21.600 s | 32.362 s |
| Native with `ROCM_TRITON_SDPA=1` | 7.702 s | 15.466 s | 23.303 s |

Each cell gives the median of three trials of the same 20-second synthetic clip. The last row enables the existing [Triton attention optimization](../web/rocm_attention.py) while retaining CPU mask cleanup. It cut native tracking time by 28–29%. It remains opt-in on gfx950.

Two longer Balanced trials kept all three targets for 1,600 frames across eight 200-frame chunks. The 160-second clip took 171.998 seconds in Docker with default attention and 125.289 seconds in the native environment with Triton attention. Peak PyTorch allocations were 6,166 and 6,168 MiB respectively. These trials changed both runtime and attention settings. Use the short trials above to compare one change at a time.

The benchmark excludes video decoding, event calibration, team identification and match analysis. Start with one camera worker and one job. Run the [model check](../deploy/docker/README.md#amd-rocm) and validate a real match before using this configuration at an event.
