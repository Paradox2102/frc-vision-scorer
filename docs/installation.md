# Installing Parallax

Use this guide on the computer that will process video. For a rental managed from your laptop, follow the [cloud guide](scouting.md#running-in-the-cloud) instead.

1. Check the [compatibility chart](../README.md#compatibility-chart) and [storage requirements](../README.md#minimum-specs).
2. [Clone the repository](#get-the-code) and request [model access](#choose-the-reader-and-set-the-keys).
3. Pick a row below. The launcher runs the same installation recipes as the CLI. The manual sections are for teams maintaining their own Python environments.

| System | Launcher setup | Manual setup |
|---|---|---|
| NVIDIA Linux x86-64 | [System tools](#native-installs), then Native and Auto | [CUDA 12.8](#nvidia-linux) |
| Linux ARM64 DGX Spark | [Spark setup](../launcher/README.md#native-or-docker) | [Docker](../deploy/docker/README.md) |
| Linux NVIDIA with Docker | [GPU access and cache](../deploy/docker/README.md), then Docker | [Compose](../deploy/docker/README.md#first-run) |
| AMD Linux | [System tools](#native-installs), then Native or [Docker](../deploy/docker/README.md#amd-rocm) and hosted Jev | [ROCm](#amd-gpus-rocm) |
| Apple Silicon | [Homebrew packages](#native-installs), then Native and hosted Jev | [Metal](#apple-silicon-macs) |
| SSH and headless Linux | [Forward both ports](../launcher/README.md#ssh-and-headless-machines) | Use the CLI below |

## CLI setup

After installing system tools and cloning, run these commands in the checkout. Replace `native` with `docker` on a Docker host. Add `--reader hosted` to setup for AMD or Apple Silicon. Skip the hosted token prompt for local NVIDIA.

```bash
./parallax setup --profile auto --runtime native --mode balanced --keys
./parallax install --dry-run
./parallax install
./parallax doctor --models
./parallax start
```

Open [localhost:8004](http://localhost:8004) and [check the first match](../README.md#check-the-first-match). Stop the foreground server with Ctrl+C. For a graphical setup, follow the [launcher guide](../launcher/README.md). For a pinned version, follow [Releases](releases.md).

### What the current pipeline needs

| Stage | Default | Where it comes from |
|---|---|---|
| Event schedule, rosters and video links | The Blue Alliance | A TBA read key and network access |
| Detection and identity tracking | det_v5 detectors, S4 robot embedder, S1 digits | Git LFS |
| Optional masks | SAM 3 | Gated Hugging Face download or local checkpoint |
| Live bumper reads and lineup matching | Local Gemma 4 E4B FRC Judge on NVIDIA | Gemma base model from Hugging Face and our v3 adapter from Git LFS |
| Post-match digit reads | PARSeq (S1) and the bumper detector | Git LFS, including when you choose hosted Jev |
| Announcer notes, when audio and a roster are available | Whisper and the local Gemma judge | Additional model download. Set `ANNOUNCER=0` to skip. Hosted Jev skips this stage. |

**You do not need vLLM, Qwen or a Jev subscription for the default NVIDIA
setup.** The local judge uses a separate Python environment. Docker and
the cloud bootstrap install it for you. The native NVIDIA instructions
install it alongside the tracker. Internet access is still needed for TBA,
videos and first-use downloads.

### Get the code

Install Git and Git LFS on the machine where you clone the project. On
Ubuntu or Debian use `sudo apt install git git-lfs`. On macOS use
`brew install git git-lfs`. Then run the following in a terminal.

```bash
git lfs install
git clone https://github.com/Paradox2102/frc-vision-scorer.git
cd frc-vision-scorer
git lfs pull
cp -n .env.example .env
```

Run the remaining commands from this directory. If the detector or reader
weights listed under [Model Weights](#model-weights) are a few hundred bytes,
they are LFS pointers. Run `git lfs pull` before starting a job.

### Desktop launcher

After cloning, install `uv` and run `./parallax` from the project root.
On a desktop, use `./parallax install-desktop` for an optional shortcut.
[Over SSH or on headless Linux](../launcher/README.md#ssh-and-headless-machines),
`./parallax` opens a local web server and prints a private browser link
and SSH tunnel instructions. The launcher defaults to port 8003 and the
scorer to 8004.

Choose the hardware profile and [launch method](../launcher/README.md#native-or-docker)
independently. Native is the default. NVIDIA Linux hosts, including DGX Spark, and AMD ROCm Linux x86-64 hosts
can also use Docker. Install the [native system tools](#native-installs) or
[prepare Docker](../deploy/docker/README.md) for your chosen method.
The launcher installs dependencies, checks GPU access and shares preferences
with the CLI. Select **Launch Parallax**, then **Open Parallax**. Hosted Jev
requires explicit selection. See the [launcher guide](../launcher/README.md) for
setup, profiles and credential storage.

Before launching, select **Compare hardware benchmarks** to see measurements from different GPUs. The times above it cover a short, single-camera tracking test. Use the [real footage trials](../benchmarks/CONCURRENCY.md) to plan parallel processing. [Automatic updates](../launcher/README.md#updates-and-support) are optional for each checkout.

**Camera limit**, **Parallel jobs** and **Parallel analysis** each show their
[automatic recommendation](../launcher/README.md#parallel-processing). The 48 GB
and 80 GB NVIDIA profiles can overlap two matches on hosts with enough CPU
and memory. Use `./parallax config` to inspect the resolved settings or
`./parallax setup --jobs 1 --parallel-analysis on` to save an override.

Preview dependencies with `./parallax install --dry-run`. After installation,
use `./parallax doctor --models` to [test local inference](../launcher/README.md#installation-and-diagnostics).
Run `./parallax benchmark` on an idle system to compare frame loading and HUD
drawing settings. [Apply tuning](../launcher/README.md#benchmark-and-tuning)
in the launcher or run `./parallax benchmark --apply` to save the result.

### Choose the reader and set the keys

The launcher saves keys under **Credentials**. If you use manual setup or direct Compose, edit `.env` in the repository root instead. Keep both private.

1. Set `TBA_API_KEY` to a [TBA read key](https://www.thebluealliance.com/account).
2. For optional replay masks or SAM tracking, request access to [facebook/sam3](https://huggingface.co/facebook/sam3).
   Once approved, set `HF_TOKEN` to a [read token](https://huggingface.co/settings/tokens)
   from that account. If you already have `sam3.pt`, you can set
   `SAM3_CHECKPOINT` to its readable path instead.
3. Choose **one** judge configuration below.

**Local Gemma on NVIDIA.** Request [Gemma 4 E4B access](https://huggingface.co/google/gemma-4-E4B-it) with the same account. Leave both `JEV_URL` and `JEV_TYPESAFE_API_TOKEN`
commented out. The app starts the judge on demand at
`http://127.0.0.1:8105/v1/systemone`. Leave `JUDGE_PHASE_EXCLUSIVE=1`
on 24 GB GPUs so tracking, Gemma and optional SAM 3 overlays can share the GPU.

**Hosted TypeSafe Jev.** Use this option for the Mac setup and for judge
calls on AMD. It is also available on NVIDIA. Uncomment both lines in
`.env`, leave the first value empty and supply your own token. Hosted
calls send image crops to TypeSafe and may incur charges.

```dotenv
JEV_URL=
JEV_TYPESAFE_API_TOKEN=your-token
```

Both judges use the same `TEAM_READER=jev` client. **Unset** `JEV_URL` selects
local Gemma. **Empty** `JEV_URL=` selects hosted Jev. The app does not switch
to the paid service if the local model fails. Restart after changing `.env`.

### Native installs

Install the tools for your OS. Launcher users can then return to [CLI setup](#cli-setup) or [Desktop launcher](#desktop-launcher). For a manual installation run **one** GPU recipe and
[finish the installation](#finish-the-native-install). The root `pyproject.toml`
covers the launcher. Use the hardware recipe for the inference environment.
The [pinned SAM revisions](../deploy/runpod/requirements-runpod-git.txt) are shared across recipes.

**Ubuntu or Debian** (NVIDIA or AMD)

```bash
sudo apt install ffmpeg tesseract-ocr tesseract-ocr-eng libgl1 libglib2.0-0 curl unzip
curl -LsSf https://astral.sh/uv/install.sh | sh
curl -fsSL https://deno.land/install.sh | sh
export PATH="$HOME/.local/bin:$HOME/.deno/bin:$PATH"
```

**macOS** (Apple Silicon)

```bash
brew install ffmpeg tesseract deno uv
```

#### NVIDIA on WSL 2

On Ubuntu 24.04 under WSL 2, an RTX 4090 passed the CUDA, detector,
PARSeq and local Gemma checks. The [test run](https://github.com/Paradox2102/frc-vision-scorer/issues/17#issuecomment-8203129816)
stopped at the SAM 3 download. It did not verify tracking, a full match
or native Windows Python.

In PowerShell, run `wsl -l -v` and check that your Ubuntu distribution
shows version 2. [Clone the repository](#get-the-code) under your Linux
home directory and install the Ubuntu tools above. Run the remaining
commands in Ubuntu from the checkout.

The launcher looks for `nvidia-smi` on `PATH`. If the shell cannot find
it but `/usr/lib/wsl/lib/nvidia-smi` works, run these commands in the shell
you use to launch Parallax.

```bash
export PATH="/usr/lib/wsl/lib:$PATH"
nvidia-smi
./parallax config
```

Follow [CLI setup](#cli-setup) with the local Gemma reader. Check that
`./parallax install --dry-run` selects the native runtime and CUDA before
installing. For the [single-camera benchmark](../benchmarks/README.md#measure-your-machine),
check the SAM 3 result in `./parallax doctor --models`. With the default
tracker, the overall check can pass even when SAM 3 is unavailable.

#### NVIDIA Linux

For DGX Spark, use the [native ARM64 launcher instructions](../launcher/README.md#native-or-docker).
The following manual commands target x86_64 Linux with a CUDA 12.8 compatible driver.
Check that `nvidia-smi` lists the GPU.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
  --override deploy/runpod/requirements-runpod-overrides.txt \
  -r deploy/runpod/requirements-runpod.txt
```

For **local Gemma**, also run the next block. The judge requires a newer
Transformers version than the app. Skip this block if you chose hosted Jev.

```bash
uv venv --python 3.12 .venv-gemma4
uv pip install --python .venv-gemma4/bin/python --index-strategy unsafe-best-match \
  -r deploy/runpod/requirements-gemma-judge.txt
```

Continue to [finish the native install](#finish-the-native-install).

#### AMD GPUs (ROCm)

Use Linux x86_64 with ROCm 7.1. Check that `rocminfo` sees the card.
On systems with several AMD GPUs, select a device supported by the PyTorch
wheel before opening the launcher, for example `export ROCR_VISIBLE_DEVICES=1`
for the second device. The diagnostic checks the GPU target before allocating
tensors. On Instinct gfx950, [SAM 3 mask cleanup](testing.md#amd-instinct-mi350x)
automatically runs on the CPU while tracking inference stays on the GPU.

The command below switches the PyTorch index and both GPU wheel pins
to ROCm in a temporary copy. Keep the NVIDIA judge environment out of
this install and [configure hosted Jev](#choose-the-reader-and-set-the-keys).

```bash
uv venv --python 3.12 .venv
sed 's/cu128/rocm7.1/g' deploy/runpod/requirements-runpod.txt > .venv/requirements-rocm.txt
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
  --override deploy/runpod/requirements-runpod-overrides.txt \
  -r .venv/requirements-rocm.txt
```

Continue to [finish the native install](#finish-the-native-install).

<details>
<summary>RX 7900 XTX benchmark and automatic ROCm optimizations</summary>

Three things in the app make RDNA3 cards fast enough, all automatic on ROCm:

- `PYTORCH_MIOPEN_SUGGEST_NHWC=0` (top of `web/app.py`). SAM 3's features reach
  its convolutions in channels-last layout, and MIOpen has only its slow
  reference kernels for bf16 channels-last on RDNA3: a 3x3 conv at 288x288 took
  641 ms instead of 3.9 ms.
- A Triton flash-attention kernel (`web/rocm_attention.py`) replaces PyTorch's
  SDPA on gfx11 GPUs. PyTorch's ROCm kernels reach about 12 TFLOPS at SAM 3's
  head_dim 256; this one about 40. `ROCM_TRITON_SDPA=0` turns it off.
- SAM 3's memory attention projects its 64-d memory values to 256-d before
  attention. Since attention weights sum to 1, the same projection can be
  applied after it, so half of the attention work runs at 64-d instead of 256-d
  (same result up to bf16 rounding; 1.9x faster on that kernel).
  `ROCM_SAM3_DEFER_V=0` turns it off.

Measured on an RX 7900 XTX (Ryzen 7 9800X3D, 2026cur qm8, Jev reads off):

| | SAM 3 tracking | Full match |
|---|---|---|
| Stock PyTorch on ROCm | about 2.5 s/frame | about 60 min (estimated: run stopped at 50%) |
| + `PYTORCH_MIOPEN_SUGGEST_NHWC=0` | 0.37-0.48 s/frame | 35 min |
| + Triton attention | 0.22-0.28 s/frame | 24 min |
| + value projection after attention | 0.21-0.23 s/frame | 22 min |

</details>

#### Apple Silicon Macs

Use macOS 14 or later and [configure hosted Jev](#choose-the-reader-and-set-the-keys).
The app picks Metal (MPS) automatically. Use base SAM 3 and keep
`SAM3_MULTIPLEX`, `SAM3_COMPILE`, `SAM3_PARALLEL_VIEWS` and
`SAM3_VIEW_PROCESSES` off. The local Gemma and vLLM launchers require CUDA.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
  --override deploy/runpod/requirements-runpod-overrides.txt \
  --override deploy/mac/requirements-mac-overrides.txt \
  -r deploy/runpod/requirements-runpod.txt
```

On the M5 Pro, matches took 38–63 minutes. Curie QM8 at 10 fps took 63
minutes with 85% coverage and 0.30 m median position error. Keep the pinned
SAM 3 revision. [The Mac adapter](../web/field/sam3_mps.py) adjusts that
revision in memory at import time and leaves installed files unchanged.

#### Finish the native install

All three native recipes finish here. Restore the pinned headless OpenCV
build, then install the two Meta packages without replacing your GPU wheels.

```bash
uv pip uninstall --python .venv/bin/python opencv-python
uv pip install --python .venv/bin/python --reinstall --no-deps \
  "$(grep '^opencv-python-headless==' deploy/runpod/requirements-runpod.txt)"
SAM2_BUILD_CUDA=0 uv pip install --python .venv/bin/python --no-deps --no-build-isolation \
  -r deploy/runpod/requirements-runpod-git.txt
.venv/bin/python -c 'from web.device import best_device; print(best_device())'
```

Expect `cuda` for NVIDIA **or ROCm**, and `mps` for Apple Silicon. If you see
`cpu`, check the driver and the selected PyTorch wheels before starting a match.
On NVIDIA you can also run `.venv/bin/python -m deploy.docker.check` to load
the models and check inference. Continue to [Start and stop](scouting.md#start-and-stop).

## Model Weights

Every model we trained ships in the repo through Git LFS. A default clone gets the active weights, and older and ablation
models stay as small pointer files until you run `git lfs pull -I "*" -X ""`. The ones in use are also on Hugging Face
under [TeamParadox](https://huggingface.co/TeamParadox), with model cards. Third-party models download themselves on first
use.

| Model | Path | Hugging Face |
|---|---|---|
| Unified detector det_v5, main view (default) | `runs/train/det_v5_yolo26l_1280/weights/best.pt` | [parallax-det-v5](https://huggingface.co/TeamParadox/parallax-det-v5) |
| Unified detector det_v5, corner views (default) | `runs/train/det_v5_rtdetrl_1024/weights/best.pt` | [parallax-det-v5](https://huggingface.co/TeamParadox/parallax-det-v5) |
| Unified detector det_v4 (fallback) | `runs/train/det_v4_yolo26l_synth/weights/best.pt`, `runs/train/det_v4_rtdetrl_1024/weights/best.pt` | [parallax-det-v4](https://huggingface.co/TeamParadox/parallax-det-v4) |
| Field model, 2026cur (robots, fuel, hub openings; two-model fallback) | `runs/train/hub_zone_yolo26s_2026cur_v2/weights/best.pt` | [parallax-field-detector](https://huggingface.co/TeamParadox/parallax-field-detector) |
| Field model, original (fallback) | `runs/train/hub_zone_yolo26s/weights/best.pt` | |
| Bumper detector (with equipment hard negatives) | `runs/train/frc_bumpers_equipment_hardneg/weights/best.pt` | [parallax-bumper-detector](https://huggingface.co/TeamParadox/parallax-bumper-detector) |
| Bumper detector, 2026cur (used by the digit reader) | `runs/train/frc_bumpers_2026cur_v3/weights/best.pt` | [parallax-bumper-detector](https://huggingface.co/TeamParadox/parallax-bumper-detector) |
| Bumper detector, original (fallback) | `runs/train/frc_bumpers/weights/best.pt` | |
| Our digit reader | `data/teacher/models/s1_digits.pt` | [parallax-team-number-reader](https://huggingface.co/TeamParadox/parallax-team-number-reader) |
| Our robot embedder (DINOv3 derivative, [DINOv3 License](hf/DINOV3_LICENSE.md)) | `data/teacher/models/s4_embedder.pt` | [parallax-robot-embedder](https://huggingface.co/TeamParadox/parallax-robot-embedder) |
| FRC Judge (Gemma 4 E4B LoRA) | `data/teacher/models/frc_judge_e4b_v3.tar` | [parallax-frc-judge-gemma4-e4b](https://huggingface.co/TeamParadox/parallax-frc-judge-gemma4-e4b) |
| Field keypoints (auto-calibration) | `data/teacher/models/field_keypoints_2026.pt` | [parallax-field-keypoints-2026](https://huggingface.co/TeamParadox/parallax-field-keypoints-2026) |
| Fuel piece detector | `models/fuel_yolo26s.pt` | [parallax-fuel-detector](https://huggingface.co/TeamParadox/parallax-fuel-detector) |
| Fuel launch detector | `models/fuel_launch_net.pt` | [parallax-fuel-launch](https://huggingface.co/TeamParadox/parallax-fuel-launch) |
| Person detector (downloaded) | `yolo26n.pt`, from Ultralytics | |
| SAM 3 (downloaded) | `config.json` and `sam3.pt` from gated [`facebook/sam3`](https://huggingface.co/facebook/sam3), or a local `SAM3_CHECKPOINT` | |
| DINOv3 (optional alternative to S4) | Hugging Face `timm/vit_small_patch16_dinov3.lvd1689m` | |
| Gemma 4 E4B, base of the FRC Judge (downloaded) | Hugging Face [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) | |
| Whisper (announcer notes only) | [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) | |

The training sets are on Hugging Face too, in YOLO format:
[det_v5](https://huggingface.co/datasets/TeamParadox/parallax-det-v5) (det_v4's set is a subset),
[bumper detector](https://huggingface.co/datasets/TeamParadox/parallax-bumper-detector) and
[field detector](https://huggingface.co/datasets/TeamParadox/parallax-field-detector). Frames rendered from team 3128's
simulator are left out, so the fuel detector and field keypoint sets are not published.
`scripts/hf_publish.py` publishes the models and the dataset; the model cards are in `docs/hf/`.
