# Parallax in Docker on Linux

Choose the runtime for your GPU. Docker supports [NVIDIA x86-64 and DGX Spark](#gpu-access) and has an experimental [AMD ROCm path](#amd-rocm). For a native setup, see
the [launcher guide](../../launcher/README.md#native-or-docker).

Run these commands on the GPU host from the [cloned repository](../../README.md#get-the-code).
Use a dedicated checkout because the container can read and write that directory,
including its `.env`, database and match videos. The direct Compose commands below require no host Python installation.
The [SSH launcher](../../launcher/README.md#ssh-and-headless-machines) also supports Docker.
Choose Docker in the UI or run `./parallax setup --runtime docker`.

Build the image from this checkout for the Blood scorer. Its entrypoint
fetches the locked Blood packages on the first start and compiles the server
and judge against the image's OpenCV and FFmpeg. Cached executables live
under `$PARALLAX_HOME/.cache/parallax/blood` and rebuild when the source
changes. To share weights from another checkout, set `PARALLAX_MODEL_ROOT`
to its absolute host path before running Compose. This mounts the whole
directory read-only at `/workspace/parallax-models`. Use a trusted model
directory. Database, transcripts and replay writes stay in the active checkout.

The NVIDIA image uses [NVIDIA PyTorch 25.12](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-25-12.html)
with CUDA 13.1 and the host's native architecture. It keeps NVIDIA's torch,
torchvision and Triton builds. Allow space for a large image (about 22 GB
on x86_64), the Gemma base model (about 15 GB), SAM 3 and videos. The earlier Python x86_64 image passed
[model checks and a short replay comparison](../../docs/testing.md#rtx-3090-deployment-comparison) on an RTX 3090.
The [native GB10 measurements](../../benchmarks/RESULTS.md) cover tracking on ARM64. Both Blood images still need a GPU test.

## First run

Use Docker Compose 2.30 or later. Check [NVIDIA](#gpu-access) or [AMD](#amd-rocm) device access before starting. The launcher chooses a GPU configuration when running the container. Direct Compose users should select the appropriate setting below.

```bash
git lfs pull
cp -n .env.example .env
mkdir -p "$HOME/.cache/parallax"
printf 'PARALLAX_UID=%s\nPARALLAX_GID=%s\n' "$(id -u)" "$(id -g)"
```

If either ID differs from 1000, put the two printed lines in `.env` so
the container writes files as your account. Fill in these keys in `.env`.

- `TBA_API_KEY` loads event information from The Blue Alliance.
- `HF_TOKEN` downloads SAM 3. Request [model access](https://huggingface.co/facebook/sam3)
  and [Gemma access](https://huggingface.co/google/gemma-4-E4B-it) for the default NVIDIA judge. Use a [read token](https://huggingface.co/settings/tokens) from the approved account.

```bash
# For a local build, leave PARALLAX_IMAGE unset.
docker compose build
docker compose run --rm parallax bash deploy/docker/native.sh launcher __doctor CUDA "$(uname -m)" docker models local
docker compose up
```

When using hosted Jev, replace the final `local` argument with `hosted`.
The check tests CUDA or ROCm and torchvision, checks for missing Git LFS weights,
tracks two synthetic frames with SAM 3 and runs the readers on synthetic
images. It downloads the SAM 3 and Gemma weights on first use. Look for
`pass` results for SAM 3, PARSeq and, when selected, local Gemma.
It makes no TBA or hosted Jev calls. Use `./parallax doctor --runtime docker --models --json`
for a structured [launcher report](../../launcher/README.md#installation-and-diagnostics).

Open [Parallax](http://localhost:8004) on the GPU host. For a remote host,
run `ssh -N -L 8004:localhost:8004 user@gpu-host` from your computer and
open the same URL there. The port is bound to loopback. Stop with
`docker compose down`. The checkout holds the database and results, and
`~/.cache/parallax` holds the container's home directory across rebuilds.

## GPU access

With the NVIDIA Container Toolkit configured, Compose uses `gpus: all`. Verify it with `docker run --rm --gpus all nvcr.io/nvidia/pytorch:25.12-py3 nvidia-smi`. If Docker says it cannot select a device driver with GPU capabilities, check which of these paths applies.

- On a local single-GPU x86-64 Linux machine with the Debian or Ubuntu driver layout and no NVIDIA runtime, the launcher can select **host** automatically. It passes GPU 0, the NVIDIA control and UVM devices, `nvidia-smi` and three read-only driver libraries through [the Compose GPU configuration](gpu.yaml). No privileged container or Docker daemon changes are required.
- For direct Compose commands on that host, put `PARALLAX_GPU_ACCESS=host` in the checkout's `.env` or run `export PARALLAX_GPU_ACCESS=host` before the commands. Verify with `docker compose run --rm parallax nvidia-smi` and the full model check. Use `PARALLAX_GPU_ACCESS=toolkit` to force the standard path.
- On Spark, multi-GPU machines, remote Docker daemons and systems without those driver files, configure the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). An incompatible CUDA driver still needs a driver update.

## AMD ROCm

Use a supported x86-64 Linux host with a working AMD kernel driver. The [ROCm container guide](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/how-to/docker.html) explains GPU device access. The launcher automatically chooses the ROCm recipe when it detects AMD. A CUDA driver error on an NVIDIA machine still needs the [NVIDIA setup](#gpu-access).

The AMD image uses the [same ROCm 7.1 wheels](Dockerfile.rocm) as native. It has its own tag, exposes `/dev/kfd` and `/dev/dri`, and has no CUDA or local Gemma dependency. It needs about 16 GB for the image, plus weights and build space. For direct Compose commands, run the following before the first-run build. Choose your GPU's render node if several are present.

```bash
ls -l /dev/kfd /dev/dri/renderD*
export PARALLAX_GPU_ACCESS=rocm
export PARALLAX_RENDER_GID="$(stat -c %g /dev/dri/renderD128)"
export PARALLAX_KFD_GID="$(stat -c %g /dev/kfd)"
if [ "$PARALLAX_RENDER_GID" != "$PARALLAX_KFD_GID" ]; then
  export PARALLAX_GPU_ACCESS=rocm-kfd
fi
docker compose config --quiet
docker compose build parallax
docker compose run --rm parallax bash deploy/docker/native.sh launcher __doctor ROCm x86_64 docker models hosted
```

Keep these variables in the shell or put their resolved values in `.env`. The launcher reads the numeric groups of the first render node and `/dev/kfd` unless you override them. If GPU detection fails, check access to both device nodes and the host driver. See [AMD setup](../../docs/installation.md#amd-gpus-rocm) for native installation and acceleration details.

If the check reports a missing ROCm target, the container can see the GPU but PyTorch lacks kernels for it. On a machine with both integrated and discrete AMD graphics, export `ROCR_VISIBLE_DEVICES` with the supported GPU's index and use the render group for that GPU. Compose forwards the selection to the ROCm service. On [Instinct MI350X](../../docs/testing.md#amd-instinct-mi350x), SAM 3 uses OpenCV on the CPU to label mask components automatically.

The check can exercise tracking and PARSeq without sending any crops. For live bumper and lineup reads, explicitly select **Hosted Jev** in the launcher or configure [both hosted reader settings](#team-numbers) before `docker compose up`. An unconfigured ROCm server exits with setup instructions before it tries to start local Gemma. Hosted reads can incur charges. Announcer processing is disabled on this path.

## Published images and model cache

Once a [release](../../docs/releases.md) with Blood support is published, set `PARALLAX_IMAGE=ghcr.io/paradox2102/frc-vision-scorer:2026.1.0.0` for NVIDIA or `PARALLAX_ROCM_IMAGE=ghcr.io/paradox2102/frc-vision-scorer:2026.1.0.0-rocm` for AMD in `.env`, using the exact checkout version. Run `docker compose pull parallax` in place of the build step. Use `docker compose up --no-build` to require the pulled image. The launcher also pulls that image when you choose **Pull image**.

Set `PARALLAX_HOME` to a writable absolute path to move the container's home from `~/.cache/parallax`. Hugging Face caches are under `.cache/huggingface` within it. Keep complete cache directories together because some snapshots link to shared blobs. Avoid mounting your whole home directory.

## Team numbers

On NVIDIA, the local Gemma 4 E4B FRC Judge handles live bumper reads and
lineup matching. PARSeq reads digits in short windows after the match.
The image runs Gemma in its own Python environment in bf16. The app starts
it on demand after SAM tracking. No Jev token or vLLM server is required.
Qwen is an optional live reader that needs a separate vLLM setup.

To opt into hosted TypeSafe Jev, set both lines below in `.env` and recreate
the container with `docker compose up --force-recreate`. This sends crops
to TypeSafe and may incur charges. The check skips Gemma in this mode.

```dotenv
JEV_URL=
JEV_TYPESAFE_API_TOKEN=your-token
```

On NVIDIA, remove both lines to return to local Gemma. Both modes use the same
`TEAM_READER=jev` client. An unset URL selects Gemma and an explicitly
empty URL selects hosted Jev.

## If tracking falls back to Kalman

The default SAM 3 loader fetches `config.json` and `sam3.pt` from
`facebook/sam3`. These files are separate from Parallax's Git LFS models.
An empty container cache and a failed Hub request can produce the same
message for several reasons. Run the check above and look for the filename.

- For access errors, verify the account has been approved and its token can
  read the gated repository. Restart the container after editing `.env`.
- For a cache miss, check the container's network, proxy, certificates,
  `HF_HUB_OFFLINE` and write access to `HF_HOME`. A host login or cache is
  only available inside Docker if you pass it through.
- If you already have the weights, copy `sam3.pt` to `~/.cache/parallax/sam3.pt`
  on the host and set `SAM3_CHECKPOINT=/home/parallax/sam3.pt` in `.env`.
  This skips both Hub requests for SAM 3. Other downloads and hosted
  services still need network access.
- The optional `SAM3_MULTIPLEX=1` tracker uses `facebook/sam3.1` and
  `sam3.1_multiplex.pt`. Use a checkpoint matching the selected tracker.

For an existing custom Docker image, pass `HF_TOKEN` at **runtime**, set
`HF_HOME=/cache/huggingface`, and mount a writable volume at that path for
both the check and the app. Keep credentials out of Dockerfiles and image layers.
