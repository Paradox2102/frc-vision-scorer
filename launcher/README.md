# Parallax Launcher

The desktop window, local browser and CLI share one profile resolver and one set of preferences per user. You can switch between them without copying a configuration file. The launcher works from a checkout of the repository. Keep that directory in place after creating a desktop shortcut.

## First run

1. [Clone with Git LFS](../README.md#get-the-code) and [build the native launcher](../docs/blood-native.md#build). Install `uv` to create Python environments for the models.
2. From the checkout, run `./parallax`. On a desktop this opens the launcher window. [Over SSH or on headless Linux](#ssh-and-headless-machines) it prints a private browser link and port forwarding instructions.
3. Check **Hardware profile** and choose a separate [**Launch method**](#native-or-docker). Save your preferences to share them with the CLI.
4. Under **Credentials**, add a [TBA read key](https://www.thebluealliance.com/account) and [Hugging Face token](https://huggingface.co/settings/tokens). For optional overlays and SAM tracking, request [SAM 3 access](https://huggingface.co/facebook/sam3). Local judging also needs [Gemma access](https://huggingface.co/google/gemma-4-E4B-it). Existing keys in `.env` work. Press **Save**.
5. Check **Hardware & dependencies**, then choose **Install** or **Build image**. Run [**Run diagnostics** and **Test models**](#installation-and-diagnostics). The model check may download gated weights on first use.
6. Optionally run [**Benchmark**](#benchmark-and-tuning) while the system is idle. Review the results and choose **Apply tuning** to use the measurements on future launches.
7. Select **Launch Parallax**, then **Open Parallax** once ready. Review the [first match](../README.md#check-the-first-match) before processing an event. Keep the launcher running. Use **Stop** before closing, changing settings or switching to the CLI. Closing the desktop window also stops its server and interrupts active work. Saved edits take effect on the next launch.

### SSH and headless machines

On the remote machine run `./parallax`. SSH sessions use the web interface even with X forwarding enabled. Linux sessions without an X11 or Wayland display do the same. You can explicitly select `./parallax desktop` or `./parallax web`.

Leave the launcher running. In **another terminal on your computer**, use the SSH command printed by the launcher. Replace `USER@HOST` with the same SSH target you used to connect and include your usual options such as `-p` or `-i`. With default ports the command is

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8003:127.0.0.1:8003 -L 127.0.0.1:8004:127.0.0.1:8004 USER@HOST
```

The first forward reaches the launcher. The second reaches the scorer after you start it. You can also add both `-L` options to your original SSH login and omit `-N` to use a single terminal.

Open the **complete private URL** from the launcher in your computer's browser. Keep `127.0.0.1`, the port and the fragment after `#` intact. The link grants control over settings and launching processes. Both ports stay on loopback. No public firewall ports are required.

- If 8003 is occupied or reserved by the scorer, the launcher finds a free port and prints the updated command. Use `./parallax web --port 9003` for a fixed launcher port or `--port 0` for an automatically allocated port.
- To change the scorer port, run `./parallax setup --port 9004` before starting the launcher, or use **Advanced settings** and update the second SSH forward. Match the local and remote port numbers.
- Closing a browser tab leaves the launcher alive. Use **Stop**, then **Quit launcher** or press Ctrl+C in the launcher terminal. Keep the SSH session alive while processing matches.

### Desktop shortcuts

Run `./parallax install-desktop` to add **Parallax Launcher** to the Linux app menu or your home folder’s Applications directory on macOS. The Linux desktop window loads GTK 3 and WebKitGTK 4.1 through the native bridge. Install the optional `libwebkit2gtk-4.1-0` package on Ubuntu. On macOS the launcher can use a dedicated Chrome window. If a desktop window is unavailable it falls back to your browser.

### Native or Docker

The hardware profile controls GPU settings, reader behavior and concurrency. Changing profiles leaves the launch method alone. Existing settings without a runtime use **Native**, including on DGX Spark. If you previously used the Spark container, choose **Docker** and save once.

- **Native** runs the Blood scorer directly. The models use separate Python environments. Install the [system tools](../docs/installation.md#native-installs) first. **Install** fetches missing Git LFS weights, creates missing environments and resumes interrupted installs. Use **Repair dependencies** under **Hardware & dependencies** to update existing environments.
- **Docker** builds or pulls the matching image for [NVIDIA x86-64 or ARM64](../deploy/docker/README.md#gpu-access) or [AMD ROCm x86-64](../deploy/docker/README.md#amd-rocm) on Linux. It uses the host GPU driver and mounts the checkout including `.env`. Use Native on Apple Silicon.

**DGX Spark** uses the CUDA backend with shared memory. For a native install, use a CUDA 13 compatible driver, the Linux system tools and `build-essential cmake python3-dev`. Run `./parallax install --runtime native` to use [CUDA 13.0 PyTorch wheels](https://build.nvidia.com/spark/llama-factory/instructions) in the tracking and local Gemma environments. For Docker, choose **Build image** instead. The native [GB10 preset benchmark](../benchmarks/RESULTS.md) passed. Both paths still need a full match on GB10.

## CLI

Run these commands from the repository root. Use `./parallax --help` for the full command list.

```bash
./parallax --version
./parallax profiles
./parallax config
./parallax setup --profile auto --runtime native --mode balanced --keys
./parallax install --dry-run
./parallax install
./parallax doctor
./parallax doctor --models
./parallax benchmark
./parallax start
```

`setup` saves CLI preferences. Use `./parallax setup --runtime docker` to select Compose while keeping your hardware preferences. For example, `./parallax start --mode speed --port 8010` makes one temporary override. Ctrl+C stops that server. `./parallax setup --reset` restores the default preferences and keeps credentials and separate benchmark results. The `--keys` prompt accepts a dash to forget an individual launcher key. An existing shell or dotenv key can still be present.

For a real match, use the [development commands](../docs/development.md) from the same checkout. Run `./parallax dev --help` for preparation, timing and evaluation.

### Installation and diagnostics

**Rescan** refreshes the detected hardware and Auto recommendations without changing manual selections. The launcher uses the first visible GPU. On Linux it checks CPU affinity and container CPU and RAM limits. **Hardware & dependencies** shows the processor, driver or macOS version, available GPU memory when reported, package source, environment status and missing files. Free GPU memory is a snapshot. The scorer checks again before admitting additional camera workers.

- `./parallax install --dry-run` previews the selected recipe, environment status, host tools and missing model files. Native uses the repository pins for CUDA 12.8, CUDA 13.0 on ARM64, ROCm 7.1 or the Apple overrides. The NVIDIA image keeps its bundled PyTorch packages. The AMD image uses the native ROCm pins. Installation only requests the needed paths from Git LFS.
- `./parallax install` preserves existing environments. A launcher-managed environment marked **outdated** has a different requirements fingerprint. An **existing** environment has no launcher fingerprint. Use `./parallax install --repair` to reapply pins in the selected checkout-local environments. This can downgrade packages. For Docker, rebuild with `./parallax install --runtime docker`.
- `./parallax doctor` checks launch requirements, package versions, imports, GPU arithmetic and a torchvision kernel. Missing reader credentials still allow local checks. A launch blocker or failed check returns a nonzero exit code. Version differences are warnings, since working installations can use other builds. Add `--json` for structured results.
- `./parallax doctor --models` also runs the main and bumper detectors, PARSeq and local Gemma when selected. It checks SAM 3 on two generated frames. A failed SAM 3 check is a warning for detector jobs and prevents mask rendering until resolved. It uses the selected CUDA, ROCm or Metal backend. No hosted reader calls are made. This checks inference paths and cannot establish accuracy on real matches.

### Benchmark and tuning

Open **Compare hardware benchmarks** to see the published measurements offline.
The preset table opens with the fastest times for your selected preset first.
Choose any heading to sort, or choose it again to reverse the order. Filter by
Native or Docker to compare the same runtime. These controls affect only the
preset table and reset when you reopen it.

**Peak MiB** shows the largest PyTorch allocation across all nine tracking runs.
The benchmark uses Metal on Apple Silicon and leaves this reading blank in the
report. The table shows a dash and keeps those rows last when sorting by memory.

`./parallax benchmark` measures the local bumper detector, loads 16 generated JPEGs through SAM 3's frame loader and draws 12 radar and camera frames. It runs inside the selected native environment or Docker image. It needs the tracking environment and local bumper detector weights. No match video, paid reader, event database or gated model download is required.

After warm-up, the launcher compares median timings and verifies that parallel output matches the serial tensors and pixels. It chooses the smallest loader pool within 5% of the fastest tested time. It recommends parallel analysis if at least four CPUs per job are available and parallel HUD drawing saves at least 5%. The benchmark leaves camera count, match concurrency, quality, reader and tracking rate unchanged. HUD timing measures only part of analysis. Check full-match performance before using a new setup at an event.

| Action | CLI |
| --- | --- |
| Preview measurements and suggestions | `./parallax benchmark --json` |
| Run the benchmark and save the result | `./parallax benchmark --apply` |
| Inspect the active settings and environment | `./parallax config` |
| Override frame loading and analysis | `./parallax setup --frame-workers 4 --parallel-analysis off` |
| Let automatic settings use saved measurements | `./parallax setup --frame-workers auto --parallel-analysis auto` |
| Forget the saved result | `./parallax benchmark --clear` |

**Apply tuning** saves the displayed result in `benchmark.json` alongside your preferences. Only one result is saved at a time. It applies when the hardware, driver, runtime, profile, reader, camera and job limits, release and tracking dependency pins match. Manual overrides take precedence. If you switch runtimes or systems the profile defaults apply until the saved result matches again or you run and apply another benchmark.

### Automatic profiles

These are starting settings. See the [compatibility chart](../README.md#compatibility-chart) for the actual hardware tests. The launcher selects a profile from the operating system, architecture, first visible GPU, total GPU memory and Colab environment. It accounts for CPU quotas and available host capacity when recommending concurrency. The app retains its own free-memory checks.

| Profile | Selection and behavior |
| --- | --- |
| `nvidia-24gb`, `nvidia-32gb` | Linux x86-64 below 40 GiB, split at 29 GiB. Auto tracks one camera at a time. The 32 GB profile allows two by request. Local Gemma and SAM 3 take turns. Smaller cards may run out of memory. |
| `nvidia-48gb`, `nvidia-80gb` | 40–63 GiB and 64+ GiB. Keep Gemma loaded. Use the camera and job limits below. The scorer checks free memory after model loading. |
| `colab` | One camera at a time, phase-exclusive local Gemma. |
| `nvidia-spark` | Experimental Linux ARM64 GB10 support. One camera at a time with unified memory and phase-exclusive Gemma. |
| `apple-silicon`, `amd-rocm` | Apple Silicon Metal and Linux ROCm use serial tracking. Explicitly select hosted Jev and provide a token for judge calls. |
| `cpu` | Inspect hardware and configuration only. The launcher blocks SAM 3 on unsupported systems, including native Windows. |

**Speed**, **Balanced** and **Detail** use 5, 10 and 15 tracking frames per second. Actual speed and accuracy depend on your system and video. `--chunk` sets SAM 3 frames per chunk, default 200. Larger values can change output or exhaust GPU memory. `--port` accepts 1024–65535. Local Gemma reserves 8105.

### Parallel processing

The desktop and SSH web launcher show the recommendation beside **Auto** in each menu. You can override each setting separately. **Save** keeps your choices for the next launch. Existing preferences without these settings use Auto. The launcher recalculates Auto when the profile, hardware or job limit changes. Docker and Native use the same rules.

| Control | What it changes | CLI choices |
| --- | --- | --- |
| Camera limit | Maximum camera views tracked together within one match, subject to GPU limits | `--workers auto` (also `0`), or `1`–`3` |
| Parallel jobs | Maximum submitted matches active in one scorer. One match can track while another runs analysis. Additional matches wait in the queue. | `--jobs auto` (also `0`), or `1`–`4` |
| Parallel analysis | One extra CPU worker per match for floor tracking and radar drawing. Works even with one job and one camera. | `--parallel-analysis auto`, `on` or `off` |

**Automatic recommendations** use the CPU quota and memory visible to the scorer. These are starting points from the [paired camera, job and analysis trials](../benchmarks/CONCURRENCY.md).

- **Cameras.** Start with one. On a 48 or 80 GB profile with at least 40 GiB dedicated VRAM, 8 CPUs and 44 GiB system RAM, allow two. With 16 CPUs and 56 GiB system RAM, allow three if the GPU has at least 56 GiB or the reader is hosted. A resident reader takes up some of the memory needed by extra camera workers.
- **Jobs.** Start with one. On the larger profiles, Auto permits two with at least 14 CPUs and 56 GiB system RAM.
- **Analysis.** On dedicated Linux NVIDIA profiles, Auto enables the extra worker with at least 22 GiB VRAM, 28 GiB system RAM and 4 CPUs per configured job, for one or two jobs. Colab and shared-memory profiles start with it off. An applied local benchmark can change this choice.

The scorer keeps SAM 3 tracking exclusive across jobs. Local Gemma must stay loaded to serve overlapping matches. If tracking unloads it, choose one job or explicitly opt in to hosted Jev. Forcing parallel analysis on requires at least four available CPUs. Extra jobs can increase memory use and slow individual matches. The [throughput measurements](../deploy/runpod/README.md#staggered-throughput-on-one-or-two-l40s-gpus) used two app processes. The launcher uses one process and one port, so check throughput and team labels on your own matches.

```bash
# Inspect recommendations, choices and environment without saving
./parallax config
# Keep one match at a time and use an extra analysis worker
./parallax setup --jobs 1 --parallel-analysis on
# Try two jobs on a machine that keeps the reader available
./parallax start --jobs 2 --parallel-analysis auto
# Return both controls to hardware recommendations
./parallax setup --jobs auto --parallel-analysis auto
```

In `./parallax config`, `settings` holds the selected options, `recommendations` gives the Auto values and `env` shows the resolved `MAX_CONCURRENT_JOBS`, `SAM_PHASE_EXCLUSIVE` and `PARALLEL_ANALYSIS`. Check `issues` for anything blocking launch.

### Configuration and privacy

- Defaults, saved preferences and one-time CLI or desktop selections are applied in that order. The resolved values shown under **Advanced settings** take precedence over the same settings in the shell or `.env`. The launcher passes them to the child before any ML imports. For Docker the internal address is `0.0.0.0` and the published port stays on host loopback.
- `--reader auto` chooses local Gemma on NVIDIA. It never enables hosted calls, even if an old `.env` contains an empty `JEV_URL`. Use `--reader hosted` to explicitly send crops to TypeSafe, which may incur charges. PARSeq reads post-match digits locally. The existing shell scripts remain available for custom endpoints and vLLM.
- The CLI and launcher share `~/.config/parallax/`. Set `PARALLAX_CONFIG_DIR` to a different absolute directory to isolate installations. This directory holds `settings.json`, `credentials.json`, `benchmark.json`, per-checkout preferences in `updates.json` and `launcher.log`. Saved keys are plaintext with owner-only permissions. Shell credentials override launcher keys, followed by repository `.env` values. Never share credentials or unreviewed logs.
- The launcher leaves `.env` and your global environment unchanged. The running app can still apply runtime and per-job overrides through [JobConfig](../web/job_config.py).

## Updates and support

Choose **Check for updates** or use `./parallax update`. Stop active scorers, review the available version, then choose **Download & install** or use `./parallax update --install`. This updates the checkout in place. Quit and reopen the launcher to load the new code. See [release and recovery instructions](../docs/releases.md) for Git requirements, dependencies and Docker image tags.

**Updates on startup** applies to this checkout. Select a setting and press **Save**, or use the CLI below. The desktop and SSH web launchers check once when their process starts. Refreshing a browser tab, starting the scorer and running CLI diagnostics never start an automatic update.

| On startup | CLI |
|---|---|
| Manual only (default, no request to GitHub) | `./parallax setup --startup-updates manual` |
| Check for updates and show the available release | `./parallax setup --startup-updates check` |
| Download and install the latest newer stable release automatically | `./parallax setup --startup-updates install` |

Automatic installation changes the entire checkout, including tracked models. Use manual updates if other tools start scorers directly from the same directory. If a check fails, the launcher displays the error and you can retry from the header.

**Report an issue** opens [GitHub Issues](https://github.com/Paradox2102/frc-vision-scorer/issues/new/choose). It sends no logs or credentials. Include the release number, launch method and the failing check. Keep private launcher links out of screenshots.

## Compare presets

Select **Compare hardware benchmarks** below the preset buttons. The offline comparison sorts all recorded GPU and runtime combinations by the selected mode. The separate Curie QM8 tables show the effect of camera workers, overlapping jobs and parallel analysis on real footage. The three times beside the presets are medians for one synthetic 20-second clip. They cannot predict full match time.

The launcher matches the release, hardware profile and runtime. It prefers the same GPU model, then the closest CPU count. **Profile example** means the recorded GPU differs from yours. If there is no matching report, the buttons show only the preset names. Run `./parallax config` to see the same `preset_reference` in the CLI. The results never change your settings.

Run `./parallax benchmark --presets --export my-gpu.json` for three SAM 3 timings per mode and a component report. It uses one view, one job, automatic loaders and the default chunk size for comparison, regardless of manual settings. It needs a cached checkpoint or approved model access. No settings are saved. The [hardware database](../benchmarks/README.md) explains how to review the file and contribute it.
