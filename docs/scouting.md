# Scouting with Parallax

[Install](installation.md) · [First match](../README.md#check-the-first-match) · [Batch jobs](#processing-a-whole-event) · [Cloud GPUs](#running-in-the-cloud) · [Configuration](#configuration)

## Running Locally

### Start and stop

Use **Launch Parallax** or `./parallax start` to use the same preferences on desktop, over SSH and from the CLI. Choose **Stop** or press Ctrl+C before switching between launch methods.

For a native install, start the app from the repository root. It has no
login, so bind it to loopback on a shared network.

```bash
FRC_HOST=127.0.0.1 web/start_all.sh
```

Open [localhost:8004](http://localhost:8004). Use `web/stop_all.sh` to stop
the app and its local readers. For foreground logs use
`FRC_HOST=127.0.0.1 .venv/bin/python web/app.py` instead of the start script.
For Docker, use the launcher with `--runtime docker` or the [Compose commands](../deploy/docker/README.md).

| What | Where |
|---|---|
| App log (background launcher) | `/tmp/frc-vision-dev.log` |
| Local Gemma log | `/tmp/frc-judge.log` |
| App PID | `/tmp/frc-vision-dev.pid` |
| Database | `frc_scorer.db` (SQLite, project root) |
| Port | 8004 (`FRC_PORT` to change) |

### Scouting an event

1. **Load the event.** Paste a TBA event key or URL (for example `2026cur`).
   Schedules, rosters and match video links come from TBA, and camera
   calibration starts automatically in the background.
2. **Review calibration** at `/calibrate`. Check that the wireframe overlay
   lines up with the field in each camera, then confirm it or correct it by
   clicking tags.
3. **Run a match.** Pick a match and start it. Start with a single job.
4. **Review** the replay (camera views, overlays and the top-down map) in the
   Replays tab.
5. **Scout** at `/scouting`: auto paths, heatmaps and rankings for every team
   with processed matches.

### Check the first match

Before queuing an event, open the replay and confirm that tracks have team
numbers. Check the job warnings if you see any of the following.

| Symptom | What to check |
|---|---|
| “Falling back to Kalman tracking” with a Hub error | When you select SAM 3, its loader needs both `config.json` and `sam3.pt`. Check gated access, `HF_TOKEN`, network access and the cache **where the app runs**. Git LFS cannot supply these files. [Docker troubleshooting](../deploy/docker/README.md#if-tracking-falls-back-to-kalman) |
| Local judge fails to start | Check the judge log, the `.venv-gemma4` install on native NVIDIA, the v3 adapter and free GPU memory. The first run needs to download the Gemma base weights. |
| Hosted reads fail | Check the empty `JEV_URL=` setting, the TypeSafe token and account credits. The local judge does not need a TypeSafe token. |
| Tiny weight files or missing detector | Run `git lfs pull` from the checkout mounted or copied to the server. |
| Missing scoreboard text | Run `tesseract --list-langs` and look for `eng`. If needed set `TESSDATA_PREFIX` to the directory holding `eng.traineddata`. |

### Processing a whole event

The batch tool in `deploy/runpod/` can also drive your own machine. Load the
event in the UI first, then:

```bash
alias rp='.venv/bin/python deploy/runpod/runpod_cli.py'
rp swarm plan --name myevent --event 2026cur --download   # downloads every match video
rp swarm run --name myevent --local                        # runs them one by one on :8004
```

Results land in the local app as each match finishes.

### Overlapping matches on one GPU

With the optional SAM 3 backend, a match spends about two thirds of its time in SAM 3 tracking (GPU) and the
rest in an analysis loop that mostly uses the CPU. With staggering, the next
match tracks while the previous one is analysed; only one job tracks at a
time. Run one app per job, sharing a lock file:

```bash
export SAM_PHASE_LOCK_FILE=/tmp/frc-sam-phase.lock
FRC_HOST=127.0.0.1 FRC_PORT=8004 .venv/bin/python web/app.py > /tmp/frc-8004.log 2>&1 &
FRC_HOST=127.0.0.1 FRC_PORT=8005 .venv/bin/python web/app.py > /tmp/frc-8005.log 2>&1 &
```

and send matches to both ports. `MAX_CONCURRENT_JOBS=2` in a single app also
staggers, but two jobs in one Python process slow each other down (the
earlier job's analysis took up to 4.8x longer per stage in testing).

On an RX 7900 XTX, two matches finished in 34 minutes instead of about 47
one after the other, with identical scores; peak VRAM was 16.9 GB. The bumper
reader has to stay available during tracking: a local FRC Judge or vLLM that
is stopped for tracking (the default on 24 GB cards) does not work with
staggering, and the app warns about it at startup. Use a hosted reader, or a
GPU with room to keep the reader loaded (`JUDGE_PHASE_EXCLUSIVE=0`).

| Variable | What it does |
|---|---|
| `SAM_PHASE_LOCK_FILE` | Lock file shared by several apps on one GPU; enables staggering. |
| `MAX_CONCURRENT_JOBS` | Jobs per app (default 1); above 1 also enables staggering in that app. |
| `SAM_PHASE_EXCLUSIVE` | `0` lets jobs track at the same time again. |
| `SAM3_STATE_GPU_MIN_FREE_GB` | Free VRAM needed to keep SAM 3's tracker state on the GPU (default 16). |
| `SAM_STREAM_HIGH_PRIORITY` | `0` stops running tracking on a high-priority GPU stream while staggering. |

### Parallel camera tracking

On a many-core GPU host, enable **sam3_view_processes** under Tracking backend
in Settings, or launch the server with the following command.

```bash
FRC_HOST=127.0.0.1 SAM3_VIEW_PROCESSES=1 .venv/bin/python web/app.py
```

This runs up to three cameras from the same match in separate Python
processes. Each gets its own detector, appearance model and SAM 3 predictor.
The extra model copies use more RAM and VRAM. The app checks available
memory and the container's CPU quota, then reduces concurrency if necessary.
Use `SAM3_PARALLEL_MAX=2` to cap it at two views. The default stays serial.

The mode uses selective SAM 3 tracking on CUDA. It keeps the configured
tracking rate and corner stride. In Colab, launch the server as a Python
script so spawned workers can import the project. See the
[RunPod measurements and benchmark commands](../deploy/runpod/README.md#parallel-camera-tracking).

### Parallel floor tracking and HUD drawing

Enable **parallel_analysis** under Tracking backend to use one extra CPU
worker per job on hosts with at least four available CPUs. The worker
tracks floor fuel while the main thread detects launches, then draws the
radar while the main thread draws the camera views. Each frame finishes
before the next begins. The radar reuses the heatmap while its density
grid stays unchanged. Moving pieces, contours, trails and labels still
update every frame.

This option is independent of parallel camera tracking. It defaults to off
when starting the scorer directly. The [launcher](../launcher/README.md#parallel-processing)
can enable it automatically even on a 24 GB NVIDIA system. See the [paired trials](../benchmarks/CONCURRENCY.md) for the effect on analysis time and match throughput.
To enable both from the command line, run

```bash
FRC_HOST=127.0.0.1 SAM3_VIEW_PROCESSES=1 PARALLEL_ANALYSIS=1 .venv/bin/python web/app.py
```

## Running in the Cloud

For Studio, open **Admin → GPU accounts** and [configure a provider](../deploy/runpod/JARVIS.md#provider-setup).
Use **Process video** to rent for a single match, or [enable event watch](cloud-reliability.md#reuse-gpus-between-matches)
to reuse up to four rentals across matches. The standalone deployment CLI below uses its own environment settings.

For a single reference match on a dedicated Jarvis Labs container, see
[Jarvis Labs setup, run and import](../deploy/runpod/JARVIS.md).

Start with [the checkout and keys](installation.md#get-the-code) on your own machine.
For a single rented GPU you need Python 3.12, SSH with a key pair and the
Git LFS weights locally. The remote bootstrap installs the GPU environments.
Use `--no-vllm` for the default PARSeq and Gemma pipeline. Add `--no-judge`
and supply `JEV_TYPESAFE_API_TOKEN` if you want hosted Jev instead.

The [deployment CLI](../deploy/runpod/README.md) ships code, weights and selected
credentials to the server. It prompts for server keys unless you opt into
`--secrets-from-env`. Keep `RUNPOD_API` and `VASTAI_API` on your own machine.
By default the bundle includes your scorer database and saved event settings.
For a single GPU, pass `--no-db` to leave those files behind.

From a release tag, the CLI ships the checked-out commit. On a named branch it
ships `main` unless you specify `--ref`. If you haven't run a match locally,
the server downloads and verifies the missing `yolo26n.pt` person detector
from the Ultralytics release on GitHub.

For the dry run, set `TBA_API_KEY` and `HF_TOKEN` in the checkout's `.env`.
Keys saved only in the launcher are separate. The preview checks the bundle
without verifying model access. Keep its output private.

```bash
alias rp='python3.12 deploy/runpod/runpod_cli.py'
rp up --dry-run --no-vllm                          # preview the bundle without renting
```

Expose only SSH and use `rp tunnel --reconnect` to reach the app at
[localhost:8014](http://localhost:8014). Run the commands below one at a time.
After scouting, use `rp pull`, verify your results and then run
`rp terminate` to stop rental charges.

### vast.ai

Add `VASTAI_API` to `.env` and register your SSH public key on your vast.ai
account.

```bash
rp vast-offers --gpu "RTX 5090" --max-dph 0.8      # pick an offer ID (fast CPUs listed first)
rp up --provider vast --offer OFFER_ID --no-vllm
rp tunnel --reconnect                              # UI at http://localhost:8014
```

The host's container RAM limit can kill the server with no traceback, and the
host operator can read your `.env`.

### RunPod

Add `RUNPOD_API` to `.env`.

```bash
rp gpus                                            # types, VRAM, prices, stock
rp up --gpu "NVIDIA A40" --no-vllm                 # or any available type from `rp gpus`
rp tunnel --reconnect
rp status          # or: rp logs -f, rp ssh, rp push (re-ship code)
```

### Any other Linux GPU server

There's no provider plugin for other hosts, but the bootstrap script works on
any Ubuntu/Debian x86_64 machine with root and an NVIDIA driver for CUDA 12.8:

1. Copy the repo to `/workspace/frc` (or set `FRC_WS` to another directory
   that contains it as `frc/`).
2. Create a server `.env` with the TBA and Hugging Face keys only for the
   default setup. Run `git lfs pull` if the weights are small pointer files.
3. Run `bash deploy/runpod/bootstrap.sh --no-vllm`. It installs packages and
   the Python environment, prefetches SAM 3 and the other downloads, and
   starts the app on `127.0.0.1:8004` by default (log in `$FRC_WS/logs/server.log`).
   The app has no login. Keep `FRC_HOST` on loopback and expose only SSH.
4. Reach it with `ssh -N -L 127.0.0.1:8014:127.0.0.1:8004 user@host`. Use
   `bash deploy/runpod/serve.sh stop` on the server to stop the app.

### A whole past event on a swarm

```bash
rp swarm plan --name cur --event 2026cur --download    # downloads videos at home
rp swarm up --name cur --count 8
rp swarm run --name cur --terminate-when-done
rp swarm import --name cur --apply                     # merge results into the local app
```

### Live at an event

```bash
rp swarm up --name ev --count 2
rp swarm live --name ev --event 2026xyz --auto-import --hours 9 --terminate-when-done
```

Your home PC polls TBA every minute, downloads each new match video (YouTube
blocks datacenter IPs, so downloads happen at home), sends it to whichever
server has been idle longest, and imports the results as they finish. If one
server re-solves a moved camera, the calibration is copied to the others.
Rehearse first by replaying a past event's schedule:
`rp swarm live --name reh --event 2026cur --rehearse --speed 10 --matches qm1-qm6 --local`.

At about 5 minutes a match and quals every 7 minutes, two RTX 5090s keep up
with room to catch up after a backlog: roughly $40-55 of GPU time for a
3-day event. Hosted Jev adds about $8 if selected. Live mode has been tested against a
local server and a full-event rehearsal, but not yet at a live event.

## Configuration

Almost every pipeline setting is a "knob" with an environment variable and a
per-job override. See the [generated reference](settings.md) for defaults, limits, aliases and status. The ones you're most likely to touch:

| Variable | What it does |
|---|---|
| `TEAM_READER` | `jev` is the client shared by the local Gemma judge (default) and hosted Jev. `JEV_URL` selects the endpoint. The optional `vllm` backend runs Qwen for live reads in a separate `.venv-vllm`. |
| `WINDOW_LABELS_READER` | `student_only` (default) uses PARSeq for post-match digit reads. The judge handles lineup matching. |
| `SAM3_TRACK_FPS` | Tracking frame rate; the main speed-vs-quality trade-off. |
| `ROBOT_EMBEDDER` | `s4` (our embedder, default) or `dinov3`. |
| `AUTO_CALIB_ON_LOAD` | `1` (default) calibrates automatically when an event loads. |
| `FRC_HOST` | Running `web/app.py` directly listens on all interfaces by default. Set `127.0.0.1` for local use. The remote `serve.sh` defaults to loopback. Docker publishes the port only on host loopback. |
| `FRC_PORT` | Web server port (default 8004). |
| `ANNOUNCER` | `1` by default. Set `0` to skip local audio transcription and notes. |
