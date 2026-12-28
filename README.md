# Parallax

> **Experimental Blood branch.** Use `main` for regular scouting. The [full-match comparison](docs/blood-validation.md) showed a modest speed gain and differences in team scoring credit. We’re keeping Python as the default while the Blood toolchain matures.
>
> The scorer, launcher and local judge on this branch run in Anomaly Blood. Install [Blood 0.0.25 and the native libraries](docs/blood-native.md) before running `./parallax`. Python is required for the models. The historical hardware results below describe earlier revisions.

**Open-source vision scouting for FRC, built by Team 2102.** Pick an event on The Blue Alliance. Parallax follows all six robots in the broadcast, reads their bumper numbers and turns their paths into annotated replays, heatmaps and scouting data.

**[▶ Curie Final 1 demo (3:10)](https://www.youtube.com/watch?v=dLhuBx1LJIA)** · [Showcase](https://parallax.team2102.org/events) · [Install](#install) · [Hardware](#compatibility-chart) · [Benchmarks](benchmarks/RESULTS.md) · [Contribute](#contributing)

[![Watch Parallax track robots and fuel in the first final of the 2026 Curie Division on YouTube](docs/blog/img/curie-final-1.jpg)](https://www.youtube.com/watch?v=dLhuBx1LJIA)

[0:34 Shots and passes](https://www.youtube.com/watch?v=dLhuBx1LJIA&t=34s) · [1:18 Bumper reads](https://www.youtube.com/watch?v=dLhuBx1LJIA&t=78s) · [1:46 Field map](https://www.youtube.com/watch?v=dLhuBx1LJIA&t=106s) · [2:23 Scouting data](https://www.youtube.com/watch?v=dLhuBx1LJIA&t=143s)

## What it does

It's hard to count every cycle from the stands for hours and still catch the moment a robot starts having trouble. We built Parallax so our students could be more than just data entry, but have the time to be actual analysts, watching for strategy and skill, not just documenting how much they score.

The **[public showcase](https://parallax.team2102.org/)** has 351 matches from the 2026 REBUILT season across [Curie](https://parallax.team2102.org/events/2026cur), [California Southern State Championship](https://parallax.team2102.org/events/2026cascmp) and [Beach Blitz](https://parallax.team2102.org/events/2026cabl). Each event has team pages and downloadable data. For a look at the three previous games, watch [Parallax Legacy](#parallax-legacy).

To scout your own event, [run Parallax](#install) from home. You don't need cameras at the venue or per-event model training.

### Will our autos get in each other's way?

Open [Team 3128 at Curie](https://parallax.team2102.org/events/2026cur/teams/3128). Parallax puts both alliances on the same side of the map and groups similar autonomous routines. Two routes show up over and over. Compare the five-second marks with your own auto. Will both robots reach the same patch of carpet at the same time?

[![Team 3128's Curie autonomous paths overlaid on one field, with five-second marks and a list of the matches for each routine](showcase/static/img/scouting_auto_paths_cur.webp)](https://parallax.team2102.org/events/2026cur/teams/3128)

### How much time did that defender cost us?

Watch [9068 defend 254 in Curie Qualification 45](https://parallax.team2102.org/events/2026cur/matches/2026cur_qm45). Sometimes 9068 meets 254 at the crossing. Other times it follows 254 into the scoring zone. We use positions to distinguish those plays from pressure in the neutral zone.

At Curie the median trip home across the barrier took **1.6 seconds uncontested and 3.0 seconds with a defender in the way**. Some teams barely slowed down. Others lost several seconds per crossing.

![Clean and defended crossings at Curie and California, showing median travel times, delays by team and the share of robots that stalled](docs/blog/img/defense-crossing.svg)

In Qualification 98, our first [defense metric](https://www.chiefdelphi.com/t/2102-build-thread-2026-2027-open-alliance/521559/103) credited 11304 with excellent defense. The replay showed why. The robot had stopped working in the opponents' zone.

### Can they fit under the trench?

A single trip under the trench settles it. For robots that rarely cross, we can also estimate height from the robot's outline and the camera angle. Team 294 looked short enough in some frames and too tall in others. Their hopper extends upward, so both measurements made sense.

![A camera view with fitted boxes around 1498 and 10254 showing which robot clears the trench and which is too tall](showcase/static/img/arch_height_box.webp)

### Who shot, and who passed?

Parallax maps loose fuel on the carpet and follows balls in flight at up to 60 frames per second. A flight toward the hub suggests a shot. A flight from midfield back into the robot's home zone suggests a pass. We trace the arcs back to the robots and use their share of the shots to divide up the alliance's official fuel score. **Individual points are estimates.**

![Team 3128 launches several balls side by side while 1987 launches a narrow stream, with each visible arc traced over the broadcast](showcase/static/img/arch_streams.webp)

We could even tell a wide volley from a single-file stream using the tracks we'd already saved. A single-file stream alone can't tell you whether the shooter rotates.

[Tracking fuel](https://www.chiefdelphi.com/t/2102-build-thread-2026-2027-open-alliance/521559/79) · [Estimating robot height and shooter type](https://www.chiefdelphi.com/t/2102-build-thread-2026-2027-open-alliance/521559/93)

## How it works

1. **Calibrate the broadcast cameras.** AprilTags sit at known positions on the field. Parallax uses them to estimate each camera's position and lens distortion.
2. **Follow the robots.** YOLO finds robots and bumpers. Parallax combines the main and corner views on one field map in meters. After tracking, [whole-match analysis](docs/whole-match-jobs.md) uses earlier and later observations to assign team paths for scoring and exports. For masks, choose **Render SAM 3 overlay** on the saved replay.
3. **Read the bumpers again.** A clear number late in a match can tell us which team ran an earlier auto. After the first pass, PARSeq reads digits and a vision model compares uncertain images with clear views of the robots in that match. If the evidence is weak, the track stays unnamed.
4. **Measure each play.** Rules applied to positions over time produce cycle counts, heatmaps and defense measurements. The [event export](docs/scouting-export/README.md) lets teams bring those measurements and the underlying paths into their own scouting apps.

[Explore the pipeline](https://parallax.team2102.org/how-it-works) · [Read the technical guide](docs/pipeline.md) · [See the models and datasets](https://huggingface.co/TeamParadox)

## Parallax Legacy

How much of Parallax will we get to keep when the game changes? To find out, we took the system we built for REBUILT and ran it on Championship footage from 2023, 2024 and 2025. All four games have AprilTags to help us calibrate the cameras, and we can still read bumper numbers. The part we have to rethink every year is [who scored and when](https://www.chiefdelphi.com/t/2102-build-thread-2026-2027-open-alliance/521559/81).

**[▶ Watch Parallax Legacy on YouTube](https://www.youtube.com/watch?v=FkpUSrBNFHE)**

[![Watch Parallax Legacy, with tracking overlays on CHARGED UP, CRESCENDO, REEFSCAPE and REBUILT match footage](docs/blog/img/parallax-legacy.jpg)](https://www.youtube.com/watch?v=FkpUSrBNFHE)

### What changes from game to game?

**[2025 REEFSCAPE · 1:05](https://www.youtube.com/watch?v=FkpUSrBNFHE&t=65s)** worked very well for us. The official results tell us which branches held coral at the end of auto and at the end of the match. We use the video to work out which robot made each placement, even when the reef hides most of the coral. We also tracked algae scores and could tell a failed climb from a robot that never tried. Coral in the L1 trough was harder to count.

**[2024 CRESCENDO · 0:41](https://www.youtube.com/watch?v=FkpUSrBNFHE&t=41s)** is the game we've done the least with. We tracked some speaker shots and amp scores. In one clip, the score changes 2.6 seconds after the robot launches the note. That's enough time for a second robot to shoot and get credit for the first robot's shot if we rely on the scoreboard alone.

**[2023 CHARGED UP · 0:22](https://www.youtube.com/watch?v=FkpUSrBNFHE&t=22s)** worked reasonably well. In the auto shown here, Parallax matched seven cone and cube placements on the upper two rows to the robots that scored them. The bottom row was trickier because either piece could land in any slot, at almost any angle.

[Read what we learned from testing earlier games](https://www.chiefdelphi.com/t/2102-build-thread-2026-2027-open-alliance/521559/112) · [Dig into the 2025 scoring experiments](docs/2025-game-piece-tracking.md)

## Results so far

We traced 23 robot paths by hand across four matches at four events in two seasons. Every quarter second that a robot was visible, we checked whether Parallax placed it within one meter and whether it had the right team number.

In our November 2026 tests, Parallax tracked **86% of visible robot time**. It had the right team for **75%** of visible time, the wrong team for **about 1%**, and a position without a confident name for **about 10%**.

![Four hand-tracked matches. Correctly named time ranged from 61% at 2026 Hopper to 89% at San Diego, with a four-match mean of 75%.](docs/blog/img/chart_gt_results.png)

**A whole event.** Our first unattended Curie run processed 137 of 138 matches in 16.7 hours on one RTX 3090, with about $8 in hosted bumper reads. Parallax caught two camera moves and recalibrated. It rejected a robot's onboard video because it couldn't locate the field. The [20-minute Curie reel](https://youtu.be/ZpAQoMeAiNk) includes some of the worst tracking alongside the best.

**Against human scouts.** We compared our Curie rankings with Team 3128's Manta scouting data. Autonomous cycles and time in the opponents' zone agreed well with the scouts' cycle and defense rankings (Spearman correlation around 0.8). Speed was harder to rank and getting stuck on a bump was harder still. We use the rankings to find groups of teams worth watching together.

[Original build post](https://www.chiefdelphi.com/t/2102-build-thread-2026-2027-open-alliance/521559/72) · [Full write-up and charts](docs/blog/vision-scouting.md) · [How we test changes](docs/pipeline.md#how-its-tested)

## Limitations

- The four-match test measures positions and team identity. It says little about shot counts, who deserves credit for a score or how a new event will look.
- A high camera helps with position but can hide bumper numbers. Low bumpers, thin fonts and [blind spots near the field ends](docs/blog/img/blindspots_2026cur.png) leave gaps.
- Team labels can vary by a few percentage points between runs. Check close calls against the video and your scouts' notes.

## Install

Processing matches requires a GPU and [model weights](docs/installation.md#model-weights). Check the [tested systems](#compatibility-chart) and [memory requirements](#minimum-specs) before downloading. For one match at a time on Linux with local Gemma, we plan for 24 GB of GPU memory, 32 GB of RAM and 60 GB of free SSD space.

| Where you run Parallax | Start here |
|---|---|
| Linux with NVIDIA | [Native setup](docs/installation.md#native-installs) or [Docker](deploy/docker/README.md) |
| AMD Linux | [Native ROCm](docs/installation.md#amd-gpus-rocm) or [Docker](deploy/docker/README.md#amd-rocm) |
| Apple Silicon | [Metal](docs/installation.md#apple-silicon-macs) |
| DGX Spark | [ARM64 setup](launcher/README.md#native-or-docker) |
| Remote GPU over SSH | [Private launcher and scorer tunnels](launcher/README.md#ssh-and-headless-machines) |
| Vast.ai or RunPod | [Rent, run and shut down](docs/scouting.md#running-in-the-cloud) |

### Get the code

Install Git, Git LFS and [the tools for your system](docs/installation.md#native-installs). For Docker, follow the [Docker prerequisites](deploy/docker/README.md#first-run). Install [the native build tools](docs/blood-native.md#build) and `uv` for the model environments. Check that you are on `codex/parallax-blood` when testing this branch. The public clone command below selects the repository default.

```bash
git lfs install
git clone https://github.com/Paradox2102/frc-vision-scorer.git
cd frc-vision-scorer
./parallax
```

### Desktop launcher

1. Leave **Hardware profile** on Automatic and choose **Native** or **Docker**.
2. Save a [TBA read key](https://www.thebluealliance.com/account) and a Hugging Face read token. Request [SAM 3 access](https://huggingface.co/facebook/sam3) for optional overlays or SAM tracking. The local NVIDIA judge needs [Gemma access](https://huggingface.co/google/gemma-4-E4B-it). For judge calls on AMD and Apple Silicon, opt into [hosted Jev](docs/installation.md#choose-the-reader-and-set-the-keys), which can incur charges.
3. Install dependencies or build the image, then run **Test models**. Select **Launch Parallax** and **Open Parallax**.

[CLI setup](docs/installation.md#cli-setup) · [Launcher guide](launcher/README.md) · [Model downloads](docs/installation.md#model-weights)

### Check the first match

Load an event such as `2026cur` and open `/calibrate`. Check the field wireframe in each camera and confirm or correct it. Run one match, wait for final labels, then check the replay for team numbers and the top-down map. If a camera is missing or the labels look wrong, [check the job warnings](docs/scouting.md#check-the-first-match) before [queuing the event](docs/scouting.md#processing-a-whole-event).

### Updates and benchmarks

Use **Check for updates** followed by **Download & install**, or run `./parallax update --install`. Automatic installation on startup is opt-in per checkout. Reopen the launcher after installation. [Versioned releases](docs/releases.md) pair the checkout with a Docker runtime image.

**Compare hardware benchmarks** in the launcher shows [three tracking presets](benchmarks/RESULTS.md) on a 20-second, single-camera clip. Full matches also include detection, camera processing and final labels. Our [10 fps comparison](deploy/runpod/README.md#parallel-camera-tracking) took 30 minutes on an RTX 3090 and 24 minutes on a RunPod L40S for the same match. The earlier Curie batch used different settings.

## Hardware

### Compatibility chart

**Team tested** means Team 2102 ran the listed workload. **Community confirmed** means a contributor reported a successful run. **Expected** means the software targets that platform and we still need a complete match result. The last column gives the reader configuration to use when you follow [Install](#install).

| System | Evidence | What ran | Setup and team reader |
|---|---|---|---|
| Linux x86_64, RTX 3090 (24 GB) | Team tested | Full match on native. [Native and Docker](docs/testing.md#rtx-3090-deployment-comparison) produced the same tracks and events on a short excerpt. | [Native NVIDIA](docs/installation.md#nvidia-linux) or [Docker](deploy/docker/README.md), local Gemma |
| Linux x86_64, RTX 5090 (32 GB) or L40S (48 GB) | Team tested | Four-match batches on Vast.ai and RunPod | [Cloud](docs/scouting.md#running-in-the-cloud), local Gemma |
| Google Colab, NVIDIA L4 | Team tested | Four matches run sequentially | [Native NVIDIA](docs/installation.md#nvidia-linux) in a GPU runtime, one match at a time |
| Apple Silicon, M5 Pro (24 GB unified), macOS 14+ | Team tested | Full match on Metal with hosted Jev | [Mac](docs/installation.md#apple-silicon-macs), PARSeq and hosted Jev |
| Linux x86_64, AMD RX 7900 XTX (24 GB) | Community confirmed by Team 4481 | Full match on ROCm 7.1 with Jev reads off. Local Gemma unverified. | [AMD](docs/installation.md#amd-gpus-rocm), opt into hosted Jev for judge calls |
| Linux x86_64, AMD Instinct MI350X | Tracking tested | [Docker](benchmarks/results/2026-12-18-mi350-docker.json) and [native](benchmarks/results/2026-12-18-mi350-native-fixed.json) passed all three tracking presets with CPU mask cleanup. Full match validation is pending. | [AMD test notes](docs/testing.md#amd-instinct-mi350x) |
| DGX Spark, GB10 (Linux ARM64) | Native tracking tested on GB10 | [All nine SAM 3 preset runs](benchmarks/results/2026-12-18-gb10-native.json) passed on a Vast.ai GB10. Full match and ARM64 Docker checks pending. | [Native ARM64](launcher/README.md#native-or-docker) or [Docker](deploy/docker/README.md), local Gemma. Run the GPU check first. |
| RTX 4090 (24 GB), A40 (48 GB), A100 (80 GB) | Tracking tested | [Three SAM 3 presets and component tests](benchmarks/RESULTS.md) on Vast.ai and RunPod. Full matches still need verification. | [Cloud](docs/scouting.md#running-in-the-cloud) |
| Other NVIDIA CUDA GPUs, e.g. H100 | Expected with sufficient memory | Same CUDA path as the tested Linux systems | [Native NVIDIA](docs/installation.md#nvidia-linux) or [cloud](docs/scouting.md#running-in-the-cloud) |
| Other Apple Silicon Macs or ROCm-compatible RDNA3 cards | Expected with sufficient memory | No full-match result for these models | [Mac](docs/installation.md#apple-silicon-macs) or [AMD](docs/installation.md#amd-gpus-rocm), hosted Jev |

The launcher requires a supported GPU for scoring. We have no verified native Windows setup. A working web page alone does not establish GPU support.

### Minimum specs

These are **practical planning targets** for Linux with local Gemma. We have not established a hard lower limit. A hosted reader reduces GPU memory use, but the tracker still needs a GPU.

| Resource | One match at a time | Recommended for overlapping matches |
|---|---|---|
| GPU memory | 24 GB | 48 GB |
| CPU | 4 fast cores | 16 vCPUs |
| System RAM | 32 GB | 64 GB |
| Free SSD space | 60 GB | 150 GB |
| Gemma | Load after tracking (default) | Keep resident if memory allows |

Allow extra space for saved replays and about 120 MB per source video. On a Mac, the CPU and GPU share memory. Our smallest tested Mac had 24 GB unified memory, with about 12 GB available to Parallax. The Linux RAM and VRAM figures do not add together on a Mac or Spark.

See [the batch results](showcase/static/hosting/benchmark.csv) and [full-match measurements](deploy/runpod/README.md#parallel-camera-tracking) for the hardware, settings and timing differences.

## Contributing

We keep Parallax free to use, with no usage telemetry or team-only features. Our goal is to make each measurement traceable to a play that a scout can review. Your strategy team makes the pick list. [Our Open Alliance commitments](https://www.chiefdelphi.com/t/2102-build-thread-2026-2027-open-alliance/521559/109)

| If you want to… | Start here |
|---|---|
| Benchmark your GPU | [Run the three presets and review your report](benchmarks/README.md). Nothing uploads automatically. |
| Test a change | [Run a reference match](docs/development.md) and compare it with your baseline. |
| Work on the code | [Find the relevant files and tests](docs/code-map.md), [check past experiments](docs/experiments.md) and [look up a setting](docs/settings.md). |
| Use Claude Code or Codex | [Choose one of six project skills](CONTRIBUTING.md#working-with-a-coding-agent) for setup, running, benchmarking, evaluation, debugging or experiments. |
| Build on the data | [Download an event](https://parallax.team2102.org/events) and use the [export schema](docs/scouting-export/README.md). |

[Contributor guide](CONTRIBUTING.md) · [Report an issue](https://github.com/Paradox2102/frc-vision-scorer/issues/new/choose) · [Email Team 2102](mailto:parallax@team2102.org) · [Message Nick Foote on Chief Delphi](https://www.chiefdelphi.com/u/footie/summary)

### Tests

[CPU regressions](docs/testing.md) cover the tracker, team labels, scoring, launcher and deployment files. For GPU changes, run `./parallax doctor --models` and [process a real match](docs/development.md#first-match). For performance changes, measure both [one match and a queue](benchmarks/CONCURRENCY.md).

### Project structure

The [code map](docs/code-map.md) follows one job from `web/launch/` through `web/host/`, `web/inference/` and `web/insights/`. It also points to the training, replay and evaluation scripts and their tests.

## Release numbering

Parallax uses `YEAR.MAJOR.MINOR.PATCH` starting with **2026.1.0.0**. The first release of a new year starts at `YEAR.1.0.0`. Within the year, increment the major number for breaking changes, minor for compatible features and patch for fixes. Reset subsequent fields to zero. The [project version](pyproject.toml) feeds the CLI and launcher.

## Acknowledgements

Team 3128 needed real match data for Sonar. We needed video where we knew exactly where every robot was. We shared tracks from Parallax, and they shared [simulated matches](https://www.chiefdelphi.com/t/manta-simulator-optimize-your-match-strategy/525671/13) with known positions for training.

### Contributed directly

Teams whose work is part of this repository or its training data.

| Team | Contribution |
|------|--------------|
| 3128 | Manta Simulation training footage and Curie scouting data to check our rankings against human scouts. |
| 4481 | AMD support (ROCm) and staggering of overlapping jobs on one GPU. |
| 1241 | RunPod CLI update. |

### Learned from

Teams whose public projects we studied and learned from.

- 1148, including [Project Vector](https://www.chiefdelphi.com/t/1148-project-vector-ai-scouting-for-rebuilt/519559)
- 334, [Building AI-assisted FRC scouting: what worked, what failed and what we learned](https://www.chiefdelphi.com/t/building-ai-assisted-frc-scouting-what-worked-what-failed-and-what-we-learned/522442)
- 2481, [AI Match Scouting](https://www.chiefdelphi.com/t/ai-match-scouting/525258)
- 1306, [AI Scouting Retrospective](https://www.chiefdelphi.com/t/ai-scouting-retrospective/517438)

### Inspiration

[Roboflow's basketball player detection, tracking and identification](https://www.youtube.com/watch?v=yGQb9KkvQ1Q) and Team 1148's Project Vector, which showed this kind of scouting was possible.

## License

Copyright (C) 2026 Nick Foote, FRC Team 2102 "Team Paradox" (https://github.com/Paradox2102).

Licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0-only): free to use, study, modify and share. If you distribute a modified version, or run one as a network service for others, you must make its complete source available under the same license.

This project builds on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is itself AGPL-3.0; the shipped YOLO weights were trained with it. Models downloaded at first use carry their own licenses, notably SAM 3 (Meta's SAM License) and DINOv3.
