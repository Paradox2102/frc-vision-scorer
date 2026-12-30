---
name: parallax-experiment
description: Plan GPU compute for training or design a reproducible Parallax tracking, calibration, identity or performance experiment, check prior results and validate a proposed change.
---

Before selecting compute, automatically run `./parallax dev gpu inference --json` for development, `./parallax dev gpu evaluation --json` for evaluation or `./parallax dev gpu training --json` for training. Follow GPU selection in AGENTS.md. Set `--min-vram` for the model and batch. Keep hardware fixed across arms unless hardware is the variable.

Use `--mode production` on the GPU planner for production scouting or accuracy-first evaluation. Check verified correct and wrong IDs, coverage, run counts and warnings alongside cost and time. If production has no comparable evidence, report that gap. Development defaults to cost. Match accuracy does not apply to training.

For training, plan with `--training-profile NAME` for the specific model, dataset, batch and schedule. On authorized compute, automatically time the full workflow from the scorer checkout with `./parallax dev train --device DEVICE --training-profile NAME -- COMMAND ...`. Use the actual device ID and a blocking command that propagates failures. Include setup, transfers and cleanup in the command when estimating the whole job. Replan with the same profile to check the sample count and estimated cost.

Read the relevant row of docs/experiments.md and docs/code-map.md. Find the setting in docs/settings.md. Check the running scorer's /api/settings for effective values and their source.

1. Define the metric and choose a match from docs/development.md. Use the same recording, calibration, roster, reader and workload for both runs. Review any previously rejected approach and state what changed.
2. Record a named baseline, then change one variable via `./parallax dev run 2026cur_qm8 --name candidate --config-json '{"sam3_track_fps":5}'` or restart the scorer with the code change. Confirm the candidate differs from the baseline. Use fresh names for deliberate repeats.
3. Compare with `./parallax dev compare baseline candidate`. Check timing, correct labels, coverage, wrong labels and misidentifications. Inspect the affected robot and time interval in the replay. For default changes repeat across the four hand-labelled matches per docs/pipeline.md.
4. Run the stage-specific tests. Record the hypothesis, configuration, evidence, uncertainties and whether to revisit in docs/experiments.md. Historical Manta profiles require their own data and may now resolve identically.
