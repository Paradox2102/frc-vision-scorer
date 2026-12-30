---
name: parallax-run
description: Prepare footage, calibrate cameras and run a real FRC match through the local Parallax scorer, including over SSH.
---

Before selecting a GPU for a match or batch, automatically run `./parallax dev gpu inference --json` under the GPU selection rules in AGENTS.md. Add `--match KEY` for a comparable standard run. Use the evaluation plan instead when generating evaluation replays.

Use `--mode production` on the GPU planner for production scouting or accuracy-first evaluation. Check verified correct and wrong IDs, coverage, run counts and warnings alongside cost and time. If production has no comparable evidence, report that gap. Development defaults to cost. Match accuracy does not apply to training.

Use docs/development.md under First match. Work in the same checkout as the scorer. Default to Curie qualification 8 for a reference run.

1. Run `./parallax dev prepare 2026cur_qm8`, substituting the requested TBA match key. Use `--video /path/to/match.mp4` for supplied footage. This checks the cache before downloading.
2. Reuse the selected scorer if running. Otherwise start `./parallax start` and wait for readiness. Check for active work before changing events. Respect the configured reader and any costs or integrations.
3. Run `./parallax dev run 2026cur_qm8 --name baseline` with a fresh name. If calibration needs review, inspect the field overlay in /calibrate for each camera. Correct or confirm the geometry before retrying. Never accept a pose just to unblock a job.
4. Read the printed job path, final time and replay ID. Inspect tracking and label evidence per docs/development.md. If the client disconnects, check the existing job before resubmitting.
