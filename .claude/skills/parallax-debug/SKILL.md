---
name: parallax-debug
description: Diagnose Parallax startup, calibration, GPU memory, tracking fallback, missing team identities or incomplete replays.
---

Inspect existing evidence first. Before choosing GPU compute for a reproduction, automatically run `./parallax dev gpu inference --json` under the GPU selection rules in AGENTS.md. Use the original workload for evaluation or training failures and preserve hardware relevant to the bug.

Start with the observed symptom in docs/development.md under Troubleshooting. Follow only the relevant stage in docs/code-map.md.

- Startup issues: compare `./parallax config`, `./parallax doctor --models --json` and the first failed check for the selected runtime. Inspect the launcher log locally. Confirm gate access and cache location inside the runtime.
- Job issues: get the active ID from `GET /api/job/active` or the run's job.json. Inspect web/logs/ for that ID and web/replays/<id>/meta.json. Check camera alignment and the actual backend before adjusting thresholds. A completed job may have fallen back to Kalman.
- Identity issues: check the roster, final window_labels summary, request_errors, lineup_failed and aborted. The live labels and final replay can differ. Check the configured Jev endpoint to distinguish local Gemma from hosted reads.
- Reproduce on the same match with one changed setting. Summarize the earliest failure, evidence and verification. Redact credentials, private URLs and paths. Avoid disrupting another active job.
