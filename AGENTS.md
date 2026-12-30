# Parallax

Run from the checkout root on the scorer host. Start with the matching skill and open only the linked section you need.

| Task | Skill | Entry point |
|---|---|---|
| Install or verify models | parallax-setup | `./parallax doctor --models` |
| Process a match | parallax-run | `./parallax dev list` |
| Measure hardware | parallax-benchmark | [Protocol](benchmarks/README.md) |
| Check accuracy | parallax-evaluate | `./parallax dev evaluate --latest` |
| Diagnose a run | parallax-debug | [Troubleshooting](docs/development.md#troubleshooting) |
| Plan training compute | parallax-experiment | `./parallax dev gpu training --json` |
| Test a change | parallax-experiment | [Past experiments](docs/experiments.md) |

## GPU selection

Automatically run the [GPU planner](deploy/runpod/JARVIS.md#compare-providers-before-renting) from the configured scorer checkout before choosing GPU compute for each workload or batch. Do this without waiting for a reminder. CPU-only tests, log inspection and scoring saved replays need no GPU.

- Use `./parallax dev gpu inference --json` for development runs, `./parallax dev gpu evaluation --json` for evaluation runs that generate predictions, and `./parallax dev gpu training --json` for training.
- Use `./parallax dev gpu inference --mode production --json` for production scouting. Use `--mode production` for accuracy-first evaluations too. Check comparable hand-label scores, sample counts and warnings. If there is no production recommendation, report the missing evidence. Do not silently use the development ranking. Use `--min-correct` and `--max-wrong` for requested ID limits as fractions.
- On macOS, fresh worktrees use the existing `jl` login and the Lambda generic password in Keychain (service `org.parallax.frc-vision-scorer.lambda`, account `LAMBDA_API_KEY`). An explicit environment variable takes precedence, followed by the private checkout `.env`, then Keychain. Never copy or link credentials into a worktree.
- Compare both providers by default. Honor requested hardware, `--provider jarvis` or `--provider lambda`, memory needs (`--min-vram`) and hourly limits (`--max-hourly`). Include `--allow-spot` only for approved interruptible work.
- The planner uses median rental times across local Git worktrees to minimize estimated total compute cost among measured offers. Check sample counts. Use `--match KEY` for a specific standard match, `--training-profile NAME` for a recorded training configuration, or `--seconds DEVICE=SECONDS` for manual measurements. Use `--goal speed` when latency takes priority. With no eligible timings the cost ranking falls back to hourly rates.
- For training, plan with `--training-profile NAME` and [record the full foreground workflow](deploy/runpod/JARVIS.md#record-training-times) from this checkout with `./parallax dev train --device DEVICE --training-profile NAME -- COMMAND ...`. Use the actual device identifier, keep profiles specific to the data, model, batch and schedule, and include setup and transfers in the timed command. Successful timings are shared automatically by linked worktrees.
- Reuse suitable idle compute when available. For new capacity, use the best eligible recommendation within existing authorization. Refresh before renting or when requirements change. If no offer qualifies, report the constraint and keep the limits intact. The planner caches local scores, uses read-only provider requests and grants no spending permission. Leave active jobs untouched.

## Scorer workflow

- [Code map](docs/code-map.md) connects each stage to its inputs, settings and tests. [First match](docs/development.md#first-match) uses `2026cur_qm8`.
- The launcher selects the runtime and GPU dependencies. Detector tracking and whole-match paths drive scoring and exports. SAM 3 masks are optional on replay. PARSeq reads digits and the default NVIDIA judge is local Gemma. Hosted Jev is opt-in and may cost money.
- Per-job JSON wins over running server settings, environment and [code defaults](docs/settings.md), in that order. Check `GET /api/settings` on the scorer. Restart it after code changes.
- Wait for the final WebSocket result and verify `summary.path_source` in the saved replay. Check the actual tracker and reader errors in `web/replays/<id>/meta.json`. Keep local data, credentials, launcher links and logs private.
- Run `bash tests/cpu.sh` in the [test environment](docs/testing.md). Use `python -m scripts.contributor_docs` to refresh the settings reference and Claude skill copies after editing the registry or `.agents/skills/parallax-*/SKILL.md`.
