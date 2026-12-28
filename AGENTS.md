# Parallax

Run from the checkout root on the scorer host. Start with the matching skill and open only the linked section you need.

| Task | Skill | Entry point |
|---|---|---|
| Install or verify models | parallax-setup | `./parallax doctor --models` |
| Process a match | parallax-run | `./parallax dev list` |
| Measure hardware | parallax-benchmark | [Protocol](benchmarks/README.md) |
| Check accuracy | parallax-evaluate | `./parallax dev evaluate --latest` |
| Diagnose a run | parallax-debug | [Troubleshooting](docs/development.md#troubleshooting) |
| Test a change | parallax-experiment | [Past experiments](docs/experiments.md) |

- [Code map](docs/code-map.md) connects each stage to its inputs, settings and tests. [First match](docs/development.md#first-match) uses `2026cur_qm8`.
- The launcher selects the runtime and GPU dependencies. Detector tracking and whole-match paths drive scoring and exports. SAM 3 masks are optional on replay. PARSeq reads digits and the default NVIDIA judge is local Gemma. Hosted Jev is opt-in and may cost money.
- Per-job JSON wins over running server settings, environment and [code defaults](docs/settings.md), in that order. Check `GET /api/settings` on the scorer. Restart it after code changes.
- Wait for the final WebSocket result and verify `summary.path_source` in the saved replay. Check the actual tracker and reader errors in `web/replays/<id>/meta.json`. Keep local data, credentials, launcher links and logs private.
- Run `bash tests/cpu.sh` in the [test environment](docs/testing.md). Use `python -m scripts.contributor_docs` to refresh the settings reference and Claude skill copies after editing the registry or `.agents/skills/parallax-*/SKILL.md`.
