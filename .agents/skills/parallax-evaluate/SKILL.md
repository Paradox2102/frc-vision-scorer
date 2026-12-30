---
name: parallax-evaluate
description: Score a Parallax replay against hand-tracked FRC ground truth, interpret identity and coverage metrics, or compare two completed runs.
---

Score existing replays locally. If new predictions are needed, automatically run `./parallax dev gpu evaluation --json` before selecting compute under the GPU selection rules in AGENTS.md. Add `--match KEY` for comparable standard runs. Keep hardware fixed for paired accuracy tests.

Use `--mode production` on the GPU planner for production scouting or accuracy-first evaluation. Check verified correct and wrong IDs, coverage, run counts and warnings alongside cost and time. If production has no comparable evidence, report that gap. Development defaults to cost. Match accuracy does not apply to training.

See docs/development.md under Accuracy. Use `./parallax dev list` to see hand-label counts. Curie QM11 is for visual diagnosis.

- For a known scorer ID use `./parallax dev evaluate --replay ID`. For a recorded development run use `--name NAME` or `--latest`. Inspect the exact replay summary for stops, fallback and reader failures before trusting a score.
- Use `./parallax dev compare baseline candidate` for two named runs. Add `--json` for numeric output. Check input identity, settings changes, coverage, correct and wrong labels, position error, misidentified seconds and time to final labels.
- Compare processed sample counts and alignment first. A different download needs matching autonomous start times. Do not force alignment to get a number. Separate visible ground truth from estimated positions.
- Report per-match regressions and run-to-run variation. A higher fraction of named observations alone cannot establish correctness.
