# Whole-match paths with appearance and bumper evidence

20 December 2026 · [Per-run scores](whole-match-2026-12-20.csv) · [Solver](../web/field/hindsight/whole_match.py) · [Offline runner](../scripts/whole_match.py)

**Correct team within 1 m rose from 78.80% to 96.36%** across four hand-labelled broadcasts. The combined result includes short, two-sided estimates. Excluding those estimates gives 92.69%. Keep this offline while collecting independent real-event results. The harder Hopper simulations exposed sustained swaps.

## What counted

Each match has equal weight. The denominator includes every processed visible reference sample, including misses and blanks. The existing scorer matches positions one-to-one at 0.25 s intervals, then checks the team. Curie has five hand tracks and the other broadcasts have six. Every comparison uses the same video fingerprint, frame grid, reference samples, roster, detector trace, calibration and finalized machine labels on both sides. The baseline includes its normal coasting. All source jobs used SAM 3 and finished without recorded reader failures. No manual corrections or evaluation labels enter the solver.

| Broadcast | Visible samples | Correct before | Measured only | With estimates | Wrong before → after |
|---|---:|---:|---:|---:|---:|
| 2025 Hopper QM2 | 2,960 | 82.20% | 94.49% | 96.96% | 0.74% → 0.44% |
| San Diego QM14 | 3,336 | 94.63% | 98.08% | 99.64% | 0.12% → 0.00% |
| Curie QM8 | 3,085 | 69.34% | 83.57% | 90.34% | 2.33% → 0.78% |
| 2026 Hopper QM45 | 3,436 | 69.03% | 94.62% | 98.52% | 3.00% → 0.17% |

Across the 12,817 samples, correct names increased from 10,101 to 12,366 and wrong names fell from 201 to 43. The mean wrong time fell from 12.56 to 2.69 robot-seconds per match. For team 2102 alone, correct names went from 178 to 527 of 546. The remaining 19 were missed.

| Same stock inputs, four broadcasts | Tracked | Correct | Wrong | Correct at 0.5 m | Auto correct |
|---|---:|---:|---:|---:|---:|
| Delivered | 90.27% | 78.80% | 1.55% | 69.82% | 83.60% |
| Paths with recorded labels | 93.84% | 90.13% | 3.71% | 79.51% | 90.55% |
| Paths plus S4 | 94.47% | 92.73% | 1.75% | 81.59% | 91.41% |
| Paths plus panel reads | 96.20% | 95.43% | 0.78% | 84.12% | 97.66% |
| Both, measured only | 92.87% | 92.69% | 0.18% | 82.47% | 95.71% |
| Both, with estimates | 96.71% | 96.36% | 0.35% | 84.96% | 97.85% |

Adding S4 to the panel-based paths gained 0.93 points and more than halved wrong names. Estimates gained 3.67 points and cost 0.17 points in wrong names. Average adjacent path switches went from 54.5 to 18 and false continuations from 40 to 7. A switch means one reference matched different slots within 0.4 s. A false continuation means a slot matched different references within 0.4 s. The candidate identifies a slot by team and connected path segment, while the baseline uses tracker slots. A slot change alone can reflect legitimate reacquisition. Wrong-name rates exclude absent positions. On Curie, 8.46% of visible samples with the expected number somewhere on the field had that number over 1 m away.

## Method and limits

1. Start with fused observations before slot assignment. Apply the recorded main-camera centre shift once. Use a visible slot name only for a unique mapping within 0.9 m. Associate independent bumper reads from main and both corners within 0.67 m or add a candidate observation. Use retained calibration epochs and exclude retiled 2025 corners starting at frame 4214.
2. Compare S4 crops to confirmed examples from this recording. Exclude the nearest second on either side and average the three highest per-second similarities. The gallery can use later frames. The method requires a recorded team label or an exact panel read before assigning a roster number. Curie motivated this rule after unsupported 9066 predictions absorbed other teams' observations. Its result is a development score.
3. For each team run dynamic programming across each processed period. Edges span up to 1.5 s and penalize motion and gaps. Paths may restart or stay empty. For contested observations, compare both past and future alternatives, reserve each conflict for one bidder and solve again. This is an approximate joint assignment. Uniqueness holds per input observation and team per frame. Two distinct sensor detections can still represent one physical robot.
4. Smooth only consecutive measurements with small displacement. Mark interpolated positions separately as estimated, only between endpoints at most 2 s apart and within 5 m/s plus 0.45 m. Estimates never enter galleries or future solves. The measured-only arm drops them before scoring. No reconstructed rows enter event attribution or reviewed replays.

The slot study supplied the six stock traces and two further sets of traces. The recovery-only and recovery-plus-consistent-naming sets scored 96.29% and 96.35% on the same four videos, against 79.18% and 80.67% delivered. These are correlated runs with changed upstream settings. They reuse local appearance extraction on the historical 67% main crop. The primary comparison uses the recorded main panel bounds. On the six stock jobs, local preparation took 14.6–21.3 s with saved panel reads and the combined solve took 0.55–2.16 s. These times exclude initial tracking, panel extraction, ablations and evaluation. New cloud spend was $0.

## Simulation transfer

| MantaSim inputs | Correct before → after | Wrong before → after | Measured correct |
|---|---:|---:|---:|
| QM37 and QM63, 10 Hz | 74.33% → 94.77% | 1.65% → 0.19% | 86.92% |
| Hopper QM95 and QM96, 5 Hz | 59.82% → 89.23% | 1.86% → 1.92% | 82.76% |
| Same Hopper pair, second captures | 59.07% → 88.98% | 2.15% → 2.04% | 82.51% |

The Hopper pair was run after selecting the method. These are two other simulated trajectories, previously used in the panel study. In QM95 the first run labelled 7539 as 7421 on 45 samples. Wrong time increased from 15.25 to 20 s and from 18.75 to 22.25 s on the repeat. In QM96 teams 10922 and 2992 swapped during auto. Investigate the early gallery and number conflicts before promotion. On real Hopper 2025, ten samples for team 51 near frames 4863–4937 were labelled 10224. Test on new hand-labelled venues with a separate audit of errors during occlusions and turns.

## Reproduce

Use a finalized, unedited job with `hindsight_capture` enabled. Supply its `job.json` and `meta.json` in one run directory and the matching capture under `--bundle`. Use the scorer's upload directory containing its composite layout and versioned calibrations. For fixed simulation captures without a corner summary, provide one calibration per view matching the capture hashes. Historical extended traces can instead supply `input.json` and `trace.json` with propagated main boxes in the run directory. Ordinary tracker traces lack those boxes.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.whole_match "$RUN" "$VIDEO" \
  --bundle "$CAPTURE" --uploads "$UPLOADS" --reads "$PANEL_PACKET" \
  --out .parallax-dev/hindsight/new-comparison --gt-dir "$GT_DIR" --ablate
```

Use a fresh private output path. Replace `--reads` with `--roster` and a JSON file mapping blue and red to three team-number strings each to extract new panel reads locally. Omit `--gt-dir` for inference alone. The runner writes detached paths, an input manifest with hashes and timings, and optionally scores. The CSV stores rates as fractions, distance in metres and wrong time in robot-seconds. The run names base, trial and combined refer to the upstream slot study. Transfer and repeat refer to Hopper simulation captures.
