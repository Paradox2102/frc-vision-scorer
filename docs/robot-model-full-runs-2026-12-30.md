# Whole-match robot model comparisons

30 December 2026 · 28 measured full runs on six recordings · [Configuration](whole-match-jobs.md#compare-whole-match-models)

**New jobs use S4 and position-only refinement.** Standard in these tables refers to the previous default. Correct team within one meter rose by 0.20 percentage points and jobs averaged about four seconds longer. Firing F1 was essentially unchanged. Full replacement lost tracking accuracy and took longer.

| Pipeline | Mean final time | Correct within 1 m | Wrong team | Miss | Correct within 0.5 m | Wrong at 0.5 m | Firing F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 437.0 s | 12,330 (96.20%) | 91 | 396 | 10,888 (84.95%) | 58 | 68.34% |
| VisionNet only | 441.3 s | 12,277 (95.79%) | 149 | 391 | 10,842 (84.59%) | 101 | 68.76% |
| Combined | 444.8 s | 12,277 (95.79%) | 161 | 379 | 10,856 (84.70%) | 106 | 69.19% |
| Paths only | 441.1 s | 12,355 (96.40%) | 92 | 370 | 10,938 (85.34%) | 58 | 68.26% |

The time column covers six matches. Position counts cover 12,817 hand-labeled samples on four matches. Firing F1 covers 1,992 team-seconds on two other matches. The standard control was repeated on the four tracking matches. Vast reported about $4.14 including setup and excluded trials. All rentals were closed.

## Why the position-only result matters

| Match, correct / wrong | Standard | Standard repeat | VisionNet only | Combined | Paths only |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2026 Hopper QM45 | 3371 / 8 | 3371 / 8 | 3340 / 31 | 3332 / 37 | 3372 / 8 |
| 2026 San Diego QM14 | 3324 / 0 | 3324 / 0 | 3323 / 2 | 3326 / 1 | 3327 / 0 |
| 2026 Curie QM8 | 2754 / 65 | 2757 / 68 | 2738 / 86 | 2749 / 87 | 2768 / 68 |
| 2025 Hopper QM2 | 2881 / 18 | 2881 / 24 | 2876 / 30 | 2870 / 36 | 2888 / 16 |

Separate runs can disagree even when the settings match. A repeat of the standard run got 12,333 positions correct within 1 m and assigned 100 to the wrong team, compared with 12,330 and 91 in the first run. On QM8 alone, 40 score-event credits and 93 exact shot keys changed between controls.

The paths-only configuration saves the pre-correction position for every row. Scoring the same job before and after that correction holds the decoded video, detections, team assignments and timing fixed. The correction recovered **20 more correct samples at 1 m**. It gained one in Hopper QM45, three in San Diego, 11 in Curie and five in 2025 Hopper. None became newly wrong at 1 m. At 0.5 m the net gain was 46, with two new wrong-team matches in Curie and one fewer correct position in San Diego. These are changes in spatial matching. This model cannot reassign a team name.

| Paths-only check | Correct before | After | Wrong before | After | New wrong | Fixed wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 m | 12,335 | 12,355 | 92 | 92 | 0 | 0 |
| 0.5 m | 10,892 | 10,938 | 56 | 58 | 2 | 0 |

By comparison, both configurations that replaced S4 lost 53 correct samples at 1 m versus the first control. VisionNet alone added 58 wrong-team samples on net. On 2026 Hopper QM45 the combined model swapped 2102 and 401 for six consecutive labels each around source frames 8970–9045. On Curie, 17 newly wrong samples for 3128 were assigned to 9066 or 2637 in the appearance-only job. The baseline repeat also made five such errors. These are useful examples for new real-video training data. They do not identify a unique cause for every error.

| Measured rows, 1 m | Correct | Wrong team | Longest wrong spell on full paths |
| --- | ---: | ---: | ---: |
| Standard | 11,871 | 62 | 2.25 s |
| Standard repeat | 11,873 | 61 | 3.50 s |
| VisionNet only | 11,817 | 111 | 2.25 s |
| Combined | 11,809 | 112 | 3.50 s |
| Paths only | 11,884 | 62 | 2.25 s |

[Full position results](../benchmarks/robot_motion/full_accuracy.csv) include the delivered replay, the original solver file, measured-only rows and the direct before/after check. Longest wrong spell measures consecutive hand samples assigned to the same wrong team.

## Time to final result

| Match, seconds | Standard | Standard repeat | VisionNet only | Combined | Paths only |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2026 Hopper QM45 | 468.9 | 470.1 | 462.7 | 472.0 | 462.9 |
| 2026 San Diego QM14 | 364.4 | 359.3 | 365.5 | 369.2 | 369.4 |
| 2026 Curie QM8 | 423.6 | 435.4 | 428.0 | 432.7 | 430.4 |
| 2025 Hopper QM2 | 237.3 | 232.9 | 229.4 | 231.5 | 230.4 |
| 2026 Curie QM22 | 580.2 | — | 604.6 | 612.3 | 601.1 |
| 2026 Curie QM84 | 547.6 | — | 557.6 | 551.0 | 552.1 |

| Mean seconds | Background evidence | Analysis loop | Final solve and write | Of which position work |
| --- | ---: | ---: | ---: | ---: |
| Standard | 51.24 | 209.90 | 1.13 | 0.16 |
| VisionNet only | 43.39 | 213.97 | 1.31 | 0.15 |
| Combined | 43.56 | 215.47 | 1.50 | 0.33 |
| Paths only | 50.90 | 215.03 | 1.30 | 0.30 |

The two VisionNet runs saved about eight seconds of background work on an average match. That work runs alongside game-piece analysis and tracking. Both configurations took longer end to end on average. QM22 accounts for 32.1 of the combined model's 46.7 extra seconds across six matches. Four standard repeats differed from their first runs by −5.1 to +11.8 seconds. Each replacement was tested only once per match and the paths-only run came last, so small timing differences cannot establish a speed advantage. [Stage timings and model usage](../benchmarks/robot_motion/full_timing.csv)

## Shooter attribution

| Firing activity | True positives | False positives | Missed | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 314 | 196 | 95 | 61.57% | 76.77% | 68.34% |
| VisionNet only | 318 | 198 | 91 | 61.63% | 77.75% | 68.76% |
| Combined | 320 | 196 | 89 | 62.02% | 78.24% | 69.19% |
| Paths only | 315 | 199 | 94 | 61.28% | 77.02% | 68.26% |

The combined model gained six true positives on 409 labeled firing seconds with no net increase in false positives. Both matches gained three. The comparison has only two labeled broadcasts. Live reader requests and game-piece detections can differ between runs. [Credits and firing counts](../benchmarks/robot_motion/full_credits.csv)

## Orientation on the resulting tracks

The timed scorer does not produce a front direction by default. A separate test used all five sets of final Curie QM8 paths, the same main-camera frames, the regular crop geometry for each model, and the same circular decoder at 10 Hz. We interpolated between adjacent analysis frames to check 159 manually reviewed turn samples. The frozen generic RGB pair was within 15° on 45–48 samples. VisionNet's auxiliary direction output was within 15° on 23–26 and missed by at least 45° on 108–110. Neither is a reliable front-direction estimator on these selected turns. This check does not test a team-specific orientation model or the motion network's ability to bridge an existing yaw track. [Heading results](../benchmarks/robot_motion/full_heading.csv)

## What changed

All runs used the same whole-match solver, including the per-team dynamic program and conflict resolution. The solver's local appearance gallery is separate from the cross-match gallery. New gallery vectors can change team assignments without changing the assignment algorithm. Neither the live S4 tracker nor the S1 digit reader was replaced. A robot similarity model does not read bumper numbers.

| CSV arm | Job setting `whole_match_models` | Change relative to the current scorer |
|---|---|---|
| base, repeat | standard | S4 for the solve, three-point smoothing, MotionNet for missing positions only |
| vision | appearance | VisionNet replaces S4 in the whole-match gallery. It embeds the same main-camera crops as 64 values instead of 128 |
| replace | learned | VisionNet plus Linker for deciding when to bridge a gap, MotionNet to fill or adjust accepted gaps, protected Refiner in place of three-point smoothing |
| refine | refine | Keep the standard pipeline, then apply protected Refiner to delivered paths. Use pre-correction coordinates for matching live slots and attributing shots |

The fourth configuration was added after the first two comparisons showed some new wrong-team samples. It is an exploratory follow-up. The learned link score competes with alternatives and a no-return option. It can veto an estimate but cannot rename a track. The protected correction falls to zero near other robots and is capped at 0.35 m. [Training, safety limits and earlier frozen replay tests](robot-motion-2026-12-30.md)

## How to interpret the numbers

* Every included run started from the original broadcast. Timing starts at job submission and stops at the final WebSocket result. It includes the clock scan, camera verification, detector tracking, robot and game-piece analysis, final digit reads, whole-match solve, event attribution and replay finalization. Machine provisioning, server boot, downloads and optional HUD rendering are outside that interval.
* Each match ran serially on a single Vast RTX 5090. Different matches could use different machines. The orders varied by match. The scorer and local 4-bit Gemma judge restarted between jobs, and the stored clock scan was cleared. Camera versions, frame numbers, periods, rosters, video fingerprints and the other effective settings were checked within each match. Jobs used detector batch size 1, whole-match evidence reuse, 10 Hz paths, the student-only window reader and a fixed per-match seed for the window pass. The cross-match gallery, event lineup, announcer, height sidecar, deferred HUD and uploads were off.
* Two initial Curie jobs updated camera poses. QM22 adopted new corner calibrations. QM84 also detected a main-camera move. The comparisons use new runs from those corrected poses. An incomplete Hopper 2025 attempt lacked the QM1 camera reference. The replacement series uses the reference and verifies both corners ran. Costs include the setup and discarded work.
* A correct position requires the right team and a one-to-one match to a visible hand label inside the stated radius. Each label represents a quarter-second sample. A wrong team is distinct from a miss. The close-distance check and measured-only rows guard against gains from extra interpolation. Curie QM8 has five labeled robots. The other three tracking matches have six each. These recordings were used for development, including choosing protection thresholds. The new networks were trained on simulations with test teams and events excluded. This is a small test across two games.
* Firing uses separate hand labels on Curie QM22 and QM84. We score whether each team was credited with any hub-bound shot during a labeled second, excluding uncertain seconds. Precision, recall and F1 pool team-seconds. A change in a score credit or an exact launch-time and shooter key across two jobs measures output instability. Only the hand labels test correctness, and they cannot adjudicate every individual ball or score.
* Background worker times overlap the main analysis loop. They include reading projected bumpers as well as embedding crops. A reduction there does not translate directly to wall time. The repeated control shows ordinary variation in timing and asynchronous reader behavior. The samples within each match are correlated.

## Reproduce

Fetch the [experimental models](whole-match-jobs.md#compare-whole-match-models), start the scorer and use a fresh private archive. The wrapper submits a full job using the launcher's normal validation and keeps its replay for rescoring. Camera versions must already be stable. For a full reproduction, restart the scorer and judge and clear the test clock cache between submissions on an isolated machine. The regular local launcher uses its configured window-label seed. The study fixed it to CRC32 of the match key.

```bash
./parallax dev prepare 2026cur_qm8
archive=.parallax-dev/model-comparison
.venv/bin/python -m benchmarks.robot_motion.full_job "$archive" 2026cur_qm8 base
.venv/bin/python -m benchmarks.robot_motion.full_job "$archive" 2026cur_qm8 replace
.venv/bin/python -m benchmarks.robot_motion.full_runs "$archive" "$archive/report" --partial
```

For the complete table, run all five arms on the four position-labeled matches and omit `repeat` on the two firing matches. Omit `--partial` for the final audit. Scoring needs the local footage, hand labels and the reference replay clocks for the firing labels. The separate heading diagnostic uses the local frozen generic RGB checkpoints, camera calibration and reference angle data under `.parallax-dev/heading`.

```bash
.venv/bin/python -m benchmarks.robot_motion.full_runs "$archive" "$archive/report"
.venv/bin/python -m benchmarks.robot_motion.full_heading "$archive" "$archive/report/full_heading.csv"
```
