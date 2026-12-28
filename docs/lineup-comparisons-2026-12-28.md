# R1 · Skipping routine Gemma lineup comparisons

28 December 2026 UTC · Parallax `16737b0ee` · [Experiment list](experiments.md) · [Tracking tasks](2027-tracking-todo.md)

**Keep lineup comparisons enabled by default.** Skipping them saved 97–403 seconds per full match and eliminated all 796 lineup requests in the first four pairs. The delivered replay lost only two correct samples within 1 m out of 12,817, but wrong-team time rose from 23.50 to 25.75 robot-seconds. On both 2025 Hopper trials, skipping comparisons extended a run of wrong names for team 51. Use the override for speed experiments where those errors can be reviewed. Revisit a targeted comparison after ambiguous joins on fresh footage.

## Time and reader work

Each arrow goes from the launcher baseline (0.90) to the per-job override (1.01), including repeats run in reverse order. Times are seconds. Wall time runs from submission through final labels, solved paths and the completed replay. One match ran at a time. These are latency measurements, with no queue throughput or HUD render.

| Match | Window labels | Whole-match pass | Full wall | Wall saved | Lineup requests | Windows named by lineup |
|---|---:|---:|---:|---:|---:|---:|
| 2026 Hopper QM45 | 312.46 → 37.32 | 49.69 → 49.65 | 1073.7 → 670.7 | 403.0 | 260 → 0 | 70 → 0 |
| San Diego QM14 | 120.38 → 30.09 | 51.67 → 51.38 | 674.7 → 577.6 | 97.1 | 118 → 0 | 66 → 0 |
| Curie QM8 | 265.94 → 44.38 | 57.52 → 56.80 | 842.2 → 624.9 | 217.3 | 253 → 0 | 28 → 0 |
| 2025 Hopper QM2 | 179.02 → 40.57 | 47.94 → 47.14 | 484.2 → 384.3 | 99.9 | 165 → 0 | 71 → 0 |
| **First four pairs** | **877.80 → 152.36** | **206.82 → 204.97** | **3074.8 → 2257.5** | **817.3** | **796 → 0** | **235 → 0** |
| QM45 repeat | 248.47 → 25.09 | 53.55 → 52.41 | 825.1 → 622.2 | 202.9 | 266 → 0 | 77 → 0 |
| QM2 repeat | 157.83 → 52.56 | 49.10 → 46.89 | 479.4 → 374.2 | 105.2 | 165 → 0 | 76 → 0 |

The first four pairs saved 26.6% overall, including 725.44 s in window labels. [Finalization](../web/app.py) starts the local judge before the [lineup guard](../web/field/window_labels.py) runs. Both arms still paid for startup. On QM45 the first live and final loads took 112.3 and 90.8 s at baseline versus 38.6 and 21.7 s with the override. On the repeat those loads took 7.3 and 21.8 s versus 7.3 and 7.8 s. The **203 s** repeat saving is a better guide for a warm QM45 run. Neither difference isolates inference time.

| Match | Live judge requests | S1 windows named | Projected panels / S4 vectors in each run | Detector s | 2026 floor fuel s | 2026 airborne 60 Hz s |
|---|---:|---:|---:|---:|---:|---:|
| 2026 Hopper QM45 | 278 → 268 | 199 → 199 | 12,783 / 8,548 | 153.19 → 141.63 | 180.18 → 152.48 | 76.38 → 65.66 |
| San Diego QM14 | 160 → 162 | 237 → 237 | 9,738 / 8,854 | 140.42 → 140.45 | 135.78 → 143.18 | 35.16 → 30.98 |
| Curie QM8 | 311 → 312 | 181 → 181 | 8,983 / 6,427 | 145.12 → 145.06 | 137.35 → 141.47 | 48.29 → 44.68 |
| 2025 Hopper QM2 | 166 → 167 | 209 → 207 | 10,829 / 6,527 | 124.13 → 123.06 | — | — |
| QM45 repeat | 281 → 269 | 198 → 199 | 12,783 / 8,548 | 142.89 → 144.38 | 142.55 → 152.43 | 66.70 → 65.77 |
| QM2 repeat | 171 → 170 | 207 → 207 | 10,829 / 6,527 | 122.48 → 122.39 | — | — |

The 2026 counters are inside analysis and can overlap other work. Do not add them to wall time. Across the first four pairs, live requests varied from 915 to 909. Including lineup requests, the total fell from 1,711 to 909. The six fewer live requests cannot be credited to a later stage. S1 handled all window digits with zero judge digit calls. Five or six reference rows were available in every run. The override skipped comparisons even with those rows available.

## Accuracy on visible hand labels

The [evaluator](../web/field/gt_scoring.py) matches positions one-to-one at each radius independently. Counts use the same processed, visible hand samples in both arms. Wrong counts, robot-seconds and misses use 1 m. Each wrong sample counts for 0.25 s. A blank is a nearby robot without a name. **Every row had zero blanks.** A miss has no match in range. Curie has five hand tracks, the others six.

| Delivered replay, including estimates | Samples | Correct ≤1 m | Correct ≤0.5 m | Wrong | Wrong seconds | Misses |
|---|---:|---:|---:|---:|---:|---:|
| 2026 Hopper QM45 | 3,436 | 3,368 → 3,368 | 2,855 → 2,854 | 11 → 11 | 2.75 → 2.75 | 57 → 57 |
| San Diego QM14 | 3,336 | 3,323 → 3,324 | 3,118 → 3,119 | 1 → 0 | 0.25 → 0 | 12 → 12 |
| Curie QM8 | 3,085 | 2,746 → 2,746 | 2,228 → 2,231 | 72 → 73 | 18.00 → 18.25 | 267 → 266 |
| 2025 Hopper QM2 | 2,960 | 2,884 → 2,881 | 2,661 → 2,664 | 10 → 19 | 2.50 → 4.75 | 66 → 60 |
| **First four pairs** | **12,817** | **12,321 → 12,319** | **10,862 → 10,868** | **94 → 103** | **23.50 → 25.75** | **402 → 395** |
| QM45 repeat | 3,436 | 3,368 → 3,368 | 2,854 → 2,854 | 11 → 11 | 2.75 → 2.75 | 57 → 57 |
| QM2 repeat | 2,960 | 2,876 → 2,881 | 2,658 → 2,664 | 21 → 19 | 5.25 → 4.75 | 63 → 60 |

| Measured solver paths only | Samples | Correct ≤1 m | Correct ≤0.5 m | Wrong | Wrong seconds | Misses |
|---|---:|---:|---:|---:|---:|---:|
| 2026 Hopper QM45 | 3,436 | 3,229 → 3,228 | 2,778 → 2,775 | 9 → 9 | 2.25 → 2.25 | 198 → 199 |
| San Diego QM14 | 3,336 | 3,270 → 3,271 | 3,067 → 3,068 | 1 → 0 | 0.25 → 0 | 65 → 65 |
| Curie QM8 | 3,085 | 2,550 → 2,549 | 2,112 → 2,112 | 60 → 59 | 15.00 → 14.75 | 475 → 477 |
| 2025 Hopper QM2 | 2,960 | 2,806 → 2,811 | 2,607 → 2,609 | 6 → 6 | 1.50 → 1.50 | 148 → 143 |
| **First four pairs** | **12,817** | **11,855 → 11,859** | **10,564 → 10,564** | **76 → 74** | **19.00 → 18.50** | **886 → 884** |
| QM45 repeat | 3,436 | 3,229 → 3,228 | 2,778 → 2,775 | 9 → 9 | 2.25 → 2.25 | 198 → 199 |
| QM2 repeat | 2,960 | 2,804 → 2,811 | 2,606 → 2,609 | 13 → 6 | 3.25 → 1.50 | 143 → 143 |

The solver output with estimates agreed with the delivered outcomes except on QM45. In both arms of both pairs, the solver counted one extra correct at 1 m (401 at frame 3644) and two extra at 0.5 m (1259 at 3375 and 238 at 6765), replacing misses. No wrong-name differences resulted. Use the delivered counts for replay quality.

## Every newly wrong interval

These are source frames where the baseline was correct or missed and the candidate assigned a different team at 1 m. The first four pairs introduced 15 wrong samples and removed six, a net increase of nine. Times are sampled robot-seconds, not continuous swap durations.

| Recording | Hand team → candidate | Newly wrong frames | Baseline | New wrong time |
|---|---|---|---|---:|
| Curie QM8 | 2724 → 9066 | 2219, 2235 | Both correct | 0.50 s |
| 2025 Hopper QM2, both pairs | 2080 → 7421 | 3117 | Correct | 0.25 s each |
| 2025 Hopper QM2, first pair | 51 → 10224 | 4893, 4901, 4907, 4915, 4923, 4931, 4937, 4945, 4953, 4961, 4967, 4975 | Seven correct, then five misses | 3.00 s |
| 2025 Hopper QM2, repeat | 51 → 10224 | 4893, 4901, 4907, 4915 | Four correct | 1.00 s |

- **Curie.** At 2219 and 2235 the measured 9066 path beat the 2724 estimate by 1.03 cm and 0.33 cm in distance to the hand point. Both measured-only runs already scored 9066 there. Both delivered runs were wrong at 2250 and correct at 2264. The small margins and missing sixth hand track limit what can be inferred about a physical swap. At **8595**, the baseline missed 2724 and named 6497 as 2724. The candidate assigned the fused observation to 6497 (0.41 m) and recovered 2724 by estimation (0.08 m). Without estimates both missed 2724. The candidate lost measured hits for 2724 at 3945 and 6497 at 8640.
- **2025 Hopper.** At 3117 the 7421 estimate was 0.497 m from 2080, narrowly closer than measured 2080 at 0.507 m. At 4885 both arms already called 51 by 10224. Both candidates continued through 4975. The repeat baseline also made that error from 4923 through 4975. At 4983 both missed. The **only newly wrong measured** samples were 51 → 10224 at 4967 and 4975 in the first pair. At 0.5 m the new delivered errors were confined to the same Curie points, 3117 in both QM2 pairs and 4975 in the first QM2 pair. Only 4975 was newly wrong measured at 0.5 m. The candidate fixed 51 at 4871 and 4877, fixed 7421 at 4503 and turned its wrong name at 4488 into a miss. The repeat also fixed 10224 at 4699–4714, reversing the net wrong-time result.
- **San Diego.** At **8016** both runs found 2984 by estimation at 0.591 m. Both missed when restricted to measurements. The earlier SAM trace's 2984 → 8891 error did not recur. At 8063 the candidate corrected 9615 from 8891 with a measured position 0.248 m away.
- **2026 Hopper.** No delivered 1 m outcome changed in either pair. Both candidates lost measured hits for 1259 at 8175 and 8189 and 4191 at 5219, offset by two recovered measurements in each pair. At 0.5 m the delivered replay lost 1259 at 8189 in both pairs and 3360 in the first, and gained 238 at 10125 in both.

## Reproduction and checks

Run the [paired protocol](whole-match-jobs.md#reproduce-a-paired-run) sequentially with an RTX 3090, Balanced at 10 fps, one camera worker, one job and the local 4-bit Gemma 4 E4B judge with the v3 adapter. Leave 2026 analysis on. The server reported 0.90 from the launch environment. Keep the cross-match gallery and event anchors off so a baseline cannot teach its candidate.

```bash
FRC_JUDGE_4BIT=1 FRC_JUDGE_START_TIMEOUT=480 ROBORECON_AUTO_PUSH=0 ./parallax start --reader local --mode balanced --workers 1 --jobs 1
```

In a second terminal with the reference videos and calibrations ready, use fresh names for repeats. Run in order with `2026hop_qm45`, `2026casnd_qm14`, `2026cur_qm8` and `2025hop_qm2`. Repeat the two Hopper pairs candidate first.

```bash
m=2026hop_qm45
a=r1-$m-base
b=r1-$m-skip
cfg='{"tracking_backend":"detector","whole_match":true,"gallery_enabled":false,"event_lineup":false,"announcer":false,"robot_height_sidecar":false,"hud_post_render":false}'
./parallax dev run "$m" --name "$a" --config-json "$cfg"
./parallax dev run "$m" --name "$b" --config-json "${cfg%\}},\"window_labels_lineup_min_p\":1.01}"
./parallax dev compare "$a" "$b"
./parallax dev compare "$a" "$b" --whole-match
./parallax dev compare "$a" "$b" --whole-match --measured-only
```

For the interval audit, call [score_replay](../scripts/score_ground_truth.py) with `details=True` for each replay at `match_radius_m=1.0` and `0.5`. Repeat with `whole_match=True` and with both `whole_match=True, measured_only=True`. Join processed visible samples by hand team and frame, then compare the assigned team, including unmatched points. Check the bracketing solver rows for measurement state and source.

All 12 WebSockets completed. Saved summaries showed `tracking_backend_used=detector`, `whole_match.status=complete`, `path_source=whole_match`, no stops or degradation warnings, no live or final reader errors, no S1 fallback and no partial lineup pass. Only `window_labels_lineup_min_p` differed in resolved settings. Each pair matched on recording fingerprint, roster, main and both corner versions, orientation, ranges and source grid (1,717 / 1,707 / 1,707 / 1,611 frames in run order). Hand labels aligned by fingerprint except San Diego, where both autonomous starts were frame 450. No forced alignment.

The Hopper repeats use the same footage and are excluded from pooled results. Live reads, S1 windows and job-seeded lineup order can vary. QM2 baseline wrong time ranged from 2.50 to 5.25 s against 4.75 s in both candidates. These trials establish a speed gain and identify specific failure cases. They do not establish a consistent accuracy gain or loss on new matches.

`bash tests/cpu.sh` passed 811 tests with one deselected. The native window-label, whole-match, delivery and scoring checks passed 166 tests.
