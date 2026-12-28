# R2 · Full-precision robot detection in batches

28 December 2026 UTC · Parallax `daf000c65` plus the R2 changes · [Tracking tasks](2027-tracking-todo.md) · [Experiments](experiments.md)

**Keep one image per call by default.** Eight at a time is worth trying on a GPU with spare memory when tracking is the bottleneck. Across the four labelled broadcasts it cut robot prediction time by 92.56 s, tracking by 57.36 s (10.2%) and time to the final replay by only 39.7 s (1.3%). Corner tracking needed up to 1.4 GiB more GPU memory. Two misses for 4191 repeated on Hopper QM45. The 2025 Hopper repeat added 2.75 wrong-team seconds overall. Revisit a default change only after checking those failures on more crossings and establishing a consistent wall-time gain.

## Where time went

Each arrow goes from one image to a maximum of eight, in seconds. The two corner cameras are summed. Prediction is elapsed time inside the unified robot model's `predict` calls, including preprocessing and postprocessing. Tracking includes those calls, JPEG reads, person detection, motion, filtering, appearance and track updates. Wall time runs from submission through final labels, solved paths and replay completion. One job ran at a time. Queue throughput was not measured.

| Match | Main prediction | Corner prediction | Main tracking | Corner tracking | All tracking | Full wall |
|---|---:|---:|---:|---:|---:|---:|
| 2026 Hopper QM45 | 16.70 → 8.20 | 62.36 → 42.04 | 57.75 → 45.03 | 94.77 → 76.08 | 152.51 → 121.11 | 915.5 → 905.9 |
| San Diego QM14 | 19.08 → 12.19 | 61.90 → 44.50 | 59.04 → 53.47 | 86.13 → 72.74 | 145.17 → 126.21 | 708.9 → 681.9 |
| Curie QM8 | 21.15 → 11.76 | 56.41 → 42.02 | 55.93 → 48.42 | 87.97 → 79.22 | 143.90 → 127.63 | 823.0 → 872.4 |
| 2025 Hopper QM2 | 18.29 → 11.28 | 45.35 → 36.69 | 52.31 → 54.67 | 69.44 → 76.35 | 121.75 → 131.02 | 589.7 → 537.2 |
| **First four pairs** | **75.22 → 43.43** | **226.02 → 165.25** | **225.03 → 201.59** | **338.31 → 304.39** | **563.33 → 505.97** | **3037.1 → 2997.4** |
| QM45 repeat | 17.07 → 8.11 | 56.89 → 42.48 | 52.81 → 45.51 | 88.96 → 80.73 | 141.76 → 126.24 | 872.4 → 843.8 |
| QM2 repeat | 18.97 → 11.32 | 46.24 → 34.15 | 52.71 → 46.12 | 70.97 → 62.64 | 123.68 → 108.75 | 467.1 → 483.6 |

Across 6,742 main and 7,462 corner images, prediction averaged **11.16 → 6.44 ms/main** and **30.29 → 22.15 ms/corner**. These are in-job averages. The earlier isolated benchmark used medians. Every pair saved prediction time. On QM2, tracking first cost 9.27 s more and then saved 14.93 s in reverse order. Final latency went the other way both times. The small pooled wall gain is within the observed variation.

| Match | Final window labels | Whole-match pass | 2026 floor FUEL | 2026 airborne 60 Hz | Peak main / corner MiB | Peak card MiB |
|---|---:|---:|---:|---:|---:|---:|
| QM45 | 229.29 → 322.29 | 49.60 → 52.31 | 177.89 → 147.53 | 78.25 → 66.54 | 626 / 756 → 1092 / 2185 | 17557 → 17672 |
| QM14 | 138.62 → 118.14 | 48.67 → 49.92 | 135.51 → 137.57 | 29.93 → 29.90 | 862 / 927 → 1396 / 2356 | 17764 → 17810 |
| QM8 | 240.95 → 273.36 | 52.75 → 54.24 | 138.75 → 144.59 | 49.94 → 50.93 | 946 / 1011 → 1465 / 2349 | 17733 → 17741 |
| QM2 | 183.86 → 159.41 | 48.54 → 45.27 | — | — | 909 / 1022 → 1436 / 2329 | 17988 → 17921 |
| QM45 repeat | 270.96 → 231.61 | 53.71 → 52.29 | 141.62 → 145.46 | 65.64 → 68.44 | 807 / 908 → 1176 / 2262 | 17905 → 17903 |
| QM2 repeat | 154.26 → 184.54 | 46.95 → 48.78 | — | — | 771 / 884 → 1390 / 2259 | 17861 → 17861 |

The 2026 counters can overlap other analysis. Do not add them to wall time. Window labels alone varied by +93 s on the first QM45 pair and −39 s on its repeat. Reader startup and requests can vary independently of detector speed. Peak main and corner are PyTorch allocated memory in the scorer process during each view, taking the larger corner peak. [Card samples](../deploy/runpod/pod_job.py) every two seconds include the local judge, desktop and other processes and can miss short peaks.

## Which boxes changed?

Compare the [archive](../web/field/detection_archive.py) of full-resolution robot boxes entering tracking after motion, field and roster filters. Require identical view, local index and source frame. Match one-to-one within color (including unknown), maximizing the number with intersection over union ≥0.90, then total overlap. A color change or large shift can count on both unmatched sides. Among pairs, count any coordinate change and those with at least one edge moving more than one pixel.

| View | Boxes 1 → 8 | Paired | Any change | >1 px | Only at 1 / only at 8 |
|---|---:|---:|---:|---:|---:|
| QM45 main | 8551 → 8550 | 8547 | 8543 | 6 | 4 / 3 |
| QM45 corners | 5315 → 5318 | 5312 | 5307 | 3 | 3 / 6 |
| QM14 main | 8856 → 8856 | 8855 | 8851 | 5 | 1 / 1 |
| QM14 corners | 2116 → 2115 | 2108 | 2106 | 2 | 8 / 7 |
| QM8 main | 6441 → 6441 | 6438 | 6436 | 2 | 3 / 3 |
| QM8 corners | 5217 → 5217 | 5212 | 5201 | 6 | 5 / 5 |
| QM2 main | 6535 → 6535 | 6534 | 6529 | 16 | 1 / 1 |
| QM2 corners | 2785 → 2782 | 2780 | 2779 | 0 | 5 / 2 |
| **First four pairs** | **45816 → 45814** | **45786** | **45752** | **40** | **30 / 28** |

Only 77 of 14,204 view frames had an unmatched box or a paired edge shift over 1 px. At Curie frame 9792 a main box went from unknown to red with barely any movement. The largest paired shift was 15.97 px on the left corner at frame 9756. On both Hopper matches, each batch size reproduced its own detection archive byte for byte in reverse order. Final paths still varied.

## Final paths

The [scorer](../web/field/gt_scoring.py) assigns visible hand samples one-to-one at each radius independently. Curie has five hand tracks, the others six. Wrong-team time is 0.25 robot-seconds per wrong assignment at 1 m. A miss has no assignment within 1 m. **All rows had zero blanks** (nearby but unnamed). Repeats use the same footage and are excluded from totals.

| Delivered replay including estimates | Samples | Correct ≤1 m | Correct ≤0.5 m | Wrong seconds | Misses |
|---|---:|---:|---:|---:|---:|
| QM45 | 3436 | 3368 → 3369 | 2854 → 2856 | 2.75 → 2.50 | 57 → 57 |
| QM14 | 3336 | 3324 → 3324 | 3119 → 3119 | 0 → 0 | 12 → 12 |
| QM8 | 3085 | 2745 → 2746 | 2227 → 2231 | 18.25 → 18.50 | 267 → 265 |
| QM2 | 2960 | 2884 → 2886 | 2661 → 2663 | 2.50 → 2.00 | 66 → 66 |
| **First four pairs** | **12817** | **12321 → 12325** | **10861 → 10869** | **23.50 → 23.00** | **402 → 400** |
| QM45 repeat | 3436 | 3368 → 3369 | 2855 → 2856 | 2.75 → 2.50 | 57 → 57 |
| QM2 repeat | 2960 | 2887 → 2881 | 2663 → 2664 | 1.75 → 4.50 | 66 → 61 |

| Measured solver positions only | Samples | Correct ≤1 m | Correct ≤0.5 m | Wrong seconds | Misses |
|---|---:|---:|---:|---:|---:|
| QM45 | 3436 | 3227 → 3229 | 2776 → 2778 | 2.25 → 2.25 | 200 → 198 |
| QM14 | 3336 | 3271 → 3272 | 3068 → 3069 | 0 → 0 | 65 → 64 |
| QM8 | 3085 | 2551 → 2551 | 2113 → 2114 | 15.00 → 14.75 | 474 → 475 |
| QM2 | 2960 | 2807 → 2810 | 2608 → 2610 | 1.50 → 1.25 | 147 → 145 |
| **First four pairs** | **12817** | **11856 → 11862** | **10565 → 10571** | **18.75 → 18.25** | **886 → 882** |
| QM45 repeat | 3436 | 3226 → 3227 | 2777 → 2777 | 2.25 → 2.25 | 201 → 200 |
| QM2 repeat | 2960 | 2809 → 2810 | 2608 → 2609 | 0.75 → 1.50 | 148 → 144 |

### Regression review at 1 m

- **QM45.** On both trials 4191 missed at source frames 5956 and 5971. The baseline followed fused observations near (8.0, 4.2) m. The batch followed panel observations near (5.3, 5.8) m, over 3 m from the hand track. Both counts are measured. The batch recovered 6639 at 9856 and 9863 and corrected 401 at 9569 through an estimate. No new wrong names.
- **QM14.** All delivered outcomes matched at both radii. Team 2984 stayed correct at 8016. One extra measurement for 9615 at 6938 replaced a gap.
- **QM8.** Seven newly wrong samples and six fixes. The hand track for 2637 matched 9066 at 10125, 10139, 10171, 10185 and 10199. At 10139 the same 2637 panel position was present, but a closer fused 9066 won the assignment. Only 10139 and 10199 were also wrong without estimates. Team 9066 has no hand track, so these assignments alone cannot prove an identity swap. At 2579, 2724 matched 9066. At 10200, 3128 went from missed to matched to 2637. Both depended on estimates. Team 3128 also missed at 10245. The 6497 → 2724 error at 8595 remained in both runs.
- **QM2.** Both trials recovered 2470 at 4495 and corrected 7421 at 4503. At 4488 a wrong 2470 became a miss. Only on the repeat, 51 matched 10224 on 13 samples from 4885–4975 (eight previously correct, five missed). Four remained wrong without estimates. At 4908 a 10224 panel observation replaced an estimated 51. The unchanged same-arm boxes and [earlier lineup trials](lineup-comparisons-2026-12-28.md) make attribution to batching alone unsafe.

## Reproduction and checks

Use the [launcher protocol](whole-match-jobs.md#reproduce-a-paired-run) on an RTX 3090 with one job and one camera worker, Balanced 10 fps, half-scale JPEGs, corner stride 2, motion gating on at 0.12, local 4-bit Gemma 4 E4B with the v3 adapter, S1 window digits and S4 appearance. The server reported `detector_batch_size=1` from the code default. Main used YOLO26l at 960 and corners RT-DETR-l at 1024. Both ran FP32.

```bash
FRC_JUDGE_4BIT=1 FRC_JUDGE_START_TIMEOUT=480 ROBORECON_AUTO_PUSH=0 \
  ./parallax start --reader local --mode balanced --workers 1 --jobs 1
```

In another terminal, use fresh names. Run `2026hop_qm45`, `2026casnd_qm14`, `2026cur_qm8` and `2025hop_qm2` in order. Repeat both Hopper pairs with 8 first.

```bash
m=2026hop_qm45
a=r2-$m-b1
b=r2-$m-b8
cfg='{"tracking_backend":"detector","whole_match":true,"gallery_enabled":false,"event_lineup":false,"announcer":false,"robot_height_sidecar":false,"hud_post_render":false}'
./parallax dev run "$m" --name "$a" --config-json "${cfg%\}},\"detector_batch_size\":1}"
./parallax dev run "$m" --name "$b" --config-json "${cfg%\}},\"detector_batch_size\":8}"
./parallax dev compare "$a" "$b"
./parallax dev compare "$a" "$b" --whole-match
./parallax dev compare "$a" "$b" --whole-match --measured-only
```

- The [batch iterator](../web/field/detector_batch.py) binds one model and input size per camera slice. It splits on JPEG shape or confidence floor and flushes the tail without padding. The first frame has no motion pair. The [cascade](../web/app.py) and [tracker](../web/field/mask_tracker.py) consume predictions in frame order. Person detection stays scalar. Legacy split models and SAM use the original path.
- A temporary probe counted model calls, checked that the predictor never entered FP16, timed `predict` with `perf_counter` and reset/read CUDA peak allocation around each view. These timers include host work without an extra GPU synchronization. Ordinary runs retain per-view tracking times. Calls fell from 14,204 to 1,793, including tails of 1, 2, 4, 6 and 7. After the runs, removing the deprecated `half=False` argument to match the scalar default gave identical FP32 predictions on 11 images per model (196 boxes).
- All 12 counted WebSockets completed. Replays reported detector tracking, complete whole-match solves, `summary.path_source=whole_match`, no stops, degradation, live or final reader errors, digit fallback or partial lineup pass. An interrupted QM14 baseline was stopped and replaced before comparison. Only batch size differed in resolved settings. Each pair matched recording fingerprint, roster, calibration versions, orientation, processing ranges and source frames (1717, 1707, 1707, 1611 respectively). Hand labels aligned by fingerprint except QM14, which used the auto start at frame 450 in both runs.
- For the audit, use [score_replay](../scripts/score_ground_truth.py) with `details=True` at 1 and 0.5 m. Join processed visible samples on hand team and frame. Compare delivered, whole-match and measured-only assignments separately. Inspect bracketing solver frames for source and measurement state. The delivered table uses replay assignments, including the small differences from raw solver output on QM45.
- The [batch tests](../tests/field/test_detector_batch.py) and [wiring checks](../tests/test_selective_wiring.py) cover camera slices, shape changes, consecutive motion pairs, short tails, missing images, result count, embedding and step order. Cancellation before inference, during a mocked call and after three updates discarded unused work. An in-flight call can still finish. Layout switches were tested with fixtures. The focused suite passed 245 tests. `bash tests/cpu.sh` passed 818 with one deselected.
