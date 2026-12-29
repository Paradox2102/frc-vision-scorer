# R3 · Reusing analysis frames for whole-match evidence

28–29 December 2026 UTC · Parallax `b61fe30a0` plus R3 · [Tracking tasks](2027-tracking-todo.md)

**Background reuse is now the default for whole-match jobs.** Three full-camera RTX 4090 comparisons saved 71.0 s across 2,034.3 s (3.5%). Correct team within 1 m fell by two of 9,857 visible hand samples. The decision accepts that small change for cumulative time savings. Set `whole_match_reuse=false` per job or `WHOLE_MATCH_REUSE=0` at launch for the original pass.

## Shared default decision

The trial used a verified Vast.ai RTX 4090, Ryzen 5 5600, one job and one camera worker at a time, Balanced 10 Hz, FP32 batch one, 4-bit local Gemma and the same configuration as the local experiment. Only reuse changed within a pair. The worker ran first on San Diego and Curie. Baseline ran first on both Hopper trials. One pair per broadcast on this hardware gives a directional estimate. It does not establish repeatability or queue throughput. A local 2026 Hopper job stopped before completion and is excluded.

All eight final WebSockets completed with detector tracking, whole-match paths, no reader errors, no partial lineup and no fallback. Every worker run reported `reused=true`. Video fingerprints, rosters, calibration selections, camera orientations, source grids and evidence counts matched within each pair. The cloud runs checked counts only. Exact comparison of the arrays was a separate local test.

### Wall time and memory

Original → background worker. Times in seconds. VRAM covers the entire card. RSS samples the scorer process at one-second intervals. Both peaks are in MiB.

| Broadcast | Analysis | Finalization | Sum | Wall | VRAM | RSS |
|---|---:|---:|---:|---:|---:|---:|
| San Diego QM14 | 229.79 → 282.16 | 51.92 → 1.97 | 281.71 → 284.13 | 585.3 → 628.2 | 12603 → 12583 | 3860 → 3480 |
| Hopper QM45 | 318.60 → 312.76 | 55.82 → 0.76 | 374.42 → 313.52 | 755.9 → 675.8 | 12605 → 12583 | 4327 → 4537 |
| Curie QM8 | 260.11 → 270.85 | 61.98 → 1.40 | 322.09 → 272.25 | 693.1 → 659.3 | 12605 → 12585 | 4822 → 4856 |
| 2025 Hopper QM2, main only | 79.07 → 91.72 | 39.65 → 1.64 | 118.72 → 93.36 | 364.5 → 330.9 | 12475 → 12475 | 4862 → 4915 |

Analysis plus finalization fell from 978.22 to 869.90 s across the three 2026 matches. Inside analysis, floor FUEL rose from 176.90 to 211.52 s and high-rate airborne processing rose from 168.46 to 172.74 s. These counters include waits. San Diego ran first on a fresh server. Its combined stages slowed by 2.42 s and the complete job by 42.9 s. Startup and other stages confound the comparison. The largest observed process memory increase was 210 MiB.

The rental lacked the 2025 Hopper QM1 reference video. Both QM2 runs dropped both corner views after tag checks failed. Their matched main-only comparison saved 33.6 s. Exclude it from the full-camera totals and use the local QM2 results below for three-view accuracy. Across all four pairs wall time was 2,398.8 → 2,294.2 s.

### Hand labels and crossings

Cells give correct samples / wrong-team seconds / missed samples. No blanks. Delivered results include estimates. The 2026 delivered totals within 1 m were 9,449 → 9,447 correct and 17.75 → 18.00 wrong-team seconds. Measured-only correct samples fell from 9,060 to 9,050. The worker supplied 26,232 measured positions and 3,228 estimates against 26,257 and 3,197 in the baseline.

| Broadcast | Visible | Delivered 1 m | Delivered 0.5 m | Measured 1 m | Measured 0.5 m |
|---|---:|---|---|---|---|
| San Diego QM14 | 3336 | 3324 / 0 / 12 both | 3119 / 0 / 217 both | 3273 / 0 / 63 both | 3070 / 0 / 266 both |
| Hopper QM45 | 3436 | 3369 / 2.50 / 57 → 3369 / 2.25 / 58 | 2852 / 2 / 576 → 2855 / 1.75 / 574 | 3227 / 2.25 / 200 → 3224 / 1.50 / 206 | 2774 / 1.50 / 656 → 2774 / 1 / 658 |
| Curie QM8 | 3085 | 2756 / 15.25 / 268 → 2754 / 15.75 / 268 | 2244 / 10.25 / 800 → 2244 / 10.50 / 799 | 2560 / 12.50 / 475 → 2553 / 12.50 / 482 | 2125 / 9.25 / 923 → 2119 / 9.25 / 929 |
| 2025 Hopper QM2, main only | 2960 | 2520 / 7.50 / 410 → 2523 / 4 / 421 | 2310 / 3 / 638 → 2309 / 2.50 / 641 | 2433 / 6 / 503 → 2431 / 4.75 / 510 | 2247 / 3.25 / 700 → 2246 / 3 / 702 |

- On QM45 the worker recovered 401 and 238 around frame 9570. Team 4191 followed projected panels instead of the fused track at 5946–5982, missing hand samples 5956 and 5971. This also happened in R2 with batching. Here both trials used batch size one.
- On QM8 an estimated 9066 displaced 3128 at 4874 and 2724 at 5009 in the hand matching. At 4872 the worker placed 9066 about 0.55 m from measured 3128. Inspect this interval and the 4191 crossing when testing identity recovery.
- On main-only QM2 the worker corrected two 2080 → 7421 errors and shortened the 51 → 10224 error. Six previously correct samples for 51 became misses between 4751 and 4877.

## Earlier local experiments

**Original synchronous comparison.** Removing one full video pass preserved every projected panel and appearance vector. Collecting that evidence during analysis took **235.79 s versus 194.82 s** across the four broadcasts, 21% longer. Analysis plus whole-match finalization rose from 1,242.21 to 1,266.03 s. The first four jobs with reuse finished 150.9 s sooner in aggregate, but other stages varied by more than the saving. The 2025 job slowed down in both orders. This motivated moving evidence collection off the analysis thread.

## What can be shared

- [Analysis](../web/app.py) scans the clock and checks camera alignment, exports oriented view crops to scaled JPEGs in one sequential pass, then tracks each view from JPEGs. Boundary prompts can read native pixels separately. The analysis loop seeks to the first processing frame and reads through the last, including gaps. Prefetch can decode independently. View masks, top cropping, half-scale appearance inputs and live number crops make those outputs unsuitable as native whole-match inputs.
- [Window labels](../web/field/window_labels.py) select main-view frames after tracking. They crop projected tiles, optionally deinterlace, read digits and compare lineups. Their tiles cannot replace full camera panels. [Whole-match preparation](../web/field/hindsight/job.py) already shares a single sequential pass between S1 and S4. Re-reading the entire broadcast to recover the same native analysis frames was the largest common operation we could remove without changing model inputs. The solve itself took about a second.
- The experiment copies the oriented composite at the fused snapshot, before HUD writes. It checks native shape, increasing source indices and the decoder's next position, then checks the complete frame sequence and roster before delivery. Both routes use the same active camera slices, crop rectangles and per-frame calibrations. [S1](../web/field/hindsight/panel_reader.py) detects on stretched even rows and deinterlaces padded original panel crops. [S4](../web/students/s4_embedder.py) crops native main boxes and applies its own field deinterlacing. Neither uses tracker JPEGs.
- Synchronous batches hold at most eight composites (47.5 MiB at 1080p) and 128 detached robot crops. Only compact evidence accumulates. A failed or incomplete collection falls back to the original video pass. Partial jobs skip solving. The experiment moves model work into the tracking loop and can change the timing of asynchronous reads.

## Single-job costs with synchronous reuse

Original → reuse, seconds unless indicated. Preparation includes the candidate's in-loop collection and tail flush. Finalization includes preparation remaining after labels, solve and delivery. **Do not add preparation to the loop and finalization**. Wall runs from submission through the final WebSocket result. Memory is sampled peak whole-card VRAM including the judge and desktop, and scorer process RSS at 1 Hz, in MiB. Sampling can miss brief peaks. Queue throughput was not tested.

| Broadcast | Preparation | Analysis loop | Finalization | Window labels | Full wall | VRAM | RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hopper QM45 | 48.51 → 58.79 | 386.38 → 423.12 | 49.82 → 1.27 | 230.84 → 259.42 | 968.7 → 893.8 | 17548 → 17566 | 2738 → 2661 |
| San Diego QM14 | 48.40 → 55.93 | 271.71 → 340.97 | 50.12 → 1.54 | 175.08 → 136.09 | 711.0 → 686.2 | 17652 → 17668 | 2623 → 2685 |
| Curie QM8 | 52.45 → 59.02 | 301.88 → 351.42 | 53.66 → 1.30 | 285.52 → 242.27 | 886.4 → 810.7 | 17740 → 17722 | 2649 → 2820 |
| 2025 Hopper QM2 | 45.47 → 62.04 | 81.87 → 144.70 | 46.77 → 1.71 | 177.45 → 155.60 | 486.9 → 511.4 | 17949 → 17889 | 2925 → 2987 |
| QM2 repeat, reuse first | 45.82 → 62.21 | 84.40 → 147.89 | 47.46 → 1.52 | 152.31 → 207.76 | 459.4 → 549.9 | 17815 → 17839 | 2762 → 2724 |

First four wall totals were 3,053.0 → 2,902.1 s. The 2026-only floor FUEL and high-rate airborne counters inside analysis summed to 255.18 → 241.39 s, 163.88 → 174.12 s and 186.51 → 179.91 s respectively. Both were zero on QM2. These counters can include waits and do not isolate GPU cost.

## Evidence and paths

All five pairs had identical snapshots including slot assignments, embedding keys and vectors (exact NumPy equality), and projected panel records including confidence and location. Re-solving with baseline frames and labels and swapping only the evidence returned identical path frames in every pair. Independent live jobs produced different paths. The fixed-input check isolates evidence equivalence but cannot rule out effects of scheduling on live labels.

| Broadcast | Source samples | Panels | S4 vectors | Measured positions | Estimated positions |
|---|---:|---:|---:|---:|---:|
| Hopper QM45 | 1717 | 12783 | 8548 | 9435 → 9440 | 854 → 849 |
| San Diego QM14 | 1707 | 9738 | 8854 | 9176 → 9186 | 663 → 658 |
| Curie QM8 | 1707 | 8983 | 6427 | 7646 → 7647 | 1698 → 1700 |
| 2025 Hopper QM2 | 1611 | 10829 | 6527 | 7982 → 7990 | 801 → 837 |
| QM2 repeat | 1611 | 10829 | 6527 | 7988 → 7992 | 828 → 824 |

Each cell below gives **correct samples / wrong-team seconds / missed samples**. Blanks were zero throughout. Each visible hand sample counts for 0.25 s. Delivered paths include estimates. Measured-only scoring removes estimates before matching. Curie has five hand tracks.

| Broadcast | Visible | Delivered 1 m | Delivered 0.5 m | Measured 1 m | Measured 0.5 m |
|---|---:|---|---|---|---|
| Hopper QM45 | 3436 | 3368 / 2.75 / 57 → 3369 / 2.50 / 57 | 2855 / 2.25 / 572 → 2857 / 2 / 571 | 3227 / 2.25 / 200 → 3229 / 2.25 / 198 | 2777 / 1.75 / 652 → 2779 / 1.75 / 650 |
| San Diego QM14 | 3336 | 3324 / 0 / 12 both | 3119 / 0 / 217 both | 3271 / 0 / 65 both | 3068 / 0 / 268 both |
| Curie QM8 | 3085 | 2745 / 17.50 / 270 → 2746 / 18.25 / 266 | 2231 / 12.75 / 803 → 2231 / 13 / 802 | 2553 / 14.25 / 475 → 2548 / 14.75 / 478 | 2115 / 11 / 926 → 2111 / 11.50 / 928 |
| 2025 Hopper QM2 | 2960 | 2883 / 1.75 / 70 → 2877 / 5.50 / 61 | 2662 / 1.25 / 293 → 2662 / 2 / 290 | 2804 / 0.75 / 153 → 2804 / 2.50 / 146 | 2606 / 0.75 / 351 → 2605 / 1.50 / 349 |
| QM2 repeat | 2960 | 2871 / 6.50 / 63 → 2879 / 5 / 61 | 2655 / 3 / 293 → 2662 / 1.50 / 292 | 2799 / 3 / 149 → 2808 / 1.75 / 145 | 2599 / 2.25 / 352 → 2608 / 1 / 348 |

### Review of live disagreements

- QM45 corrected 401 at source frame 9569. At 3360, 1259 changed from an estimate 0.44 m away to a panel measurement 0.93 m away, losing the tighter match. QM14 had no changed hand assignments.
- QM8 newly matched 2724 to 9066 at 2219, 2235, 4920 and 5100. Around 2220 an estimated 2724 nearly coincided with measured 9066. At 4964, 2637 changed from one wrong name to another (6773 → 3128). At 6450, 2724 missed the tighter cutoff by 0.048 m. At 8595 both 2724 and 6497 recovered.
- QM2 added 15 wrong samples for 51 → 10224 over 4871–4975. Ten were previously correct and five were misses. Around 4872 both candidate positions were estimates. In the repeat both arms made that error 13 times in this interval. Reuse cleared six 51 → 5985 errors over 4699–4736. The first pair's identity loss did not repeat.

## Background worker follow-up

The current `whole_match_reuse=true` implementation runs the same collection on one job-local worker. While it processes one batch, analysis can fill the next eight frames. At the next batch boundary, analysis waits for the previous result before submitting more. This bounds the native queue at 16 composites (94.9 MiB at 1080p) plus the same 128 detached crops. The worker preserves sample order and flushes the last partial batch before finalization. If it fails, the scorer releases the models and decodes from video. The [job guide](whole-match-jobs.md#background-evidence-reuse) describes how to interpret the overlapping timers.

### 2025 Hopper QM2, 29 December UTC

One new run used the same settings, source, orientation, roster, calibration, frame grid and local reader as the two prior baselines, with only reuse enabled. The 2025 match isolates this change from 2026 FUEL processing. The final WebSocket completed with detector tracking, `path_source=whole_match`, `reused=true`, no reader errors, no partial lineup and no fallback. All 1,611 snapshots, 10,829 projected panels and 6,527 embedding keys and vectors matched **both** baselines exactly. Swapping evidence alone reproduced each baseline's paths with its labels fixed.

| QM2 run | Analysis + finalization | Tracking | Window labels | Full wall | Peak VRAM / RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| Original pass | 128.64 s | 122.55 s | 177.45 s | 486.9 s | 17949 / 2925 |
| Original pass repeat | 131.86 s | 122.84 s | 152.31 s | 459.4 s | 17815 / 2762 |
| Background worker | 113.40 s | 137.78 s | 167.76 s | 480.3 s | 17611 / 3327 |

Analysis took 111.89 s and finalization took 1.51 s. The worker spent 79.627 s processing evidence in the background. The analysis thread spent 4.342 s directly on reuse, including 1.853 s copying frames. Other work in the loop also slowed down relative to the earlier runs. These overlapping timers cannot distinguish GPU contention from run-to-run variation. The worker saved 15.24–18.46 s across the two affected stages, but the full job was 6.6 s faster than one baseline and 20.9 s slower than the other. Peak process memory increased by 402–565 MiB. The baselines came from an earlier session. This single follow-up does not establish a throughput gain.

Of 2,960 visible hand samples there were no blanks. The worker delivered 7,990 measured and 832 estimated positions. As above, cells show correct samples / wrong-team seconds / missed samples.

| Delivered 1 m | Delivered 0.5 m | Measured 1 m | Measured 0.5 m |
|---|---|---|---|
| 2882 / 3.50 / 64 | 2661 / 2 / 291 | 2803 / 2.75 / 146 | 2605 / 1.50 / 349 |

Every delivered 1 m disagreement involved team 51. Compared with the first baseline, four misses became correct over 4751–4817. Five correct samples became 10224 over 4863–4893 and two misses became 5985 at 4967 and 4975. At 4863 the worker run estimated both 51 and 10224 about 0.31 m apart. Both earlier baselines correctly matched 51 at 4863, 4871 and 4877. Compared with the repeat, the worker cleared six 5985 errors over 4699–4736 and six 10224 errors over 4901–4937. Live identity remains sensitive to the timing of reads.

## Reproduce

Use fresh run names. The commands below exercise the current worker. The original four pairs and reverse-order repeat used synchronous collection on the analysis thread. Use the [local launcher protocol](whole-match-jobs.md#reproduce-a-paired-run) with one RTX 3090, one job and one camera worker, Balanced 10 Hz, native source, half-scale exports, scalar FP32 detector, local 4-bit Gemma, S1 and S4. Start with `FRC_JUDGE_4BIT=1 FRC_JUDGE_START_TIMEOUT=480 ROBORECON_AUTO_PUSH=0 ./parallax start --reader local --mode balanced --workers 1 --jobs 1`. The trials predated the default change. Specify both values explicitly as shown.

```bash
m=2026hop_qm45
for v in false true; do
  ./parallax dev run "$m" --name "r3-worker-$m-b$v" --config-json \
    '{"tracking_backend":"detector","whole_match":true,"gallery_enabled":false,"event_lineup":false,"announcer":false,"robot_height_sidecar":false,"hud_post_render":false,"whole_match_reuse":'$v'}'
done
./parallax dev compare "r3-worker-$m-bfalse" "r3-worker-$m-btrue"
./parallax dev compare "r3-worker-$m-bfalse" "r3-worker-$m-btrue" --whole-match --measured-only
```

Repeat for `2026casnd_qm14`, `2026cur_qm8`, `2025hop_qm2`, then QM2 in reverse order with prefix `r3-repeat-`. In the synchronous experiment all ten WebSockets completed with detector tracking, complete whole-match solves, `summary.path_source=whole_match`, no stops, degradation, reader errors, digit fallback or partial lineup. All candidates reported reuse. Only the reuse setting differed within pairs. Fingerprints, rosters, source indices, calibration versions and orientation matched. QM14 hand labels aligned by auto start, the others by fingerprint.

A temporary private probe saved the arguments to [solve](../web/field/hindsight/whole_match.py) after solving, outside the preparation timer but inside wall time. Compare the two snapshots, panel dictionaries and arrays, then call solve twice with the same baseline inputs except for packed vectors and panels. For live comparisons use [score_replay](../scripts/score_ground_truth.py) with details at both radii, joining by hand team and frame. Probe data, logs and videos stay private. [Focused tests](../tests/field/test_hindsight_job.py) cover source position, native shape, changed calibration, gaps, tail batches, image mutation and fallback. After the worker change, the hindsight, whole-match scorer and launcher development suites passed 108 tests. The CPU suite passed 826 with one deselected.
