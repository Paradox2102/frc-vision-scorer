# Whole-match generalization on new events and simulations

20 December 2026 · [All scores](whole-match-transfer-2026-12-20.csv) · [Simulation visibility split](whole-match-visibility-2026-12-20.csv) · [Overlay renderer](../scripts/whole_match_overlay.py)

**The frozen solver reached 89.59% across two fresh simulations.** It scored 96.1% when the main camera had a good view and 67.0% when only a corner did. Three broadcasts showed a similar gap in sparse visual checks. The evidence supports keeping the solver offline. A general mid-90s result remains unproven.

The next experiment should target coverage when the main view is obstructed. Of 726 missed simulation positions, 532 were visible only through the corners. Check that a new corner observation supports the team number before using it to bridge a gap. A simple pass using the recalibrated cameras helped coverage on the real clips but left wrong identities.

## Fresh MantaSim matches

| Match | Visible samples | Delivered | Measured only | With estimates | Wrong before → after | Missed after |
|---|---:|---:|---:|---:|---:|---:|
| QM103 | 3,771 | 62.93% | 81.60% | 91.67% | 81 → 34 | 280 |
| QM106 | 3,789 | 59.41% | 79.99% | 87.52% | 65 → 27 | 446 |
| Equal-match mean | | 61.17% | 80.80% | **89.59%** | | |

The mean rose by 28.42 percentage points. Correct IDs went from 4,624 to 6,773 of 7,560. Wrong time across both matches fell from 36.5 to 15.25 robot-seconds. Including estimates recovered 665 correct samples and added 21 wrong numbers compared with measured positions alone. The mean at 0.5 m was 84.56%. Auto scored 91.11% on QM103 and 73.92% on QM106.

| Simulation visibility | Delivered | Whole-match | Wrong after | Missing after |
|---|---:|---:|---:|---:|
| Main meets threshold | 4,283/5,861 | 5,634/5,861 (96.1%) | 33 | 194 |
| Only corners meet threshold | 341/1,699 | 1,139/1,699 (67.0%) | 28 | 532 |

A view qualifies when the simulator estimates at least half of the sampled bumper points are in the panel and unobstructed. The positions are exact simulator truth. Visibility is a geometric estimate. Each row pools the two matches. This split uses all qualifying samples. The hand checks below sample recognizable robots in a specified view, so the two tests have different selection criteria.

With the same detector traces, paths alone averaged 77.81%, adding S4 alone gave 80.29%, and adding panel reads alone gave 88.96%. Adding S4 to panel-based paths gave another 0.63 points and reduced wrong names from 80 to 61. On QM103, inspect team 2682 matched to 1498 at frames 622–682 (0:20.7–0:22.7). On QM106, inspect the 5987 and 6773 mix-up around frames 4,822–4,845 (2:40.7–2:41.5).

## New broadcasts

Correct team within 1 m, as counts on the same checks before and after the offline solver. The last column counts wrong numbers on corner checks. A blank or miss also fails the accuracy test.

| Match | Main before | Main after | Corner before | Corner after | Wrong corner IDs before → after |
|---|---:|---:|---:|---:|---:|
| Hueneme Port QM31¹ | 31/38 | 38/38 | 5/27 | 16/27 | 3 → 3 |
| San Gabriel Valley QM31 | 38/42 | 41/42 | 14/25 | 15/25 | 1 → 5 |
| Chezy Champs QM42 | 52/70 | 62/70 | 11/19 | 12/19 | 2 → 2 |
| Pooled checks | 121/150 | 141/150 | 30/71 | 43/71 | 6 → 10 |

¹ Hueneme is diagnostic. The runner normally rejects any degradation warning. The only warning was a moved main camera, automatically refitted to 0.03 m over six tags. For this one diagnostic I allowed that exact warning, retained the final calibration and kept all other checks. Excluding Hueneme gives **103/112 (92.0%)** on main and **27/44 (61.4%)** on corner checks. San Gabriel also includes 13 repeated main checks of stationary 8006, all correct in both arms. Without those checks the pooled main result across all events is 128/137 (93.4%).

The equal-match mean on main is 95.4%. Pooling the checks gives 94.0%, including estimates. Measured positions alone scored 136/150. At a tighter 0.5 m radius the combined result was 130/150. All nine main errors at 1 m were misses. Eight came from Chezy. The main camera and corners have different sightlines, and the same robot may be visible in several views. These are tests of the fused solution against references from each view.

The corner result is sensitive to annotation placement. Moving every corner click up or down three pixels on the 640-pixel-wide review images gave 37 or 49 correct out of the same 71. Over 100 independent uniform ±3 pixel perturbations on both axes, the middle 90% of trials gave 41–46 correct (seed 20261220). This measures sensitivity to click noise. It cannot establish a confidence interval for other events. Inspect the video before treating a particular nearest-robot mismatch as a confirmed swap.

### Why the corner data matters

The upstream tracker used the accepted camera refits. The [archive helper](../scripts/hindsight_panel_archive.py) used for extra bumper observations only accepts a camera with status `kept`. Five active corners had status `adopted`. The sixth moved and was dropped. This left only main-camera observations in the extra bumper pass for all three broadcasts. Appearance helped substantially on main. With the same panel evidence, removing S4 reduced correct checks from 141 to 138 and introduced five wrong IDs.

I repeated each frozen solve to confirm identical paths, then changed only the offline projection to accept the version saved for an `adopted` camera. This was an exploratory follow-up on the same recordings. It retained the exclusion for the dropped camera.

| Refit diagnostic | Main correct | Corner correct | Corner wrong |
|---|---:|---:|---:|
| Hueneme Port | 38/38 | 19/27 | 2 |
| San Gabriel Valley | 41/42 | 20/25 | 4 |
| Chezy Champs | 63/70 | 13/19 | 2 |
| Pooled | 142/150 | 52/71 | 8 |

Admitting those reads improved corner accuracy from 60.6% to 73.2%. Wrong names still exceeded the delivered baseline of six. Test the refit handling on fresh recordings and audit close red-alliance pairs at San Gabriel before changing production. The review videos use the original solve. Camera markers use the active pose for display, including accepted refits.

**Review San Gabriel at source frame 1,200** (15.5 seconds into the overlay). The right corner has 599 near the wall. The closest marker is 5851, and the 599 path is 7.72 m from the click. Compare frame 600 (5.5 seconds), where both 4415 and the expected 5851 are within 1 m of the 5851 click. The nearest marker wins, so the latter error is ambiguous. Three of the ten corner mismatches also had the expected team within 1 m.

## What the test covers

The [original comparison](whole-match-2026-12-20.md) used four familiar broadcasts. None of these three new match keys appeared in the local prior replays, hand labels or solver studies I checked. The venues differ from the original four. Some venue calibration files and other matches from the same events were already available. This tests transfer to new matches with event setup. I cannot certify that all underlying pretrained models have never seen the venues or teams.

The path solver, runner, S4 extraction, panel reader and projection helper were hashed before scoring and rechecked after it. All comparisons use the same finalized machine observations and rosters within each match. All five jobs finished on SAM 3 with no recorded reader errors. Six Vast.ai rentals, including a slow upload attempt, were destroyed. Posted charges totalled about $2.36 of the $8 allowance. SAM 3 ran at 10 Hz with det_v5, with event gallery and event lineup disabled. The offline solver can use later evidence in the same recording. Its inputs exclude all reference labels. Neither thresholds nor model weights were fitted on this sample.

### Broadcast spot checks

- From raw 1080p video I marked team IDs and approximate bumper centres before looking at the predictions. I used readable numbers and distinctive chassis features. These are single-reviewer checks with no independent adjudication. Hard-to-see robots are underrepresented. Repeated checks on parked robots are correlated.
- The main panel grid uses source frames 900 to 9,900 every 600 frames. I made a separate check on the corners at frames 600 to 9,600 every 600 frames. I projected the points with the corresponding run calibration at bumper height (0.10 m). The main and corner marks have no overlapping timestamps. Of 86 corner marks, 14 came from Chezy's dropped camera and one at Hueneme projected outside the field. Those 15 cannot provide reliable field references and are excluded before comparison.
- The score uses one-to-one distance matching at each labelled frame, then compares the team number. Misses and blank identities count against accuracy. A mark can match a nearby robot when several robots are touching. No reference paths are interpolated across the ten-second gaps. There is no basis for estimating seconds of wrong identity or switch frequency from those sparse checks.
- Chezy has red on the left and a nonstandard scoreboard. The automatic clock failed. The source continued into the next match, so I stopped that attempt and remuxed the first 171 seconds without re-encoding. The clock fallback processed frames 180 to 10,249. I verified all 16 main check frames against the longer original. The right corner moved around 110 seconds and the pipeline discarded it for the entire match. Both algorithms use the same two active cameras.

### Simulation protocol

Both MantaSim broadcasts were rendered anew with the Hopper camera rig and bundled Curie qualification lineups. QM103 used trajectory seed 613103 and domain seed 693430. QM106 used 613106 and 693153. One robot on each had only three numbered faces. I wove each pair of adjacent 60 fps frames into interlaced H.264 at 30 fps and verified the 4,980 frames against the even-frame truth. The simulations use known camera geometry. They test two more trajectories and appearances on the same rig.

The existing scorer samples processed visible simulator references every 0.25 s. Each match has equal weight in the simulation mean. Wrong robot-seconds sum over robots, so two simultaneous mistakes count twice. The earlier Hopper transfer pair used 5 Hz. The new pair uses 10 Hz, which rules out attributing any difference between pairs solely to the change in scene.

## Reproduction and review

The [offline runner](../scripts/whole_match.py) produces the detached paths from a finalized extended trace. Use the [original procedure](whole-match-2026-12-20.md#reproduce) with the versioned calibrations from that exact job. Keep source footage, traces, manual marks, panel packets, model files, credentials and exports private. The solver digest for this test starts with `983834cba42c`. For QM103 and QM106 the video SHA-256 prefixes are `ea7d0801a618` and `5d44ef715a28`, respectively.

For a 1080p three-panel job with explicit camera versions, render the detached output locally with the scorer Python environment, FFmpeg and DejaVu Sans Bold installed. The output path must be new. Add `--nvenc` for hardware encoding on NVIDIA.

```bash
.venv/bin/python -m scripts.whole_match_overlay "$RUN" "$SOLVED" "$VIDEO" "$MP4" \
    --uploads "$UPLOADS" --title "$MATCH"
```

The renderer validates the source fingerprint and metadata hash. It preserves the source clock, shows source frame numbers and covers the first through last processed frame at 30 or 29.97 fps. A dot shows a measurement, a dashed ring an estimate and a dash in the roster a missing position. Markers project the solution into any calibrated view and may appear over an obstruction. Segments interpolate only between adjacent updates with the same slot. The field map shows 1.5 seconds of history. The uncalibrated Chezy corner is shown without markers.

The score CSV stores rates as fractions. Blank fields mean a metric was not calculated for that row. The `whole` arm includes both kinds of evidence and estimated positions. The `measured` arm suppresses estimates. The `appearance` and `panels` arms keep path optimization and omit the other evidence source. The `refit` arm is the diagnostic described above.
