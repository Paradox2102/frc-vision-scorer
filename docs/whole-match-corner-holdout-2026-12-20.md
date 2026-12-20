# Corner recovery on new matches

20 December 2026 · [Per-match counts](whole-match-corner-holdout-2026-12-20.csv) · [Previous comparison](whole-match-corners-2026-12-20.md) · [Offline runner](../scripts/whole_match.py)

The full update improved corner-only tracking in **all five new simulations**. On the three standard recordings, correct team identity within 1 m rose from 73.2% to 78.8% on corner-only samples and from 88.8% to 90.5% overall. The three new events showed **no change on the blind checks**. The evidence supports keeping the rescan available offline. It does not establish mid-90s accuracy on new matches.

## New simulations

Every row compares the same visible samples. “Update alone” enables the new camera version handling and overlap rule. “With rescan” adds the lower-threshold corner pass. The final two columns compare the checkpoint to the full update. Main visible and corner only partition each total.

| Group and visibility | Checks | Checkpoint | Update alone | With rescan | Wrong IDs | Gained / lost |
|---|---:|---:|---:|---:|---:|---:|
| Standard, all | 11,321 | 10,057 (88.8%) | 10,059 (88.9%) | 10,240 (90.5%) | 111 → 95 | 203 / 20 |
| Standard, main visible | 9,085 | 8,421 (92.7%) | 8,422 (92.7%) | 8,477 (93.3%) | 77 → 68 | 66 / 10 |
| Standard, corner only | 2,236 | 1,636 (73.2%) | 1,637 (73.2%) | 1,763 (78.8%) | 34 → 27 | 137 / 10 |
| Stress, all | 7,690 | 6,669 (86.7%) | 6,669 (86.7%) | 6,878 (89.4%) | 144 → 116 | 231 / 22 |
| Stress, main visible | 6,061 | 5,495 (90.7%) | 5,495 (90.7%) | 5,626 (92.8%) | 106 → 91 | 150 / 19 |
| Stress, corner only | 1,629 | 1,174 (72.1%) | 1,174 (72.1%) | 1,252 (76.9%) | 38 → 25 | 81 / 3 |

| New recording | All visible | Corner only | Wrong IDs, all visible |
|---|---:|---:|---:|
| QM114 (standard) | 91.6% → 92.7% | 84.8% → 85.3% | 51 → 49 |
| QM116 (standard) | 88.3% → 90.7% | 66.6% → 76.1% | 24 → 17 |
| QM118 (standard) | 86.8% → 88.0% | 69.9% → 75.8% | 36 → 29 |
| QM109 (stress) | 80.2% → 84.5% | 66.5% → 71.5% | 105 → 81 |
| QM121 (stress) | 93.2% → 94.4% | 77.7% → 82.3% | 39 → 35 |

The rescan provided 181 of the 183 additional correct positions on the standard recordings. The effects differ by match. In QM114 the corners gained just three net correct positions, and wrong identities in those views increased from 12 to 13. In QM116, 47 of the 87 net corner gains came from team 8725. In QM118, team 3181 supplied 31 of 37. The two stress recordings had robots with only two numbered bumper faces. Their corner-only gain was 78 positions, with 81 recoveries and three losses.

### Where positions still go missing

Of 473 incorrect standard corner-only samples with the full update, 446 were misses and 27 were wrong identities. Estimates matter. Counting only measured positions gives 1,458/2,236 (65.2%) correct. Under a stricter 0.5 m radius, with estimates included, the checkpoint and update got 1,380 and 1,578 correct respectively.

I checked the candidate positions supplied to the path solver, including fused detections and accepted bumper observations. On **368 of the 446 misses** there was no candidate within 1 m of the reference position at any tracker update within ±0.1 s. This diagnostic allows any team and colour. It cannot distinguish a missing detection from a poor projection. The stress recordings showed a similar pattern on 294 of 352 misses.

- QM116 team 11304 accounted for 161 misses, 93 with the projected bumper clipped at the bottom of the right camera. At source frame 4590 the robot is partly hidden behind a post and its number is outside the picture. The geometric visibility estimate still counts it. All these observations remain in the score.
- With the tallest visible corner bumper projection under 9 pixels, 114/223 standard samples were correct after rescanning. The corresponding counts were 488/610 from 9 to under 20 pixels and 1,161/1,403 at 20 pixels or above. These are simulator box heights. The reader uses the smaller side of the detected box.
- Prioritize an audit of coverage near the rail and at the image boundaries. Check the reference visibility alongside the source video, then separate missing boxes from rejected reads and incorrect field projection. Use new footage for a future holdout.

## Three new broadcasts

The same robot samples passed or failed the 1 m test in all three offline variants. Only five of the six corner cameras stayed usable. All five kept their existing calibration, so these matches did not exercise the updated handling of adopted camera poses.

| 2026 qualification match | Main correct | Corner correct | Wrong identities in corners | Excluded corner marks |
|---|---:|---:|---:|---:|
| [Orlando QM33](https://www.thebluealliance.com/match/2026flor_qm33) | 39/40 | 8/22 | 3 | 9 |
| [Midwest QM33](https://www.thebluealliance.com/match/2026ilch_qm33) | 32/32 | 21/23 | 0 | 12 |
| [Oklahoma QM33](https://www.thebluealliance.com/match/2026okok_qm33) | 16/25 | 13/18 | 2 | 1 |
| **Pooled** | **87/97 (89.7%)** | **42/63 (66.7%)** | **5** | **22** |

I marked 97 main and 85 corner observations on the raw videos before running the tracker. These are sparse visual judgments from readable numbers or identifiable chassis. Timestamps differ between main and corner marks. A robot marked in the corner can also appear on main. Repeated observations of a parked robot are correlated. These samples cannot establish a whole-match broadcast rate.

- Nine Orlando and one Oklahoma corner mark projected outside the field. Eight of the Orlando exclusions were team 10981. For a low camera, small errors in the marked height can move a distant projection several meters.
- The tracker disabled the entire Midwest right view after a pan. On independent inspection of the QM32 pose against the QM33 tags, error stayed below 3 cm at all 12 sampled times through frame 7200 and exceeded 1.7 m from frame 7800. Of the 12 marks removed, ten precede the pan. Scored separately, all variants got 5/10 right on those ten. Neither of the two later marks had a usable reference.
- Against the same 63 scored corner marks, 100 paired redraws with independent uniform ±3 pixel shifts per axis at 640 pixels wide gave a 5th–95th percentile difference of zero to one more correct with the update (seed 20261220). This measures click sensitivity only. At a 0.5 m matching radius both versions got 29/63 on corners and 87/97 on main.
- Seven of nine main-view misses were Oklahoma team 1209, partly obscured by the near rail and fuel. At the nearest tracker frame for each of those seven checks there was no fused detection within 1 m of the marked robot. The path sometimes assigned the team number to a different part of the field. The one correct check for 1209, frame 4500, had a nearby fused observation.

### What changed between checks

The rescan admitted 227 additional reads in Orlando, 330 in the Midwest and 173 in Oklahoma. Relative to the checkpoint, 128 team positions moved at least 0.5 m across the three broadcasts, 31 disappeared and one appeared. These changes are on the tracker grid and have no dense broadcast reference.

In a separate inspection of changed intervals, Oklahoma frame 5514 shows 2333 clearly in the left corner. The updated path is much closer to that bumper. At frame 5250, 8711 is partly hidden behind 1561 on main and a new measurement is farther away than the previous estimate. Midwest frame 6222 shows 4702 much closer to its updated position in the left corner. These examples were chosen after comparing outputs and are excluded from the score.

### Separate check after the camera moved

I selected [Midwest QM34](https://www.thebluealliance.com/match/2026ilch_qm34) after observing the pan in QM33. This was a targeted test at the same event. Its 19 right-panel marks were locked before inference and kept out of the three-event totals.

The earlier camera pose missed by 1.73 m. The scorer adopted a new pose based on nine tags, with 0.02 m median validation error across 11 frames. The checkpoint gave **17/19**, the updated solver **18/19**, and the rescan also **18/19**. Disabling use of the adopted pose in the updated solver returned the score to 17/19. The change came at frame 6600. An estimate for 2338 was close to the mark for 3734, while the true 2338 had no nearby match. Using the new pose placed a measured 2338 within 0.19 m of its mark. The mark for 3734 became a miss. This removed one wrong identity and left one miss. Two marks near the bottom edge in one frame determine the difference, so the evidence for transfer is limited.

## How to repeat the comparison

1. Freeze the checkpoint at `b17906e1e` and the corner changes at `2c2e0fab6`. Use a [finalized extended trace](whole-match-2026-12-20.md#reproduce) from the same video for every variant. Use base SAM 3 at 10 Hz with det_v5, the student reader, local Gemma, event gallery off and event lineup off. Give the offline solver the six-team roster, identical S4 features, native reads, source frames and camera archive. Supply no evaluation labels to the solver.
2. Compare the original path solver with the updated one, then [enable the supplemental corner scan](whole-match-corners-2026-12-20.md#reproduce). The two updates are called `regular` and `recover` in the CSV. `recmeas` removes estimates from the latter. `delivered` is the tracker before offline identity resolution. Gains and losses always refer to the original offline solver (`baseline`). A wrong identity requires a nearby named robot. Misses and unlabelled positions stay in the denominator.
3. For real footage, select new events with an available QM32 for camera calibration and QM33 for testing. These events were absent from the local replay history and previous comparisons. Exposure in external model training data is unknown. Orlando's left lens fit borrowed from the right camera. Oklahoma's right camera used a robust fit of focal length, radial distortion, pose and principal point to five QM32 tags. It passed the unchanged 0.10 m gate with a 0.020 m median over nine frames. This is a transfer test with event calibration.
4. Check corners at source frames 600 through 9600 every 600 frames and main at 900 through 9300 every 1200 frames. Verify the sampled images against sequential decoding. Project each mark to bumper height (0.10 m) using the recorded camera version. Score the exact marked times with no reference interpolation. Oklahoma required normalizing the frame rate in both private read packets from 59.716 to the replay value 59.71600000000001. They differ by one floating-point step. All read records and frame indices were preserved. The original runner rejects this pair of clocks. Its fixed panel grid also skips Oklahoma's 255 autonomous tracker frames at offset one modulo six.
5. Render the five MantaSim recordings using the same Hopper camera rig, bundled Curie qualification schedules and fresh trajectories and appearance randomization. Use simulator calibration. Weave successive 60 fps frames into 30 fps H.264 and check 4,980 timestamps per recording against the even source frames. Apply the [bumper audit](../scripts/hindsight_weave.py) separately from timing validation. Keep all renders. The first three used the indicated seeds directly. For the two added standard runs, increment the domain seed by 1,000 until all six masks pass, before seeing a score.
6. Use dense simulator truth, a 0.25 s evaluation interval, up to 1 s of reference interpolation and a 1 m one-to-one match. Require at least 50% visibility in some camera. Corner-only samples have less than 50% main visibility. Check identical sets of processed, visible team-frame pairs and matching video fingerprints in each arm. Pool counts within each cohort, keeping sparse broadcast checks separate.

| MantaSim lineup | Trajectory seed | Domain seed | Numbered faces in roster order | Group |
|---|---:|---:|---|---|
| QM109 | 827109 | 913109 | 4, 2, 2, 3, 2, 3 | Stress |
| QM114 | 827114 | 913114 | 4, 3, 3, 3, 4, 4 | Standard |
| QM121 | 827121 | 913121 | 3, 3, 2, 4, 4, 3 | Stress |
| QM116 | 827116 | 918116 | 3, 3, 3, 3, 3, 3 | Standard |
| QM118 | 827118 | 914118 | 4, 4, 3, 4, 4, 4 | Standard |

The simulation results test new robot encounters, appearance and motion on a familiar rig. Adjacent samples and repeated team observations are correlated. The number of independent matches is small. Results from these recordings are now evaluation history.

All nine jobs finished on SAM 3 with no reported reader errors. I verified the source hashes, video fingerprints, frame alignment, model hashes and frozen solver files. Each run used a local judge on the rented GPU. No live defaults or model weights changed.
