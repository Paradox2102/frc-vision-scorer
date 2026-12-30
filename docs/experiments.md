# Experiments worth knowing about

Check here before spending GPU time. A result applies to the listed recording, model and settings. See [how to compare runs](development.md#accuracy) and [current defaults](settings.md). The commit IDs identify evidence or the implementation available at the time.

| Question | Evidence | Current decision and when to revisit |
|---|---|---|
| Should we replace the whole-match models? | [Full-match comparison](robot-model-full-runs-2026-12-30.md), 30 December 2026. Correct team within 1 m went from 96.20% to 96.40% with path correction and 95.79% with full replacement. | Keep S4 and refine paths by default. No clear speedup. |
| Can we reuse robot motion and identity across games? | [Tracking and heading across seasons](robot-motion-2026-12-30.md), 30 December 2026. Motion-only gap filling recovered nine visible samples at both radii without a new wrong name across four frozen replays. The separate linker made 60 mistakes against five for saved names. | Enable `whole_match_motion` for missing positions only. Keep current names and existing measurements. Test identity and heading on new events before enabling either. |
| Can fragmented speed evidence support inactivity? | San Diego QM14 had duplicate rows at frame 450 during a brief drive. Four confirmed positions spanning 0.68 s disagreed by at least 1.28 m. [Ratings v3](scouting-export/README.md#movement-2026-metric_version-2) withholds the movement-only inactivity grade without filling the gap. The full report already credited scoring. Six QM32 comparisons were unchanged. | Keep the displacement veto. In three clock-aligned diagnostics a blanket rejection of slot-color corrections lost 109 correct speed samples to avoid six wrong ones. Check body and bumper association before rejecting IDs. |
| Can offline anchors improve scouting evidence? | [Shadow comparison](scouting-shadow.md) across six QM32 captures. Added 117.15 usable robot-seconds, including 42.38 on three holdouts. Two new provisional phase grades and no new inactivity decisions. | Keep offline until recovered positions have paired hand labels. Other hand-labelled replays only validate the existing categories. |
| Can a named position support an inactivity grade? | [Movement v2](scouting-export/README.md#movement-2026-metric_version-2) on saved Flagstaff, Peoria and Rochester QM32 replay frames, without sidecars. Confirmed visible speed support leaves 15 of 18 appearances above the 30 s threshold, down from 17. Of 54 main phases, 41 lack half-phase support. Flagstaff 6479 has 0.5 s tentative and 2.1 s coasting, no observed speed. | Leave unsupported grades empty. Retain measured stationary controls. Reassess coverage on independent replays before interpreting ranks. This measures evidence availability, not ID accuracy. |
| Does the [consolidated offline optimizer](whole-match-validation.md#consolidated-offline-optimizer) transfer to new broadcasts? | Arkansas, Florida and North Dakota QM32. Same-capture weighted pass 10,781, final 12,261 with 35 estimates unchanged. All 1,480 additions measured, zero lost and three revised locations. Local SAM 3 and student-only reads. | Retain the offline pin. No repeated contradictory anchors flagged. North Dakota covered only 22.9% of roster-frames. Unlabeled footage cannot establish ID accuracy. |
| Can short runs on each side of an interrupted path stand independently? | [Subsequences](whole-match-validation.md#subsequences-on-short-gap-v1), three QM32 captures. A 1.2-second limit added 109, five seconds added 180, adding two-anchor feature checks raised that to 233 including 99 for 8096. | Adopted [subsequences-v1](whole-match-validation.md#consolidated-offline-optimizer) offline after four positive checks covering 73 additions. Shared tracker evidence limits accuracy conclusions. |
| Can two-sided image matching recover short body dropouts? | [Short gaps](whole-match-validation.md#short-gaps-on-continuity-v1) across three QM32 captures. Band matching +1, adding tiles unchanged, adding corner tracking +2 total, verifying short turns with overlapping tracks +14 total for Peoria 8096. | Adopted short-gap-v1 after a positive check on all 14 additions. Static rail features can contribute to tracking. Longer intervals still break. |
| Can the same visible body retain its identity while digits are hidden? | [Occlusion continuity](whole-match-validation.md#occlusion-continuity-on-barrier-v1). Three QM32 replays added 93 measured positions, including 21 for Peoria 8096. The short motion arm added nothing further. | Adopted continuity-v1 after four supporting checks covering 70 additions. |
| Can rail-aware crops and short temporal fusion recover number reads? | [Barrier trial](whole-match-validation.md#barrier-trial-on-guided-v1), three QM32 broadcasts. Single-frame preprocessing +5, reconstruction alone +10, preprocessing reconstructed imagery +5, pooling alternative reads +15. None of 167 historical 8096 failures entered the paths. | Adopted barrier-v1 after two positive reviews covering 11 additions. Fixed posts repeatedly hide the same digits. Seek different viewpoints or later readable angles before training on presumed OCR errors. |
| Can the body guide a search for digits without a bumper box? | [Body-guided localization](whole-match-validation.md#body-guided-localization-on-rail-v1), three saved QM32 broadcasts on local MPS. Requiring earlier detector overlap added 43 measurements. Searching cloth and digit strokes directly added 73 in total, including 59 for 8096. No recorded ownership disagreements. | Adopted guided-v1 after four positive checks covering 44 additions. Historical agreement is correlated evidence. |
| Can redetecting bodies at the lower rail restore positions? | [Rail recovery](whole-match-validation.md#rail-recovery-on-local-bumper-v1) on three QM32 captures. YOLO alone added no missing bodies. Two-sided image matching plus exact reads restored one missing observation and one endpoint for 8096. Additional bumper reads restored four other measurements. | Adopted rail-v1 after two supporting 8096 reviews. Matching thresholds were informed by Peoria. Check independent footage and prioritize missed bumper reads on existing boxes. |
| Can body crops and clipped bumper association recover measurements? | [Local bumper experiment](whole-match-validation.md#local-bumper-recovery-on-six-step-v1) on the three QM32 captures. Detection alone +118, association alone zero, combined +121 including three direct Peoria 8096 measurements. Flagstaff 6479 remains zero. | Adopted local-bumper-v1 after four positive targeted checks covering 17 additions. |
| Does six-step number pairing recover measured positions? | With native conflicts vetoed along each path, a 0.600 s control adds zero. Allowing six consecutive steps through 0.620 s adds 21 measurements across four sequences, five in Flagstaff and 16 in Peoria. Rochester unchanged. Two identical saved-evidence replays. | Adopted six-step-v1 at 16,561 after four supporting sequence reviews. Keep the original conflict veto that excludes 698 at frame 9696. |
| Where does perspective-v1 still lose coverage? | Among 7,389 missing historical measurements, 2,598 lack a nearby number pair and 1,507 fail an adjacent motion link. Rechecking all exact anchors at 0.600 s finds one extra candidate. At 0.620 s it finds 22, including 21 on six-step spans at sub-60 fps. At 1.2 s it finds 38 total. | Evaluate six-step support with a hard time cap and conflict veto. These are unreviewed candidates. Keep production and the reference fixed. |
| Does longer projective registration help? | Search ±10 broadcast frames and rank by sharpness, alignment and time. Frozen PARSeq adds nine Flagstaff 10183 measurements in three intervals to reconstruction-v1. Matched center-only adds zero. No other team changes, 6479 stays at zero. | Adopted perspective-v1 offline after three positive checks covering all nine new positions. The comparison measures the combined change and does not isolate each component. |
| Can aligned neighboring bumper frames rescue unresolved reads? | Reconstruct 6,162 localized crops on three saved matches. Add 13 measurements to localized-ft-v1, including two for Flagstaff 10183. Matched center-only adds three, two shared. No changed prior rows or assignments for 6479. | Adopted offline as reconstruction-v1 after three positive targeted checks covering six positions. Seven Peoria additions were outside that review. |
| Does expanding localized five-digit training help? | 484 independent training crops plus 484 variants, three epochs with head only or decoder and head. Replacing eligible localized reads yields 465 Flagstaff 10183 positions versus 463 frozen and 468 adopted. Both guarded supplements preserve all 16,518 rows and add zero. No new wrong IDs in 90 legible benchmark crops. Decoder adds one abstention. | Retain localized-ft-v1. Exact 10183 reads in the remaining 384 target gaps still occur on the same four ticks. Investigate missing visual evidence before expanding this recipe. |
| Does localized five-digit fine-tuning transfer? | Head-only PARSeq on 39 localized crops from 21 independent training frames. Guarded additional reads recover five Flagstaff 10183 measurements, all in one sequence, with no losses. Replacing eligible localized reads loses one previous measurement. Five-digit exact reads on a separate benchmark stayed 2/4. | Adopted localized-ft-v1 offline after one sequence review. One anchor barely cleared 0.95. The training pool was expanded from 39 to 484 real crops plus 484 variants. Test on independent five-digit labels before production use. |
| Can printed digit rows and complementary camera reads fill gaps? | [Offline comparison](whole-match-validation.md#complementary-views-and-localized-digits) on stationary-v1. Different views +8, same-camera localization +189, combined +200 measured (16,513 total). Flagstaff 10183 +19 including 15/404 targeted gaps. No prior row changed. Flagstaff 6479 remains unsupported. | Adopted as faces-v1 offline after four sequence checks covering 34 additions including 13 intermediate frames. Shared historical owners are diagnostic only. |
| Can stable detections or partial digit alignment fill gaps? | [Stationary replay](whole-match-validation.md#stationary-recovery-and-partial-digits) on tight-v1. With cached high-resolution panels, 16,236 → 16,313. Peoria 8096 +64 and 3284 +13. Zero baseline changes. Native-only stationary and variable-length digit alignment added zero. | Adopted as stationary-v1 offline after both sequence reviews confirmed identity and stability. Retain the exact participation gate and visual and time limits. |
| Does a five-digit PARSeq head update transfer to the tight-crop replay? | Tight-v1 on three QM32 captures, 37 visually transcribed train-split crops from two other events plus 768 synthetic examples. Fixed decoder, encoder and roster rules. Five-digit teams gained 6 net team-frames, but 16,236 fell to 16,176 overall. Peoria lost 90 net. All original-checkpoint control paths reproduced exactly. | Retain tight-v1 with the existing reader. Check retention of four-digit exact reads on independent footage before another trial. |
| Can a tight crop plus a separate original read fill gaps? | Offline `scripts.whole_match_digits --projection --tight` on three QM32 captures. Same camera epoch, 1.2 s maximum, original and tight roster scores ≥0.95 with matching free reads. 16,206 → 16,236, all 30 gains measured, three for five-digit teams. Zero prior assignment changes and zero assignments for 6479. Two identical replays. | Keep opt-in. All additions agree with historical detection ownership but lack human position truth. Check crossings and occlusions independently. |
| Can larger scans recover missing bumper identities? | [Targeted recovery](whole-match-validation.md#targeted-bumper-recovery), projection-v1 on three QM32s. 825 selected gaps. Larger panels yielded 17 new measurements. With native tiles and two-padding retries the total rose to 27, only three on the requested teams. Zero existing changes. | Keep diagnostic. Compare occluded and readable bumper crops separately. Review association before considering a broader scan. |
| Does separating number evidence from projected depth help? | [Projection experiment](whole-match-validation.md#optional-projection-uncertainty), guarded digit baseline on 2026azfg, 2026ilpe and 2026nyro QM32. Added 235, withheld two, moved 16 to fused detections, retained 57 estimates. The first arm moved some points farther from frozen neighboring detections. Requiring two-sided improvement avoided those changes. | Offline only. Both reviewed examples informed the change. Test on independent camera transitions and turns before adoption. |
| Can complementary digits add measurements after guarded recovery? | [Multi-frame experiment](whole-match-validation.md#optional-multi-frame-digit-evidence), 8093f1fa plus detached scripts on the same three QM32 captures. M4 Pro, 26,735 PARSeq crops. Of 6,011 supported observations, 6,007 were named and four exceeded the motion bound. All 15,973 positions unchanged. | Keep opt-in. Investigate how corner-camera depth uncertainty affects transitions to fused detections. No accuracy inference from coverage. |
| Can camera poses and geometry restore positions without displacing v2 rows? | [Optional recovery](whole-match-validation.md#optional-recovery-with-camera-segments-and-adaptive-crops), 8093f1fa plus detached recovery scripts, 2026azfg, 2026ilpe and 2026nyro QM32. Separate poses and camera-ray correction restored 253 measurements. With selective PARSeq retries the overlay added 429 to 15,544 in 218 seconds locally across all arms. | Keep opt-in. The raw joint arm lost 100 rows, two guarded gains disagree with the pre-participation paths by over 1 m and no independent accuracy measurement is available. |
| Should we change bumper preprocessing before tuning PARSeq? | Local v2 solver 1673b3ee686d, 2026azfg, 2026ilpe and 2026nyro QM32. On 1,440 balanced MPS crops, 12% padding raised exact roster agreement from 565 to 617 and gained 62 positions while losing 17. Skipping conditional deinterlacing reached 628 but lost two net positions. | Retain defaults. Check calibration and node association first. Evaluate readable and occluded crops independently before trusting roster agreement. |
| Do alignment and weighted recovery changes interact? | [Offline v2 replay](whole-match-validation.md#version-2-paired-replay), 19751acf plus solver digest 1673b3ee686d, 2026azfg, 2026ilpe and 2026nyro QM32. Across 5,033 tracker ticks the corrected scan, 1.2 s pairs and 0.12/s decay added 711 measurements including six joint-only gains. Full batch with stored scans and fresh appearance features took 134 s locally. | Keep the changes in the optional offline weighted mode. Evaluate the propagated identities independently before broader use. |
| Where does weighted recovery lose coverage? | Offline replay based on 19751acf, solver digest 63a51c9e3837, 2026azfg, 2026ilpe and 2026nyro QM32. Across 5,033 ticks, 3,475 of 12,799 old-only positions lacked a local read pair. Extending the pair window from 0.8 to 1.2 s and reducing age decay from 0.16 to 0.12/s together recovered 318 measurements with participation fixed. A separate aligned panel scan added 387 autonomous measurements at Flagstaff. All scenarios and audit checks together took 11.8 s locally using cached features. | Prioritize exact scan alignment. Keep defaults until independent labels validate identity through crossings. The unsupported team stayed unknown, but agreement with old positions cannot establish correctness. |
| How much coverage can local evidence restore after a participation check? | [Weighted recovery](whole-match-validation.md#weighted-recovery-experiment), 27 December 2026. Identical saved inputs across three matches. Retained all 8,294 conservative rows and restored 6,538 of 19,337 lost team/frame pairs plus one new pair. The unsupported team stayed unknown. All additions were measurements. Among restored pairs, 41 disagreed with the older optimizer by over 1 m. | Keep weighted recovery opt-in and offline. The reused pilot measures coverage, not accuracy. Check the disagreements and identity changes on independently labeled crossings before changing defaults. |
| Can an unsupported roster member acquire a fictitious trajectory? | [Participation checks](whole-match-validation.md#participation-before-trajectory-selection), 27 December 2026. Three saved captures, same original panel packets and 5,033 tracker frames. A team with only a corrected digit candidate went from 337 measurements and 260 estimates to zero. The other 17 team appearances retained measurements, but total named coverage fell from 27,631 to 8,294 robot-frames. Separately rescanning an offset autonomous grid recovered 321 measurements without supporting the disputed identity. | Offline only. This measures abstention and coverage, with no usable human position labels. Keep production unchanged. Test motion thresholds, stationary intervals, missed positions and wrong IDs on independently labeled matches before considering deployment. |
| Does skipping live preview alone retain accuracy on L4? | Curie QM8, 26 December 2026, L4 spot. Compare `baseline` and `private-run-d95a56` with unchanged settings and the same mask reductions as the A30 trial. 35:23 → 34:17, HUD 64.22 → 7.77 s. All 1,707 frame scores and 683 event team assignments matched. Across 3,085 samples coverage was 76.52%, mean error 0.417 m, correct IDs 61.72% → 61.30%, wrong IDs 3.37% → 3.60% and misidentified robot-seconds 26 → 27.75. | Keep preview suppression opt-in too. Check team 6773 around 110–115 s. No reduction in sampling. Standard cloud jobs retain full preview behavior and use the equivalent mask reductions plus parallel transfer and setup. The L4 overlapped 435 s of upload with setup, with a 46:05 rental including a slow OCR download. No claim that every second of overlap becomes a saving on other hosts. |
| Can cloud jobs spend less time drawing previews and overlap CPU work? | Curie QM8, 26 December 2026, A30 spot. Compare `private-run-f133e3` with `private-run-81a808`. Batched draw lists, equivalent binary mask reductions and `parallel_analysis=true` cut submission-to-final time from 35:00 to 29:29. The analysis loop fell from 726.3 to 432.6 s and HUD work from 156.7 to 8.2 s. The same 1,707 frame scores and 3,085 labelled samples yielded coverage 79.23% → 76.96%, correct IDs 64.15% → 61.82%, wrong IDs 2.40% → 1.65%, misidentified robot-seconds 18.5 → 12.75 and mean error 0.417 → 0.418 m. | Treat parallel analysis as an opt-in experiment. This paired result cannot separate effects of concurrency from reader timing and run variance. The largest correct-ID drops involved 2724 and 3128. Repeat across the four labelled matches before considering any accuracy-sensitive default. |
| Can analysis frames replace the whole-match decode? | [R3 matched runs](evidence-reuse-2026-12-29.md), 29 December 2026. Background reuse saved 71 s (3.5%) across three full-camera RTX 4090 matches. Correct within 1 m fell by 2 of 9,857 samples. The main-only QM2 pair saved another 33.6 s. | Enable `whole_match_reuse`. Recheck San Diego (+42.9 s), the 4191 crossing and memory under concurrent jobs. Disable for a separate evidence pass. |
| Should the robot detector batch eight FP32 images? | [R2 matched runs](detector-batching-2026-12-28.md), 28 December 2026. Across four broadcasts tracking fell from 563.33 to 505.97 s and full wall time from 3037.1 to 2997.4 s. Correct within 1 m rose by four of 12,817 samples. Peak corner allocation rose by up to 1.4 GiB. | Keep `detector_batch_size=1`. Batching missed 4191 twice in both QM45 trials. The QM2 repeat added 2.75 wrong-team seconds. Recheck crossings and wall-time variation before promoting it. |
| Can we skip routine Gemma lineup comparisons? | [R1 matched runs](lineup-comparisons-2026-12-28.md), 28 December 2026. With the detector and whole-match solver, raising `window_labels_lineup_min_p` from 0.90 to 1.01 avoided 796 requests and saved 817 s across four broadcasts. Delivered wrong-team time rose from 23.50 to 25.75 s across 12,817 visible samples. | Keep the default. The 2025 Hopper repeat reversed the net result but again extended the 51 → 10224 error. Revisit targeted comparisons after ambiguous joins. |
| Does detector tracking with whole-match paths work on earlier games? | [Season tests](whole-match-seasons-2026-12-28.md), 28 December 2026. The detector scored 97.43% on 2025 Hopper QM2 against 97.13% for SAM 3 and took 34% less time. It passed 25/26 spot checks in 2024 and 27/29 in 2023. Main-only 2025 simulation scored 61.47%. | Use the detector and whole-match paths by default. Treat 2023 and 2024 as spot checks until more hand labels are available. |
| Can we skip masks when solving whole-match paths? | [Paired scorer runs](whole-match-jobs.md#paired-experiment-28-december-2026-utc), 28 December 2026. On full Hopper QM45, detector plus paths took 847 s versus 1,849 s for SAM 3 plus paths. Correct identities were 3,370 versus 3,377 of 3,436, with nine versus eight wrong. | Use [whole-match scoring](whole-match-jobs.md) with detector tracking. Generate SAM 3 masks on request in Replays. |
| Can the scorer render [bumper orientation](curie-heading-2026-12-26.md#orientation-in-the-scorer) alongside the usual replay? | 27 December 2026. Curie SF13 source frames 2274–2988 at 10 Hz produced 120 aligned HUD frames, 559 robot angles and 481 directed estimates using only earlier matches. At source frame 2400 the three hand-checked intakes were within 9° of their labels. | Opt in per job. The sample verifies playback and alignment. Check more full matches before drawing conclusions about accuracy. |
| Can Parallax use the centered WPILib layouts? | [Kickoff rehearsal](2027-kickoff-calibration-retrain.md#december-2026-rehearsal), 27 December 2026. The refreshed 2026 resource reproduced all 128 tag corners, all 3,682 wireframe segments and the archived Curie F1M1 main visibility mask. Blender and OpenCV agreed within 0.001 px. | Normalize the pose at import. Repeat both wall and carpet checks on the official 2027 mesh before training. Real-event accuracy remains unmeasured. |
| Can the wireframe recover after an occlusion? | [Playoff recovery](curie-heading-2026-12-26.md#recovering-a-heading-after-occlusion), 26 December 2026. Earlier-match references stayed fixed. Heading coverage rose from 64.0% to 70.0% and from 69.1% to 75.5%. First-frame reports rose from 84 to 116 of 170 returns. | Keep offline. Nine of 12 new readable reports were correct. Check crowded corner views and team identity on new footage. |
| Do team references transfer between Curie matches? | [Playoff 13 and Final 1](curie-heading-2026-12-26.md#two-held-out-curie-matches), 26 December 2026. Using earlier matches only, the wireframe identified the intake side on 99 of 108 reported visual checks. It displayed a heading for 64% and 69% of all robot time. | Keep offline. Review missing tracks and quarter-turn errors on 6369. The test covers known teams at one venue. |
| Can the wireframe keep up with fast turns? | [Curie QM8 fast turns](curie-heading-2026-12-26.md#following-fast-turns), 26 December 2026. A 30 Hz motion-assisted filter recovered 2724’s spin. Mean angular error fell from 18.2° to 8.6° on ten development turns and from 10.4° to 9.6° on six additional turns. | Keep offline. Overall side accuracy on the earlier checks was unchanged. Test occlusions and edge-of-frame turns on new matches. |
| Can we improve the #4 bumper wireframe? | [Curie QM8 comparison](curie-heading-2026-12-26.md#revised-wireframe-comparison), 26 December 2026. With more team references, per-team dimensions, offline smoothing and brief gap filling, correct sides went from 57/69 to 60/69 and median error fell from 18.8° to 9.4° on reused visual checks. | Keep offline. Test fast turns on fresh labels, especially for 6773 and 2637. The dimension fits had mixed results. |
| Do corner cameras resolve the front on real robots? | [Curie QM8 heading replay](curie-heading-2026-12-26.md), 26 December 2026. Team references from other matches gave 51/68 correct sides on the main view and 53/68 across three views. With QM8 references the corners added four reports, three correct, for 57/69 on 71 visual checks. | Keep experimental. Positions were reviewed. Check 6773 and 2637 against independent turns before relying on these headings. |
| Which side of a square robot is the front? | [Heading from MantaSim video](robot-heading-2026-12-26.md), 26 December 2026. On QM116 and QM118, one starting label plus perfect square angles chose the correct side on 47.3% of main-visible samples with gaps. Full-color crops on existing paths reached 95.9% of reports at 98.7% coverage. | Keep offline. Main-camera support reduced wrong-side calls but left gaps. Check fixed chassis landmarks and track identity on labeled real turns before adding arrows to replays. |
| Do mirror and swap checks generalize to other broadcasts? | [Fault injection on 17 events](camera-orientation-stress-2026-12-20.md), 20 December 2026. Recovered 145 of 145 native-resolution flips. No unintended flips in 215 cases. Four encoded sequences followed swapped corners and restored them. | Retry unreadable tags and check pre-endgame crops when the layout changes. Keep the two-frame rule. Utah Q20 at 540p and a cutaway in CC Q2 still need review. |
| Can one camera be mirrored mid-event? | Dripping Springs, 20 December 2026. The main view was normal in Q1 and Q9, mirrored in Q10, Q11 and Final 2. The corners traded panels by Q10. After correction, Q10 and Q11 registered to Q1 within 2.1 px at the 90th percentile. Final 2 still shifted 29.7 px. Eight other recordings produced no false flips. | Check [each panel per recording](development.md#camera-orientation). Keep ambiguous views unchanged. Test camera movement separately. The Q1 right corner had only one readable tag in an isolated solve. |
| Does a second detection pass recover missing robots? | [Detection coverage](whole-match-coverage-2026-12-20.md), 20 December 2026. On three reused simulations, nearby observations rose from 86.48% to 91.45% and correct identity within 1 m from 90.45% to 93.29%. Two stress runs improved from 89.44% to 91.11%. | Keep optional. All five additional broadcast hits came from Oklahoma. Check overlapping estimates and QM109 identity swaps on fresh matches. |
| Do the corner changes transfer to new events? | [Corner holdout](whole-match-corner-holdout-2026-12-20.md), 20 December 2026. Three standard simulations rose from 73.2% to 78.8% on corner-only samples. Three new events were unchanged at 42/63 corner marks. A separate post-pan match improved from 17/19 to 18/19. | Keep the rescan optional. Audit missing detections and boundary visibility before tuning identity weights. |
| Can corner cameras recover missing paths? | [Corner replay](whole-match-corners-2026-12-20.md), 20 December 2026. Woven corner-only checks rose from 67.0% to 79.4%, with 28 wrong IDs down to 10. Broadcast corner checks rose from 43/71 to 54/71, mostly from accepted camera refits. | Use recorded poses offline. Keep the extra scan optional. Recheck Hopper QM45 and new venues before live use. |
| Does whole-match tracking generalize? | [New events and simulations](whole-match-transfer-2026-12-20.md), 20 December 2026. Two new simulations improved from 61.17% to 89.59%. Main-visible samples reached 96.1%, corner-only samples 67.0%. Sparse checks on three other broadcasts showed a similar gap. | Keep offline. Test coverage during occlusions and validate bumper reads after camera refits. |
| Can whole-match paths and appearance resolve identities together? | [Whole-match comparison](whole-match-2026-12-20.md), 20 December 2026. Four broadcasts rose from 78.80% to 96.36% correct within 1 m, or 92.69% excluding estimates. Wrong names fell from 1.55% to 0.35%. | Keep offline. Two further Hopper simulations averaged 89.23% and QM95 wrong time increased. Check autonomous swaps and independent real venues. |
| Can stationary masks without fresh detections be removed safely? | The [hijack cull](../web/field/mask_tracker.py) removed a trench mask in roughly 12 s instead of 80 s on QM72. On QM24 confirmed teams fell from four to one. Reverted in `af04e3b6e`. | Keep `cull_hijack_enabled` off by default. A robot parked in a camera blind spot looks stationary too. Test positive evidence of a mask transfer before culling. `cull_low_prob_max` alone has no effect. |
| Can high SAM confidence protect objects from eviction? | `evict_prob_immune=0.8` on 2026 Curie QM8–10 auto and QM11 full. Coverage slipped for 2724 and 1024. [Registry notes](../web/job_config.py), `3b8020f2b`. | Leave off. Revisit with a signal that distinguishes stationary equipment from a real parked robot. |
| Does matching embeddings within each camera improve relinking? | `fused_per_cam_relink=true` blocked useful cross-view relinks. Curie QM8 misidentification increased from 12.5 to 14.0 seconds. 2025 HOP QM2 was flat. [Registry notes](../web/job_config.py), `b23b8cb72`. | Leave off. Revisit if a different embedder produces more same-camera matches above the threshold. |
| Can coasting recover collapsed masks? | [QM11 blue-gap trials](selective-mask-prop-blue-gap.md) with overlap thresholds 0.90, 0.95 and 0.97 and kill-coasting yielded identical results. Five of seven killed windows began converged. `7748e7d43`. | Leave kill-coasting off. Test evidence available before the window opens. Selective propagation itself is now on. |
| Can extra threads speed up three cameras? | [Issue 3](https://github.com/Paradox2102/frc-vision-scorer/issues/3) reports 444.6 s sequential versus 468.5 s threaded on one 96 GB host. The thread pool shared an interpreter. [Process workers](../web/field/process_views.py) arrived in `fbbfec3c4`. | Prefer the launcher worker recommendation. Revisit threads if profiling shows lower interpreter contention. |
| How many processes help? | [Paired Curie trials](../benchmarks/CONCURRENCY.md), `3bce0316d`. Two workers cut one minute of RTX PRO 6000 tracking from 78.69 to 68.63 seconds. Three saved another 1.73 s but raised peak memory. Two staggered jobs improved queue time on four hosts. | Compare admitted worker counts and memory. Time the first result and whole queue separately. Check identity changes on longer matches. |
| Is 5 fps still the baseline? | After scaling frame budgets with tracking rate, the [November sweep](../web/job_config.py) favoured 10 fps on four labelled matches at greater cost. Single runs, `cdcbcc7a1`. | Balanced uses 10 fps. Express duration controls at the 5 fps reference. Repeat the four-match comparison before changing defaults. |

### Four simultaneous SAM 3 matches

The [four-worker benchmark](../deploy/runpod/JARVIS.md#measure-parallel-throughput)
can limit nested CPU pools with `--four --balanced`. Automatic sizing allowed
up to 64 JPEG loaders on the 28-vCPU Blackwell VM. The candidate uses 16
across four processes and writes each image directly into its batch slice.
It keeps 10 fps, all three cameras and the original SAM 3 weights.

On an M4 Pro, four simultaneous 48-frame loads from Curie QM8–11 took a
median 185.6 ms before and 176.1 ms after across six alternating trials,
with one Torch thread in both cases. All normalized tensors matched byte
for byte. These timings cover CPU loading only. The reference GPU batch
finished in 1,854.39 s with 62.82% correct IDs, 1.62% wrong IDs and 77.31%
coverage on 3,085 visible QM8 samples.

On the same on-demand RTX PRO 6000 Blackwell VM configuration, the
four-worker candidate reached final labels in 1,692.31 s (8.51 matches/hour
versus 7.77). Total SAM 3 time across the four jobs fell 2.55%. Most of
the time savings came from scanning the clock, calibration and frame export.
All 6,819 scoreboard frames agreed. QM8 reached 64.96% correct IDs, 1.91%
wrong IDs and 78.05% coverage. At about 36.6 seconds of annotated playback,
the candidate labelled 2724 as 6497. The trial yielded 66 additional correct
IDs and nine additional wrong IDs. Keep the concurrency profile opt-in until
repeats across labelled matches establish the error rate. Compare both
the number of wrong IDs and changes in per-robot scoring attribution.

### Shared SAM 3 encoder

On the local changes based on `542dbf73a9`, `--four --shared` added one CUDA
weight owner and a 6 ms image batching window to the balanced configuration
above. On one on-demand Jarvis RTX PRO 6000 Blackwell VM, Curie QM8–11
used 40.37 GiB peak instead of 51.30 GiB. Only 2,423 of 11,899 images ran
in batches. There were 9,476 single calls, 1,123 pairs, 59 triples and no
groups of four. Total tracking time across workers rose 5.05%. Time to
all labels rose from 1,692.31 to 1,796.20 s, and session cost rose from
$1.389 to $1.486. One trial per configuration at $2.19/hour.

All scoreboard frames agreed. Estimated robot shares changed by at least
one point in 102 of 911 scoring events. On the same 3,085 visible QM8
samples, correct IDs fell from 2,004 to 1,999 and wrong IDs fell from 59
to 58. Coverage rose from 78.05% to 78.78%. Compare by labelled team
because the inferred slot order of 2637 and 2724 changed. No other match
had hand labels. Keep sharing experimental. Test bounded lookahead within
each video to fill batches without waiting for another scorer, then repeat
the identity and attribution checks before changing defaults.

### Predictive frame batches and asynchronous CUDA

The local changes on `511a833c` added `--four --predictive` to the same
Curie QM8–11 Blackwell benchmark. Four workers share weights, encode up to
four consecutive frames per call and use CUDA events to consume features
in order. The next batch starts with two frames left. Compared with
cross-match batching, calls fell from 10,658 to 3,472 but encoded images
rose from 11,899 to 13,821. Summed tracking time rose 1.48% to 4,233.90 s.
Time to all labels fell 26 s to 1,770.23 s, still 78 s slower than balanced.
Peak memory reached 47.53 GiB. Jarvis reported $1.440 for the session.

On 3,085 visible QM8 samples, correct IDs fell to 1,965 (63.70%), wrong
IDs to 56 (1.82%) and coverage to 77.27%. At annotated 1:55.9 both
balanced and predictive tracked the same position beside the blue hub,
but only balanced named 2637. All 6,819 scoreboard frames matched.
Robot shares changed by at least one point in 95 of 911 events versus
balanced. One trial per mode. Keep predictive opt-in. Measure discarded
prefetches at prompt changes and profile the temporal tracker separately
before increasing batch size. Repeat with more labelled matches.

### Adaptive lookahead and temporal caches

Local changes based on `511a833c`, same Curie QM8–11 recordings and
settings, one Jarvis RTX PRO 6000 Blackwell VM. The [adaptive benchmark](../deploy/runpod/JARVIS.md#measure-parallel-throughput)
limits prefetch to active propagation windows, grows from two frames to
four and caches immutable score decisions and position embeddings. A
three-object, 48-frame QM8 probe preserved all masks and IDs. CUDA event
intervals for selection fell from 65.2 to 6.6 ms, although host time
inside selection remained about 910 ms. The adaptive image encoder and
temporal attention intervals were 1,527 and 1,253 ms on overlapping streams.

The four matches reached final labels in 1,580.03 s (9.11 matches/hour),
6.6% faster by elapsed time than balanced and 10.7% faster than fixed
lookahead. Jarvis reported $1.272 including the probe. Peak usage was
47.62 GiB. The tracker consumed 11,899 of 12,225 encoded images. Total
tracking time fell to 3,673.94 worker-seconds. All 6,819 scoreboard frames
agreed with balanced. Robot attribution shifted by at least one point
in 94 of 911 events.

On the same 3,085 visible QM8 samples, 1,983 IDs were correct (64.28%),
58 were wrong (1.88%) and coverage was 77.96%. The inferred red roster
order changed. Compare by labelled team. At 1:55.9 the track for 2637
still lacks its number. One trial per mode with only one labelled match
does not establish accuracy parity. Keep opt-in. Repeat on independent
labels and isolate the remaining attention and host synchronization cost.

### Short identity gaps and temporal attention

Local changes based on `511a833c`. Use the [parallel benchmark](../deploy/runpod/JARVIS.md#measure-parallel-throughput)
with `--four --continuity` for Curie QM8–11 on one on-demand Jarvis RTX
PRO 6000 Blackwell. Compare with the saved adaptive trial above. The
PyTorch path broadcasts one rotation grid over memory frames. The 48-frame
probe preserved all masks and tracker IDs. The attention interval fell
from 1,204 to 1,179 ms over 1,128 calls, with no fallbacks. The inclusive
tracker interval rose from 2,031 to 2,072 ms.

Four simultaneous matches finished in 1,670 s (8.62 matches/hour).
Tracking took 3,644.85 worker-seconds, down 0.8%. Mean analysis time
rose from 360.79 to 412.48 s per match. Jarvis reported $1.370 over
37:52 from request to release. Peak usage was 47.73 GiB. All 6,819
scoreboard frames agreed with adaptive. Individual attribution changed
by at least one point in 42 of 911 events.

The match-seeded lineup and short-gap recovery yielded 1,997 correct
IDs (64.73%) and 57 wrong (1.85%) on 3,085 visible QM8 samples. Coverage
stayed at 77.96%. Removing only the recovered names from a copy cost six
correct samples for 2637 near 1:55.9 and removed no wrong ones. The
combined run lost nine correct samples for 6497. Keep opt-in. Repeat
on independent matches and measure game piece analysis and frame export
before drawing throughput conclusions from the isolated attention probe.

### Overlap game-piece inference, decoding and export

Local changes based on `511a833c`, [four-way pipeline](../deploy/runpod/JARVIS.md#measure-parallel-throughput)
with `--vm --four --pipeline` on the same Jarvis RTX PRO 6000 Blackwell
configuration and Curie QM8–11. Start piece prediction before robot evidence,
then join before masking and projection. Read ahead six raw frames, use
two export workers per match and skip unused colour conversions in sparse
passes. Compare with the preceding continuity trial. Local QM8 checks
matched 72 decoded frames, 120 JPEGs and 60 launch clips byte for byte.

All labels arrived in 1,509.36 s (9.54 matches/hour), 9.6% less elapsed
time. Jarvis reported $1.268 over 35:16 including setup and transfers.
Mean frame export fell from 39.91 to 10.97 s, analysis from 412.48 to
305.51 s and airborne tracking from 50.13 to 38.32 s. Game piece prediction
averaged 98.41 s including CPU transfer. The loop waited 2.15 s for it.
All 1,367 floor piece snapshots and 6,819 scoreboard frames agreed.
Airborne events rose from 12,634 to 12,673 and 55 of 911 scoring changes
shifted individual credit by at least a point. Those changes lack ground truth.

Inferred red slot order changed. Scored by team at the same 3,085 visible
QM8 samples, correct IDs rose from 1,997 to 2,001 and wrong IDs fell from
57 to 49. Mean coverage fell from 77.96% to 77.41%. At 2:10.9 in the
annotated replay the new run loses 2724 near the blue hub. Keep concurrency
opt-in pending repeated trials on independent hand labels. Next isolate
tracking variability and measure contention during final labelling.

### Scheduled SAM 3 memory and re-entry after occlusion

Local changes based on `511a833c`. The [scale benchmark](../deploy/runpod/JARVIS.md#compare-four-five-and-six-scorers)
overlaps memory eligibility readback with subsequent GPU work and gives
the image encoder two frames of lead. In each 48-frame QM8 probe all masks
and IDs agreed. Host time in memory selection fell from 818–831 ms to
3.1–3.3 ms. Clip time fell from 2.66–2.70 s to 2.60–2.61 s. Timings overlap.

Each wave used one fresh on-demand Jarvis IN1 RTX PRO 6000 Blackwell
container at $2.19/hour. Four scorers processed QM8–11. Five added QM12
and six also added QM13. Cost includes setup and transfers.

| Scorers | Through final labels | Matches/hour | Session | Per match | QM8 correct / wrong | Mean coverage |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 24:41 | 9.72 | $1.176 | $0.294 | 64.93% / 1.59% | 77.41% |
| 5 | 30:36 | 9.80 | $1.496 | $0.299 | 63.21% / 1.62% | 77.55% |
| 6 | 36:21 | 9.91 | $1.709 | $0.285 | 64.51% / 1.62% | 78.01% |

On the same 3,085 visible QM8 samples, removing the short-gap re-entry
labels from copies of each replay cost two correct samples for 2637 at
0:43.6 with no change in wrong labels. The five-way inferred slot order
changed, so compare by team. The six-way inferred roster missed 8595
in QM12. There is only one labelled match and one run per size.

All 6,819 common scoreboard frames and 1,367 floor piece snapshots agreed
between these three runs. The container used Tesseract 4.1.1. Its mean
absolute error over the eight common alliance totals was 22.375 points
versus 17 on the previous VM with Tesseract 5.3.4. The earlier container
also reproduced these QM8–10 scores. Hold the OCR build fixed in future
comparisons. Keep this mode experimental. Prefer four for turnaround
and test sustained six-way throughput on repeated matched workloads.

## Historical material

The [original 77 profiles](../scripts/archive/qm8_profiles.py) are evidence of earlier experiments. Their omitted settings inherit today's server defaults. Some now resolve identically. For a historical investigation use `scripts/ab_qm8.py --historical-profile NAME` with the original revision's settings and Manta access. Check resolved differences first. The normal `--profile` list contains maintained comparisons with explicit switches and defaults to one baseline. Its auto-path scores use Manta. The contributor commands use the hand labels in this repository.

The [July default review](default-on-ab-2026-07-20.md), [older re-identification test](acceptance/reid.md), [technology review](tech-upgrade-review-2026-07.md) and [swarm proposal](max-quality-swarm-plan-2026-11.md) describe past work. For current capabilities use [installation](installation.md), [testing](testing.md) and [benchmarks](../benchmarks/README.md).

For a new entry, record the change, revision, match keys, sample size, effective settings, timing and quality trade-offs. Include a reason to revisit or retire the idea. Keep private footage and logs out of the entry.
