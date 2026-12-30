# Whole-match scoring and optional SAM 3 overlays

New jobs use detector tracking, solve team paths with S4 after the last frame and refine their positions. Scoring and shooter attribution use the original evidence. Select a calibrated match with a six-team roster. The live preview is provisional. Once finalization completes, the replay, team scoring events, autonomous paths, fuel attribution and scouting exports all use the solved team paths. An existing replay keeps the result it recorded.

## Fill missing robot positions

After the solver assigns team names, the [motion model](robot-motion-2026-12-30.md) fills high-confidence gaps between observations up to three seconds apart on six-team, 10 Hz paths. It preserves all measurements and existing estimates and stops at processing breaks. Added rows appear in the replay and autonomous paths with `state=estimated` and `source=motion_estimate`. They do not supply evidence for scoring events or shooter attribution. This CPU step does not decode the video again.

Inspect `summary.whole_match.motion_fill` for status, added positions and duration in seconds. Unsupported paths are skipped. If inference fails, the original solution is used and the error is recorded. The launcher installs `motion.pt` and `refine.pt` from `models/robot_motion/` through Git LFS. To disable gap filling alone, set `{"whole_match_motion":false}` per job, disable `whole_match_motion` in Debug Settings or start with `WHOLE_MATCH_MOTION=0`.

## Compare whole-match models

The `whole_match_models` setting selects the models for final paths. All four modes use the same detector settings, live tracker, digit reader, judge and whole-match team assignment algorithm. Changing the appearance vectors can still change which team wins an assignment. The cross-match gallery is separate.

| Mode | Appearance in the whole-match solver | Position treatment |
|---|---|---|
| `standard` | S4 | Three-point smoothing and motion-only filling of missing rows |
| `appearance` | VisionNet | Same as standard |
| `learned` | VisionNet | Linker checks gaps, MotionNet can replace linear estimates, protected Refiner replaces the three-point smoother |
| `refine` (default) | S4 | Start with standard paths and apply protected Refiner. Keep the original positions for live-slot matching, event credit and shooter attribution |

To keep S4 and turn off refinement, set `{"whole_match_models":"standard"}`. Use `git lfs pull -I "models/robot_motion/*.pt" -X ""` for the experimental weights. Restart the scorer after code changes. For a paired run, see the [full-match study](robot-model-full-runs-2026-12-30.md). The two Refiner modes require solved 10 Hz paths for six teams. Setting `whole_match_motion=false` turns off gap filling and adjustment in all modes. The selected position smoother still runs.

Check `summary.whole_match.models`, `embedding_dim` and `motion_fill` on the completed replay. For `refine`, each row retains its original coordinates in `attribution_field_pos`. If an experimental model fails, the scorer retries the standard solver and records `requested_models` and `model_error`. Named development runs reject such a fallback.

## Choose a robot detector batch size

For a single match, choose **Robot detector batch size** on the upload form. The server default is **1**. Sizes 1–8 are available for detector tracking. The form returns to the server setting after submission. For multiple matches, use **Debug → Settings → Tracking backend → detector_batch_size** until restart, or set `DETECTOR_BATCH_SIZE` at launch. A per-job override such as `{"detector_batch_size":8}` takes precedence.

Larger batches use more GPU memory and can change team assignments. On the [four reference broadcasts](detector-batching-2026-12-28.md), eight images per call reduced tracking time by 10.2% and full match time by 1.3% overall. SAM and split detector models still process one image at a time.

## Render masks on demand

Open **Replays**, select the match and press **Render SAM 3 overlay**. The renderer waits for the scorer GPU and prompts SAM 3 with each usable main-camera robot box. It skips ghosts and interpolated positions. It needs the original video and [SAM 3 weights](installation.md#choose-the-reader-and-set-the-keys). **Re-render standard video** restores the default video on a detector replay.

The overlay replaces the HUD video and thumbnail on success. It leaves the recorded boxes, paths, scoring events and fuel data alone. To request it through the API, send `POST /api/replays/{id}/render?sam3_overlay=true`. Check `render_stats.sam3_overlay_masks` for the mask count. Selecting **SAM 3** as a tracking backend in debug mode instead runs mask propagation during analysis.

## Check the result

- Look for `summary.tracking_backend_used = "detector"`, `summary.whole_match.status = "complete"` and `summary.path_source = "whole_match"` in `meta.json`. The scouting export includes `path_source` on the match. Review slots B1–B3 and R1–R3 follow the match roster. A robot's `tracking_slot` is the live slot that supplied its box, when available.
- Score events follow the robot linked to the live slot at that instant. An event without a matching path stays unassigned. Alliance scores still come from the broadcast. Ball and launch observations use their original video time and field position to find the solved team before the point model runs. Team credit remains an estimate.
- With no selected match or a partial run, the scorer skips the solve. On a solver failure it keeps the tracker result and records a warning. To intentionally use tracker labels set `{"whole_match":false}` in the job configuration. For a historical SAM 3 comparison also set `"tracking_backend":"sam3"`.
- [Paired tests on real and simulated matches](whole-match-seasons-2026-12-28.md) motivated the default. Difficult crossings and unreadable bumpers can still produce identity errors.

## What we learned from FRC Vision Scout

Thank you to Jonathan Norris for [introducing FRC Vision Scout on Chief Delphi](https://www.chiefdelphi.com/t/frc-vision-scout-open-scouting-data-from-match-video/527504) and sharing his [source code](https://github.com/jonathannorris/frc-vision-scout/tree/a741ede38d2d9cb943c8f8d4fefdbdd8bb705d63), [models](https://huggingface.co/jonathannorris/frc-vision-scout) and [match exports](https://frcscout.app/data). We used his published tracks to compare robot positions on Hopper QM45 and his scoring estimates to study fuel attribution at Curie.

His detector-based approach prompted us to test whether our [existing whole-match solver](whole-match-2026-12-20.md) could maintain tracking accuracy without SAM 3 mask propagation. The paired runs below compare two Parallax configurations on the same footage.

## Reproduce a paired run

Use the [local scorer](development.md#first-match) with a calibrated event, a six-team roster, the bumper detector, S1 digits and S4 appearance weights. Use the same machine and reader for both runs. The commands below turn off the cross-match gallery so the first run cannot populate it for the second. They leave the other scoring stages enabled while skipping announcements, robot-height export and deferred HUD rendering. Choose new names for repeats.

```bash
./parallax dev prepare 2026hop_qm45
./parallax dev run 2026hop_qm45 --name masks --config-json '{"tracking_backend":"sam3","whole_match":true,"gallery_enabled":false,"event_lineup":false,"announcer":false,"robot_height_sidecar":false,"hud_post_render":false}'
./parallax dev run 2026hop_qm45 --name boxes --config-json '{"tracking_backend":"detector","whole_match":true,"gallery_enabled":false,"event_lineup":false,"announcer":false,"robot_height_sidecar":false,"hud_post_render":false}'
./parallax dev compare masks boxes
./parallax dev compare masks boxes --whole-match --measured-only
./parallax dev compare masks boxes --whole-match
```

For one replay, use `./parallax dev evaluate --name boxes --whole-match` or pass `--replay ID`. The default evaluation reads the finalized replay. Add `--whole-match` to inspect the original solver output, including older experiments where those paths were saved separately. Add `--measured-only` with that flag to exclude interpolated positions. The replay uses roster slots and the solver file uses segment IDs, so counts of slot changes can differ. All three scores use the same visible hand labels. In the comparison, `time_s` includes final labels and the extra solve. The `tracking_s`, `analysis_loop_s` and `whole_match_s` rows show tracking, frame analysis and finalization respectively.

### Background evidence reuse

Whole-match jobs use native analysis frames for S1 and S4 by default. A single worker handles one batch while analysis collects the next. This saved [3.5% overall on three full-camera matches](evidence-reuse-2026-12-29.md), with small differences in team assignments. San Diego was slower. Compare the sum of `analysis_loop_s` and `whole_match_s`, then check full wall time and label accuracy.

Set `{"whole_match_reuse":false}` per job, turn off `whole_match_reuse` in Debug Settings or launch with `WHOLE_MATCH_REUSE=0` to collect evidence in a separate video pass. This leaves whole-match scoring enabled.

In `summary.whole_match`, check `reused` to confirm the worker supplied the evidence. If collection fails or the roster or frame sequence differs, the scorer retries from video. A named development run rejects that fallback for a reuse experiment. Check `reuse_error` for collection failures. The `analysis_evidence_s` timer covers time spent in the analysis thread on copying, scheduling, waiting and cleanup. It includes `evidence_copy_s`. The `evidence_worker_s` timer measures background work that overlaps analysis. Adding these counters to wall time would count work twice.

## What happens in the job

- **Detector only** runs the same per-view detector, image-space association, optional appearance matching and field fusion used ahead of selective SAM. It skips mask model loading, ambiguity windows and propagation. `selective_mask_prop=false` cannot enable uniform masks for this backend.
- **Whole-match paths** keep the fused detections before slot filtering, including unassigned detections. Analysis supplies S4 crops and S1 reads from calibrated panels. The solver uses them after window labels and the position correction. Each sample uses its active camera slice and the source frame clock. The [solver](whole-match-2026-12-20.md) links detections over each processed range and can use later reads to identify earlier positions. It never reads hand labels.
- The job writes `whole_match.json` next to `meta.json` and records totals, roster and timing in `summary.whole_match`. Each row has a team, field position in metres, path segment and evidence source. A `visible` row comes from a fused detection or a projected bumper. An `estimated` row fills a bounded gap of up to two seconds between measurements. Either kind can have a wrong team. These paths describe the machine result at finalization and do not incorporate later manual corrections.
- A partial job skips the solve. A failure leaves the ordinary replay available with a warning. Named development runs reject a requested result if it failed or is missing. Whole-match comparisons also check recorded corner versions, camera orientation, processing ranges and the source frame grid. For diagnostics, download `/api/replays/{id}/download/data?whole_match=true` or inspect the replay summary locally.

## Scoring and export checks, 28 December 2026 UTC

- **2026 Hopper QM45** ran end to end on the local RTX 3090 with the Speed preset (5 fps) and a 4-bit local judge to share GPU memory. At a 1 m radius, 98.49% of 3,436 processed visible hand samples matched the correct team. The event export matched all 4,852 in-clock positions (612 auto and 4,240 teleop) and the saved point assignments for 167 score changes. Of 843 individual score events, 746 linked to a team and 97 remained unassigned. The point model can still distribute residual alliance points. Export agreement checks the data flow. It does not measure the accuracy of individual shot credits.
- **2026 Curie QM8 auto** rendered 261 frames with no SAM masks by default. Requesting the overlay generated 963 masks. The video changed and checksums stayed identical for replay metadata, solver paths, fuel data and the draw list.
- **Saved solver outputs** from 2025 Hopper QM2, 2025 Manta Sim QM5, 2026 San Diego QM14, 2026 Curie QM8 and 2026 Woven 109 QM109 retained all 41,996 in-clock team positions at export precision in a separate loader check. The 2023 and 2024 Curie recordings lacked a detected clock. Those recordings support path spot checks only.

## Paired experiment, 28 December 2026 UTC

These runs predate the change to scoring. In the tables, ordinary labels refer to the earlier tracker output.

Local changes based on `fb85ce493`. A single RTX 3090 ran Balanced jobs sequentially at 10 fps with one worker. The reader was local Gemma with S1 digits for final windows. The two backends used the same recording, roster, camera fits and frame grid within each pair. Each backend ran once per recording. The experiment compares team identity and position, without checking fuel attribution or validating a leaderboard.

A correct sample needs the right team within 1 m under one-to-one position matching. All processed, visible hand-labelled samples count, including blanks and misses. The strict check uses 0.5 m. Misidentification is in robot-seconds. The evaluator samples every 0.25 s. Adjacent samples are correlated.

### Curie QM8, autonomous window

Five hand tracks, 467 visible samples. The detector job ran first. Both jobs kept the usual verified-only gallery setting. These were short integration checks. The full Hopper trial disabled the cross-match gallery on both sides and reversed the order.

| Tracker | Output | Correct within 1 m | Wrong | Correct within 0.5 m | Misidentified |
|---|---|---:|---:|---:|---:|
| SAM 3 | Ordinary | 365 | 0 | 311 | 0 s |
| SAM 3 | Measured paths | 426 | 0 | 363 | 0 s |
| SAM 3 | Paths with estimates | 439 | 0 | 376 | 0 s |
| Detector | Ordinary | 361 | 1 | 310 | 0.25 s |
| Detector | Measured paths | 425 | 1 | 364 | 0.25 s |
| Detector | Paths with estimates | 438 | 3 | 375 | 0.75 s |

The detector path assigned 9066 at Team 3128's reference position near source frames 733, 749 and 1004. At 733 and 1004 the nearby 9066 row was estimated. At 749 the measured 9066 row was 9 cm from the reference, with the measured 3128 row 53 cm away. A nearest-position mismatch alone cannot prove a sustained swap. This matters because only five of the six robots have hand tracks here.

### Hopper QM45, full match

**Detector-only tracking with whole-match paths finished 16 minutes 42 seconds sooner and got seven fewer samples right than SAM 3 with the same solver.** The recording has 3,436 processed visible samples across six robots. The two jobs differed only in `tracking_backend` among their effective settings. Both used all 1,717 analysis frames, with matching camera orientation, main and corner calibration versions, processing ranges and roster. Neither recorded a tracker degradation or reader error.

| Tracker | Output | Correct within 1 m | Wrong | Blank | Miss | Correct within 0.5 m | Misidentified |
|---|---|---:|---:|---:|---:|---:|---:|
| SAM 3 | Ordinary | 2,425 (70.58%) | 109 | 660 | 242 | 2,136 | 27.25 s |
| SAM 3 | Measured paths | 3,242 (94.35%) | 6 | 0 | 188 | 2,783 | 1.50 s |
| SAM 3 | Paths with estimates | 3,377 (98.28%) | 8 | 0 | 51 | 2,861 | 2.00 s |
| Detector | Ordinary | 2,253 (65.57%) | 122 | 678 | 383 | 2,006 | 30.50 s |
| Detector | Measured paths | 3,227 (93.92%) | 9 | 0 | 200 | 2,779 | 2.25 s |
| Detector | Paths with estimates | 3,370 (98.08%) | 9 | 0 | 57 | 2,859 | 2.25 s |

For Team 2102, the detector job went from 148 to 526 correct out of 546, with zero wrong and 20 missed after solving. SAM 3 went from 177 to 524, with three wrong and 19 missed. Across all teams the two path outputs got 3,359 samples right together. SAM 3 got another 18 right and the detector got another 11 right.

The [Vision Scout export](https://frcscout.app/data/2026hop_qm45/frames.json) covers a smaller intersection of 3,374 visible samples under the original comparison's time alignment. On those exact team and frame pairs, Vision Scout got 3,179 right and one wrong, leaving 105 blank and 89 missed. Our SAM paths got 3,315 right and eight wrong. Our detector paths got 3,308 right and nine wrong. For 2102 alone the counts were 505, 506 and 508 correct out of 528, respectively. The export withheld more names and made fewer wrong assignments. The recording was used in development, so this comparison cannot establish performance at a new event.

### Time to final labels and paths

| Recording | Tracker | View tracking | Window labels | Extra pass | Total wall time |
|---|---|---:|---:|---:|---:|
| Curie auto | SAM 3 | 194.43 s | 183.23 s | 10.60 s | 503.7 s |
| Curie auto | Detector | 38.27 s | 44.10 s | 10.68 s | 214.0 s |
| Hopper full | SAM 3 | 1,143.46 s | 166.57 s | 59.48 s | 1,848.8 s |
| Hopper full | Detector | 154.76 s | 174.43 s | 61.49 s | 847.0 s |

The total includes setup, analysis and finalization. The Curie SAM job spent 163 seconds reloading the local reader before window labels, which exaggerates its wall-time disadvantage. Both Hopper jobs allowed up to 480 seconds for local reader startup and finished loading in under 30 seconds per start. Hopper's selective SAM pass used 1,623 of 1,717 main frames, 973 of 983 left frames and 964 of 983 right frames. Detector-only used zero mask frames. The detector job cut tracking time by 86.5% and total time by 54.2%. Its extra pass spent 60.95 seconds gathering evidence and 0.52 seconds solving. Sharing the first decode and reusing crops are the next places to test for speed.

### Where to be cautious

Three previously correct detector samples for 238 became wrong when a 2102 estimate was closer to the hand position at source frames 4304, 4364 and 4380. Three other wrong samples became correct, so the total of nine hides this change. In an offline check, withholding estimates within 1 m of a measured ally removed one wrong assignment on Curie. On Hopper it cost one correct sample for each backend and prevented zero errors. Keep that rule out of the scorer.

Skipping SAM alone cost 172 correct samples on Hopper with the earlier labels. The paired result supports using the detector together with whole-match paths. See the [subsequent season checks](whole-match-seasons-2026-12-28.md).
