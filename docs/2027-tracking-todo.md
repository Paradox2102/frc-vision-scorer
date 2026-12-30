# Parallax 2027 tracking to-do list

**Start with R1 for robot identity, R2 for detector speed or P1 for game pieces.** These three can start independently. Each checkbox is one chat. The piece work assumes relatively few objects and uses 2025 CORAL and ALGAE to exercise different shapes and classes. The actual 2027 game will determine the classes, counts and interactions.

Copy this into a new chat and change the task ID.

> Work on R1 only in `docs/2027-tracking-todo.md`. Read its prerequisites and the shared checks. Run the experiment, report the trade-offs and link the evidence beside the checkbox. Mark it done if the question is answered, even if the candidate lost. Leave production defaults unchanged.

## Robot tracking and identity

- [x] **R1 · Can we skip routine Gemma lineup comparisons?** [Results and wrong-team intervals](lineup-comparisons-2026-12-28.md) · Skipping saved 97–403 s per match but extended a wrong name for team 51 in both Hopper QM2 trials. Keep the default.

  **Protocol.** Run a matched pair on Hopper QM45 with the current detector and whole-match solver. Change only `window_labels_lineup_min_p` to `1.01` for the candidate. Verify that [lineup comparisons](../web/field/window_labels.py) stop while S1 digits, live reads, panel evidence and S4 appearance remain available. Repeat on the other three labelled broadcasts. Report time saved through final labels, requests avoided and every newly wrong team interval. Check San Diego QM14 near source frame 8016 and Curie QM8 near 8595.

- [x] **R2 · Batch robot detections at full precision.** [Timings, memory, changed boxes and paths](detector-batching-2026-12-28.md) · Eight images per call saved 10.2% in tracking and 1.3% overall across four matches. Peak corner memory rose by up to 1.4 GiB and two misses for 4191 repeated. Keep one by default.

  **Protocol.** Compare one image with eight per call, grouping compatible views by model and shape. Start at [make_frame_detect_fn](../web/app.py) and the [per-view tracking loop](../web/field/mask_tracker.py). Keep motion checks and track updates in frame order. Check short final batches, changes of camera layout and cancellation. Report main and corner timings, peak memory, changed boxes and final path quality.

- [x] **R3 · Reuse evidence across video passes.** [Evidence, timings and path disagreements](evidence-reuse-2026-12-29.md) · Background reuse is on by default. Three full-camera matches saved 71 s overall with two fewer correct samples out of 9,857. San Diego slowed down. The separate main-only trial saved 33.6 s.

  **Protocol.** Trace each decode, crop and embedding in [analysis](../web/app.py) and [whole-match preparation](../web/field/hindsight/job.py). Pick the largest duplicated operation and remove it behind an experiment setting. Keep a bounded queue and the existing fallback. Verify source frame numbers, calibration changes, crop scale and deinterlacing before reusing data. Compare evidence, paths, elapsed time and peak memory against the original pass.

- [ ] **R4 · Recover team identity after crossings.** Use R1's disagreements and fresh same-alliance crossings. Compare the current [appearance gallery](../web/field/hindsight/whole_match.py) with one that requires fresh evidence after a risky join. Use confirmed digits and appearance first. Test a targeted judge call only where they disagree. Report time to recover, wrong-team seconds, unnamed time and calls per match. Keep future matches out of the reference gallery.

- [ ] **R5 · Test lower precision after R2.** Hold batch size fixed. Compare FP32 with FP16 separately for the main and corner detectors. Trace changed or missing boxes through to team paths. Report end-to-end savings and recommend a precision for each view, including cases where FP32 should stay. Test compilation separately only if detector time still dominates.

## Game-piece identification and tracking

- [ ] **P1 · Build a small piece benchmark.** Use the [2025 footage and existing work](2025-game-piece-tracking.md), starting with Hopper QM2. Select clips with empty carpet, stationary and moving pieces, nearby lookalikes, robot occlusions and overlapping views. Reserve another event for evaluation. Label class, time, visibility and location, with persistent IDs only where a piece can be followed. Run the [existing detector and tracker](../scripts/algae_and_pieces.py) and report baseline errors by class. Keep clips and labels private.

- [ ] **P2 · Detect and merge distinct piece types.** After P1, use [the 2025 detector](../web/field/ground_pieces_2025.py) as the first implementation. Separate season-specific appearance, physical dimensions and projection rules from shared observations. Preserve class, time, camera, confidence and position. Check that one piece seen by two cameras counts once and two close pieces stay distinct. Report per-class precision, recall, position error, duplicates and runtime on P1.

- [ ] **P3 · Keep piece IDs through brief obstructions.** Replay fixed P2 detections through [FieldPieceTracker](../web/field/piece_tracker.py). Test changing frame rates, two similar pieces crossing, a robot hiding a piece, a camera cut and a clear view of empty carpet. Compare elapsed-time motion and expiry rules with the current per-step limits. Report ID switches, broken tracks, recovery time and how long false tracks persist. Mark estimates separately and allow an unknown ID after an ambiguous gap.

- [ ] **P4 · Link pickups and releases to robots.** Combine P3 tracks with solved robot paths. Reuse lessons from [2025 possession](../web/field/reef_possession.py) and [release detection](../web/field/reef_releases.py). Label a small set of pickups, carries, drops, releases and drive-bys, including two robots beside one piece. Require positive evidence beyond a piece disappearing. Report event precision and recall, timing error, wrong-team assignments and unassigned events. Leave scoring rules to the season.

## Once 2027 footage exists

- [ ] **K1 · Check what transfers before retraining.** Follow the [kickoff calibration guide](2027-kickoff-calibration-retrain.md). Verify field coordinates and camera layouts. Use unchanged robot and identity models first. Configure actual piece types and test the P2–P4 components that fit the game. Evaluate on footage held out from tuning. List which components can ship, which need new examples or weights and which assumptions failed.

## Shared checks

- Use the [experiment protocol](experiments.md) and [reference matches](development.md#reference-matches). The four labelled broadcasts are 2025 Hopper QM2, 2026 Hopper QM45, San Diego QM14 and Curie QM8. Curie QM8 has five hand tracks. QM11 is for visual review only.
- For robot changes, keep video, roster, calibration, hardware, sampling, reader and unrelated work fixed. Verify completion, actual backend, reader errors and `summary.path_source`. Report per-match correct team within 1 m and 0.5 m, wrong-team seconds, blanks and misses. Separate measured positions from estimates. Review regressions even if the pooled score improves.
- Time single-match completion separately from queue throughput. Report the affected stage and full wall time, with repeat variation where practical. Separate 2026-only analysis cost from reusable work. Run focused tests for code changes and record the result and decision in [experiments](experiments.md).

## Why these tasks come first

The [Hopper comparison](whole-match-jobs.md#time-to-final-labels-and-paths) spent 174 seconds on window labels and 61 seconds preparing and solving paths. Only 0.52 seconds went to the solve itself. On December 28, 2026, an offline check of four older SAM 3 traces found 42 wrong samples with all prior names, 42 with only digit-confirmed names and 191 with no prior names. The same total hid individual regressions. R1 tests the current pipeline directly.

On a local RTX 3090, batching eight full-precision inputs cut median detector time from 8.53 to 6.34 ms per main image and 25.56 to 21.04 ms per corner image. The [Vision Scout timing study](https://github.com/jonathannorris/frc-vision-scout/blob/a741ede38d2d9cb943c8f8d4fefdbdd8bb705d63/docs/architecture.md#processing-time) motivated these checks. Detector timings alone cannot predict final match time.

Dense FUEL counting, hub trajectories, alliance score splitting and 2025 scoring geometry are outside this list.
