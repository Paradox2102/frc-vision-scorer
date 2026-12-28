# Detector tracking and full-match scoring in Blood

28 December 2026 UTC · `codex/parallax-blood` · [Run the scorer](blood-native.md) · [How the paths work](whole-match-jobs.md)

## What changed

The branch merged `79d1f58aa` from main in `a95bed2b0`. Both applications now default to detector tracking with no SAM predictor in the scoring path. Blood handles camera association, the full-match solve, review identities, score attribution, replay rendering, scouting metrics and exports. You can still request SAM 3 masks on a saved replay. The separate [historical Vast.ai experiment](blood-pipeline.md) used an earlier hybrid application.

The [model manifest](../web/host/model-files.txt) is the complete Python file list in a clean scorer distribution. At `b53821743`, the 16 files totaled 2,942 lines. Python on main at `79d1f58aa` totaled 94,002 lines under `web/` and 3,748 under `launcher/`. This comparison counts comments and blank lines. Tests, training, research tools and deployment administration are outside those directories. The browser client remains JavaScript.

## Local run

Each detector job processed Curie qualification 8 on the same RTX 3090 with an independent working directory, a fresh database, the same recorded video, local event data and calibration files. Both used the main and corner det_v5 checkpoints, PARSeq S1, S4, local Gemma, announcer transcription and deferred H.264 rendering. We used the same local job driver and explicit settings for both jobs.

```json
{
  "auto_period_only": false,
  "tracking_backend": "detector",
  "whole_match": true,
  "sam3_track_fps": 10,
  "team_reader": "jev",
  "vllm_phase_exclusive": false,
  "window_labels_reader": "student_only",
  "window_labels": true,
  "window_labels_lineup_min_p": 0.9
}
```

The `jev` reader URL was pinned to loopback. The host used cached model files in offline mode. The native job ran from a clean deployment archive without the source checkout, model weights or Python reference bundled in it. All runs used existing hardware and incurred no new rental or hosted-reader charges.

## Curie QM8 results

Both runs completed with detector tracking and whole-match paths. Every sampled frame had the same source frame number and scoreboard reading. Both wrote 1,707 frames of H.264 video at 10 fps, with no missing draw records, SAM masks or reported degradation warnings.

| Measure | Python main `79d1f58aa` | Blood `b53821743` |
|---|---:|---:|
| Submission to final metadata | 1,113.9 s | 1,088.5 s |
| Submission to rendered replay | 1,167.0 s | 1,117.7 s |
| Detector tracking | 166.0 s | 175.5 s |
| Whole-match pass, including evidence | 70.6 s | 81.7 s |
| Deferred rendering | 52.4 s | 28.6 s |
| Peak sampled GPU memory | 23,875 MiB | 22,308 MiB |
| Blue / red final score | 248 / 434 | 248 / 434 |
| Correct team and within 1 m | 2,754 (89.27%) | 2,762 (89.53%) |
| Wrong team | 65 | 63 |
| Unlabeled / missed | 0 / 266 | 0 / 260 |
| Median matched error | 0.288 m | 0.288 m |
| Replay point events assigned / unassigned | 568 / 128 | 586 / 110 |

The Python job returned before deferred rendering finished. The first two rows use the write times of `meta.json` and `render.json` relative to submission so both runs have the same finish lines. The native replay was ready 49.3 seconds earlier (4.2%). Its detector and whole-match stages each took longer. With one run per build, the time difference is descriptive. Later commits changed volley rounding, diagnostics, overlay recovery and packaging. The GPU times apply to the revisions in the table.

### Differences worth reviewing

The replays contained 9,617 distinct combinations of team and frame across both runs. Both had a position for 9,162 of them. For those pairs the median separation was below 1 mm and the 90th percentile was 0.281 m. The runs agreed on measured or estimated status for 8,814 pairs.

All 696 point events matched by source frame and alliance, counting repeats. Within those groups, 406 credits went to the same team and both runs left 60 unassigned. The remaining 230 differed in team or assignment status. Live confidence labels already differed before the final path mapping, which preserves confidence. The hand tracks do not establish who scored each point. Treat per-team credit as the main open validation question before switching production scorers.

The replay events count positive scoreboard changes. Blue gained 252 points and later lost 4 to corrections. Red gained 444 and lost 10. This accounts for the difference between 696 events and 682 points on the final scoreboard. The separate fractional attribution report sums rounded per-team shares. It showed 247.9 blue and 434.0 red in Blood and 248.0 blue and 434.0 red in Python.

### Earlier tracker

The earlier native SAM 3 run at `51c3124e8` used live tracking with window labels. Tracking took 1,179.6 s and the job took about 31 minutes including rendering. It scored 2,038 samples correctly out of 3,085. That comparison changes both the tracker and the team assignment algorithm. It cannot isolate the effect of a language or a single change.

## Reading the numbers

The Curie labels cover five of the six teams. Both evaluators used a 1 m matching radius, a 0.25 s grid and no additional center shift. The footage has 3,096 visible hand-labeled samples. The processing ranges cover 3,085. Correct, wrong, unlabeled and missed counts use those processed samples. Median position error uses the matched observations.

The saved Blood replay has 7,637 measured positions and 1,695 estimated positions. The evidence pass decoded the sampled frames, computed 6,427 S4 embeddings and projected 8,983 bumper detections. That preparation took 81.027 s, followed by 0.422 s in the solver. A faster solver alone would have little effect on runtime here.

The raw path sidecar and final replay can score slightly differently. The sidecar uses segment IDs while the replay uses roster stations. On the Blood run the raw paths got 2,763 samples correct. Excluding all estimates left 2,570 correct and 36 wrong. Every credited event matched its source frame and alliance. The replay had one draw record for every frame. It contained no SAM masks.

## Verification

All 358 Blood tests passed. The CPU suite passed 160 native integration tests, 18 tests of the shared library interface and 851 Python regression cases. The CPU run skipped three native cases and skipped or deselected two reference cases. Separate checks with the model environment and replay fixtures covered those cases. These checks ran on Linux x86-64.

The Blood and Python evaluators agreed on the headline metrics for each saved replay in all three evaluation modes. The reporting comparison found no differences on the same inputs after ignoring generation time and allowing numeric rounding.

- [The two-camera integration test](../tests/test_native_whole_match.py) runs the native scheduler, calibration, detector, model pipes, solver, storage and video encoder against deterministic model outputs. It also checks the missing-evidence fallback.
- [The delivery comparison](../tests/test_whole_match_oracle.py) checks that the detector evidence is identical before comparing solved paths, roster changes and drawing records with Python. [Clock and event tests](../web/host/whole_tests.blood) exercise a pause, out-of-order score credits and estimated positions.
- The pinned [route and settings tests](../tests/test_settings_oracle.py) compare 102 route registrations and the 214 settings. They check the public interface. Individual endpoint behavior has separate tests.
- For each real replay, the evaluation comparison uses the same file as input to the Python and Blood evaluators. It checks final, raw and measured-only headline metrics. The scouting comparison supplies a saved replay to both report implementations, including the 11 metric endpoints, event export and match export.

Run the [test protocol](testing.md#current-tests-and-the-python-reference) before repeating the comparison. Retain the original source video and its calibration versions. Compare the per-frame clock, final score stream and path provenance before interpreting timing. One match from one event cannot establish performance across cameras, seasons or machines.
