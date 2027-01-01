# Where to change Parallax

[Development commands](development.md) · [Registry](settings.md) · [Past results](experiments.md) · [CPU tests](testing.md)

Start with one row. Paths are relative to the checkout root. Use `.venv/bin/python -m pytest -q <test-path>` in a full native environment. The [CPU allowlist](../tests/cpu.sh) identifies the tests that CI runs without inference.

| Change | Inputs → implementation → output | Controls | Focused test | Reference |
|---|---|---|---|---|
| Installation or GPU detection | Hardware → `launcher/config.py`, `installer.py`, `runtime.py` in launcher → launch environment | profile, runtime, jobs, workers | `tests/test_launcher.py` | doctor with models |
| Hardware comparison | Generated frames → `launcher/presets.py`, `launcher/benchmark.py` → `launcher/reports.py` and `benchmarks/results/` | benchmark --presets | `tests/test_launcher_tools.py` | synthetic |
| Field layout and camera pose | Event, tags and footage → `web/field/season.py`, `auto_calibrate.py`, `calibration.py` → camera epochs in `web/field/store.py` | calib_auto_on_move, corner_per_match_calib | `tests/field/test_calib_auto_on_move.py`, `tests/field/test_endgame_job.py` | CASND QM14, 2025 HOP QM2 |
| Detection and masks | View frames and prompts → `web/field/sam3_tracker.py`, `mask_tracker.py`, `selective_prop.py` → per-view tracklets | sam3_track_fps, selective_mask_prop | `tests/field/test_selective_prop_windows.py` | Curie QM11 |
| View concurrency | View requests → `web/field/process_views.py`, `parallel_views.py` → ordered results | sam3_view_processes, sam3_parallel_max | `tests/test_sam3_process_views.py` | Curie QM8 |
| Projection and fusion | Camera observations → `web/field/fusion.py` and `fused_track_id.py` → field detections | fuse_ray_gate, merge_main_guard | `tests/field/test_fusion.py` | HOP QM45 |
| Robot continuity | Fused detections → `web/field/tracker.py` FieldTracker.update → slots and positions | sticky_max_dist_m, blind_zone_coast | `tests/field/test_tracker_stability.py` | Curie QM8 |
| Digit and team identity | Bumper crops and roster → `web/field/window_student.py`, `window_labels.py` → final assignments | window_labels_reader, window_labels_fill | `tests/field/test_window_labels.py` | Curie QM8 and QM11 |
| Event lineup | Verified rows → `web/field/event_anchors.py` → stored reference tiles for later matches | event_lineup | `tests/field/test_window_labels_event.py` | Curie QM8 then QM11 |
| [Whole-match paths](whole-match-jobs.md) | Fused detections, final machine labels and camera panels → `web/field/hindsight/job.py`, `delivery.py` → final replay, scoring and `whole_match.json` | whole_match, tracking_backend | `tests/field/test_hindsight_{job,delivery}.py`, `tests/test_whole_match_scorer.py` | 2026hop_qm45 |
| Replay and HUD | Draw list and final labels → `web/replay_recorder.py`, `web/hud_draw.py`, `web/hud_render.py`, optional `web/field/sam3_overlay.py` → replay data and HUD | hud_post_render, floor_fuel_track | `tests/test_hud_golden.py` | CASND QM14 |
| [Robot orientation](curie-heading-2026-12-26.md#orientation-in-the-scorer) | Final labels, calibrated cameras and optional earlier-match models → `web/field/robot_orientation.py`, `web/hud_render.py` → #4 video and angle JSON | robot_orientation (off) | `tests/field/test_robot_orientation.py`, `tests/test_orientation_replay.py`, `tests/test_orientation_browser.py` | Curie SF13 |
| [Foul calls](one-pass-fouls.md) of the one-pass engine | Total score, ball counter and solved paths → `web/field/onepass/fouls.py` → `fouls.json`, `/layers/<replay>/` | none | `tests/field/test_onepass_fouls.py` | Curie QM84 |
| [Referee signals](one-pass-referees.md) of the one-pass engine | Main picture → `web/field/onepass/referees.py`, `referee_net.py` → `signals` and `counts` in `fouls.json` | none | `tests/field/test_onepass_referees.py` | 2026 Miami Valley QM27 |
| Scouting output | Replays → `web/scouting/loader.py`, `metrics/`, `export.py` → [export schema](scouting-export/README.md) | match and metric selection | `tests/test_scouting_export_v3.py` | 2025 HOP QM2 |
| Accuracy | Replay and hand tracks → `web/field/gt_scoring.py` → per-robot and aggregate metrics | score period, radius, alignment | `tests/test_gt_scoring.py` | all four labelled matches |

## Trace one job

1. The launcher resolves machine settings before ML imports. `web/job_config.py` registers per-job controls. `GET /api/settings` returns effective values and sources. A Web UI override lasts until the scorer restarts.
2. Search [web/app.py](../web/app.py) by symbol. `load_event` saves rosters and schedules calibration. A proposed pose waits for review. Confirmed versions apply by match order. Field coordinates are in metres from the blue end ([field reference](../data/field/FIELD_REFERENCE.md)).
3. `infer` accepts the upload and validates settings. The WebSocket drives `InferenceJob.process_video`. `_run_view_tracking` and `_track_views_parallel` handle per-camera propagation. Camera workers and concurrent match jobs are separate limits. The latter share a single SAM phase.
4. A fused ID, a tracker slot and a team number are different. Several view observations can describe one robot. Slots can change occupants. The reader sees a roster and can decline. The [SAM guide](SAM3.md) covers selective masks and fallback.
5. `_replay_provenance` records job context. The initial completion signal can precede window labels. [The local job driver](../deploy/runpod/pod_job.py) waits for the replay row and final summary. HUD encoding can finish later. Inspect `web/replays/<id>/meta.json` for positions and `floor_fuel.json.gz` for 2026 floor tracking.

## Specialist workflows

- Use `scripts/replay_field_tracker.py --fidelity` on a recorded TRACKER_TRACE dump to check whether the offline run reproduces the original assignments. Use `scripts/score_ground_truth.py` for actual accuracy.
- [Ground-truth annotation](../web/README.md#ground-truth-annotator) stores a video fingerprint, autonomous start and visible, estimated or unknown states per robot.
- Training starts in `scripts/teacher/events.py` for event splits and `scripts/teacher/harvest.py` for crops. Keep event splits intact. `web/students/` runs the trained models. S1 reads the bumper crop, S4 embeds the robot. The [installation guide](installation.md#model-weights) lists published weights and data.
- Replay render and relabel tools can update stored outputs. Work on an isolated copy when reproducing a past run. `scripts/archive/` contains historical configurations, outside the current comparison set.
