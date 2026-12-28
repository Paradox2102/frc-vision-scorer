# Where to change Parallax

[Native build and model boundary](blood-native.md) · [First match](development.md) · [Settings](settings.md) · [Regression tests](testing.md)

The [workspace](../web/workspace.blood) contains the scorer, launcher and local judge. Run `blood map`, `blood check host` or `blood test inference` from `web/`. Run the launcher and shell scripts at the checkout root.

| Change | Code in `web/` | Check |
|---|---|---|
| Hardware profiles, installation and environment | `launch/hardware.blood`, `launch/plan.blood`, `launch/installer_plan.blood`, `launch/environment.blood` | `tests/test_native_launcher.py`, `./parallax doctor --models` |
| Launcher window, local HTTP, updates | `launch/ui*.blood`, `launch/updates.blood`, `launch/runtime.blood` and the assets in `launcher/` at the checkout root | `tests/test_native_launcher_ui.py` |
| Settings and job snapshots | `domain/catalog_*.blood`, `domain/settings.blood`, `host/settings.blood` | `./parallax settings`, `tests/test_settings_oracle.py` |
| Event, roster and video sources | [events](../web/events/README.md), `host/session.blood`, `host/outbound.blood` | `tests/test_native_host.py` |
| HTTP, WebSocket and job scheduling | `host/main.blood`, `host/socket.blood`, `host/jobs.blood`, `host/dispatch.blood` | Submit, pause, stop, retry, simultaneous jobs and terminal reattachment |
| Calibration, camera motion and season geometry | [vision](../web/vision/README.md), `host/calibrate*.blood`, `host/viewplan.blood` | `tests/test_native_calibration.py`, CASND QM14, HOP 2025 QM2 |
| Detection, masks and camera workers | `host/tracking.blood`, `host/prefetch.blood`, `inference/sequence.blood`, `inference/selective*.blood` | `tests/test_native_views.py`, Curie QM11 |
| Fusion, coasting and robot continuity | `inference/fusion.blood`, `inference/tracker.blood`, `inference/registry.blood` | Curie QM8 and HOP QM45 |
| [Whole-match scoring](whole-match-jobs.md) | `host/whole_*.blood`, `identity/whole_*.blood`, `blood/paths.blood` | Compare saved paths, score credit and exports with the same source frame grid |
| Readers, identity and post-match lineup | [identity](../web/identity/README.md), [judge](../web/judge/README.md), `host/reader_*.blood`, `host/resolve.blood`, `host/announcer.blood` | Curie QM8 followed by QM11, inspect reader results and changes in identity |
| Season rules, match clock and point attribution | [scoring](../web/scoring/README.md), `host/scan.blood`, `host/process.blood` | Scoreboard and autonomous boundary on each replay |
| SQLite, replay data and rendering | [storage](../web/storage/README.md), `host/results.blood`, `host/replays.blood`, [HUD](../web/hud/README.md) | End-to-end calibrated job, byte ranges, label edits and re-render |
| Scouting, comparisons and exports | [insights](../web/insights/README.md), `host/reports.blood` | [Export schema](scouting-export/README.md), `node --test tests/scouting_examples.test.mjs` |
| Accuracy and annotation | `bench/evaluation.blood`, `bench/replays.blood`, `host/annotate*.blood`, `host/boxes.blood` | `tests/test_native_dev.py`, `tests/test_native_annotate.py`, `tests/test_native_boxes.py` |

## Trace one job

1. The launcher resolves the hardware profile and model locations. The scorer takes settings from the request, runtime overrides, environment and defaults in that order. A job keeps its snapshot across subsequent changes to `/api/settings`.
2. Event loading supplies rosters and camera context. Calibration review selects versions by match order. [Field coordinates](../data/field/FIELD_REFERENCE.md) are metres from the blue end.
3. `POST /api/infer` accepts the video. Connect to `/ws/infer/<id>` and send the identification message. Follow `run_video` in [process.blood](../web/host/process.blood) through clock scanning, view selection, detector tracking, analysis, identity resolution and persistence. The job count and the number of simultaneous camera workers are independent controls.
4. A fused detection can have observations from several cameras. A slot can change occupants. A team number may remain unknown. The replay stores both projection and identity evidence. Review possible errors against the source video.
5. The final pass uses the full recording to solve six team paths. Check `summary.whole_match.status` and `summary.path_source`. Wait for the replay row, `web/replays/<id>/meta.json` and the window-label result when enabled. Rendering can finish later. Inspect `degradation_warnings`, `window_labels`, reader results and diagnostics. Successful WebSocket delivery alone does not establish that all model stages succeeded.

## Research and training

Training and dataset tools live in `scripts/`. Event splits and crops start in `scripts/teacher/`. Model training helpers are in `scripts/training/`. Use the [model manifest](../web/host/model-files.txt) to see which Python modules ship with the scorer. Some historical experiments import the old Python API and need the [pinned comparison environment](testing.md). Work on copies of data for scripts that relabel or rewrite replays.
