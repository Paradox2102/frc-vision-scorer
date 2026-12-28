# Web Application

The [Blood workspace](workspace.blood) builds the HTTP scorer, local judge and
launcher. See the [runtime guide](../docs/blood-native.md) for prerequisites,
the Python model boundary and verification.

## Run the scorer

From the repository root, use `./parallax doctor --models` then `./parallax start`.
The default scorer listens on [port 8004](http://127.0.0.1:8004).
[Run a reference match](../docs/development.md) in another terminal.
The launcher manages the runtime. Stop it with Ctrl+C before switching launch methods.

## Layout

- `host/` serves the API, schedules work and writes replays. Follow one job in the [code map](../docs/code-map.md).
- `vision/`, `inference/` and `identity/` handle calibration, masks, fusion, tracking and labels.
- `judge/` serves local Gemma and Whisper. `scoring/`, `hud/` and `insights/` compute game results, draw replays and produce exports.
- `domain/` defines [job settings](../docs/settings.md). `storage/` owns SQLite and `events/` handles event and upload services.
- `./parallax native boxes` serves box annotation and crop pruning on loopback port 8765.

- `static/` holds the browser UI. `uploads/`, `logs/` and `replays/` hold local runtime artifacts.

## Ground-truth annotator

Hand-annotated robot tracks for scoring the pipeline against absolute truth
(not against its own detections). One pass through the match video per robot.

    ./parallax native annotate     # http://localhost:8766
    #   --port N   --gt-dir DIR (default data/eval/ground_truth)   --db PATH

Pick a match (only matches with a replay whose source video still exists are
listed), the video (byte-identical uploads are merged by fingerprint), then a
robot. Selecting a robot reloads its saved track and seeks to its last
keyframe. Set **auto start** (pre-filled from the latest replay's auto period)
and pick a range: Auto (t0−3 → +23 s), Full match (t0−3 → +169 s; the 2026 clock hits 0:00 ~166 s after auto start) or Whole video. Both presets pad 3 s on each side.

**Cursor convention:** the cursor is a perspective-correct robot-sized box
(0.95 × 0.95 m footprint, 0.6 m tall, projected with the event calibration for
whichever camera panel it is over). **Keep the box on the robot.** The small
crosshair near the bottom of the box is the centre of the robot's footprint on
the carpet — that ground point is what gets recorded (`uv`) and projected to
the floor plane. `-` / `=` shrink / grow the box (0.8–1.4×, remembered in the
browser only) if this season's robots are a different size.

**Follow mode (default):** press and hold with the box on the robot — the video plays at the
chosen rate (default 0.75×) and the cursor is recorded as a `visible` keyframe
every 2nd source frame while the button is held. Release to pause. For a camera
handoff (main ↔ corner panel), release, move to where the robot appears in the
other panel and press again. Hold **Shift** while following to record
`estimated` (occluded, best-guess) samples. A held stretch overwrites existing
keyframes over the frames it covers. Samples that are off-field, unprojectable,
or jump faster than 6 m/s (+0.5 m) from the previous sample are dropped with a
warning (10 consecutive self-consistent "jumps" re-anchor the track).

**Step mode (`M`, for patching):** click = `visible` keyframe + advance Δt;
Shift+click or `E` then click = `estimated`. Keys in both modes: `U` unknown +
advance, `Space` play/pause, `←/→` Δt (Shift: 1 frame), `[`/`]` prev/next
keyframe (Shift: prev/next gap), `Del`/`⌫` delete keyframe here or the
timeline selection (shift-drag on the timeline), `Ctrl+Z`/`Ctrl+Y` undo/redo,
`-`/`=` robot box size, `L` magnifier (off by default; a 2.5× view with the box,
shown in the corner opposite the cursor), `Ctrl+S` save.

The overlay shows the selected robot's last 2 s, the other robots' saved
tracks at the current frame (so later passes don't confuse robots), and the
field map can overlay a pipeline replay's slot tracks. Autosave runs ~600 ms
after an edit (every 5 s while recording, and on release); a localStorage
backup is offered on reload if the server copy is older.

Files: `data/eval/ground_truth/<match_key>/<team>.json` (format in
`web/host/annotate_store.blood`; the previous version is kept as `.json.bak`).
`field_xy` is recomputed server-side on every save with the calibration epoch
the pipeline uses for that match, recorded under `calibration`. Each keyframe
carries `src` (`follow`/`click`) and follow samples carry the playback `rate`
(cursor lag vs. the robot is not corrected).
