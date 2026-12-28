# Native HUD

The `hud` package composes live frames and re-renders a replay using its recorded draw list, final labels and reviewed corrections. Run the scorer from the checkout root so the field layouts, radar imagery and local calibration versions resolve. Build with the Blood toolchain pinned in `web/workspace.blood`, SQLite, zlib, OpenCV headers and libraries including `opencv_video`, and FFmpeg with libx264. The recorder also supports OpenCV video sinks if FFmpeg is unavailable.

## Integration

- Call `hud.new_context(model, hud_static, source_height)` once, then `hud.draw_frame(mut ctx, source, line, rows, frame_num)` for each live BGR frame. Set `ctx.wire` with `hud.project_wireframe(hud.wireframe(model), camera, width, height)` for the main view. Camera segments are half-open ranges. Camera gaps are inclusive.
- Supply `rows` from `hud.labels_for_frame(meta_frame, corrections, roster)`. The replay loader derives those maps with `effective_corrections` and `roster_alliance_map`. A missing line renders the static dashboard. The renderer preserves the unannotated input frame and increments `ctx.phantoms` for stale entries.
- `hud.render_overlay(mut frame, overlay)` draws a calibration inspection image from `vision.overlay(...)`.
- `hud.run_with_status(replay_id, db_path, deadline_s)` returns the process exit code and JSON report. `hud.run` returns the report alone. Both require `hud.Draw`, `vision.Media`, `storage.SQLite`, and the host's filesystem, clock, environment and process services. Call `hud.render_timeout_s(row)` for the original timeout policy. The deadline is checked between decoded frames, skipped frames and output validation. A blocking codec call can delay cancellation.
- Code 0 indicates a validated render, 1 indicates a failure and 3 indicates a busy render lock. A busy replay retains its existing database state. The renderer uses a nonblocking advisory file lock and validates its inode after acquisition. It preserves the first live video in `hud.live.mp4`, checks encoded frame counts before replacement, writes `thumb.jpg` and `render.json`, and updates replay columns.

## Input formats

`meta.json` supplies the summary, frame records, source frame numbers and optional result. `draw.jsonl.gz` maps each replay index to main and corner detections, hubs, radar tracks and a main-view fingerprint. A malformed draw list retains its valid prefix. Both current and legacy BT.601 thumbnails are accepted within the original tolerance and mismatch budget. Replays without a draw list use a calibrated projected volume and a 16-position trail. `floor_fuel.json.gz` and `floor_fuel.json` add density, cluster boundaries, tracked pieces, active launches, cumulative scoring cards and flight paths.

## Optional orientation

With recorded orientation cameras, the renderer registers bumper faces, measures optical flow, decodes turns and produces `orientation.json` plus a separate `hud.orientation.mp4` when observations are reliable. The main replay remains usable when the optional pass lacks evidence. A square alone supplies an axis modulo 90 degrees.

An eligible three-seed appearance ensemble in `data/orientation/<event>/<pack>` can identify the intake. Blood checks all training matches precede the replay and belong to that event. Only this optional model stage starts `appearance_worker.py`. It uses `PARALLAX_MODEL_PYTHON`, falling back to the local virtual environment or `python3`, and requires PyTorch and NumPy. Its standard input carries head indices and raw 64 by 64 BGR tiles. It returns ensemble predictions. Blood rotates the moments to the field frame and applies temporal confidence thresholds.

## Verification

From `web`, run `blood check hud` and `blood test hud --engine native`. The unit suite covers replay corrections, radar, wireframes, camera masks, composition, legacy projection, decode fingerprints, lock contention, scoring overlays, reference eligibility, square registration and turn decoding. Tests need no weights, credentials, remote services or footage.
