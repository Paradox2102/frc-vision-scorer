# Events, video sources and publication

This Blood package owns the clients and data transformations used by the
scorer. Its relative paths assume the repository root as the working directory.
It uses SQLite through `storage`, OpenCV through `vision.Media` for validating
uploads, and `scorer.expected_prior` for Match13 weight normalization.

## Event session

`load_event(db,url_or_key)` reads a local fixture in `data/local_events` first.
A missing fixture falls through to authenticated TBA requests. An invalid
fixture produces an error. The loader normalizes match order, team labels,
video keys, schedule times, scores and hub breakdowns and persists the
schedule in a single transaction. Keep `Loaded.data` in the session and
restore `Loaded.ocr_regions` and `Loaded.hub_positions` when present.
`load_response` and `current_response` prepare the two API shapes.

Keep an `events.match13()` cache per session and call
`get_match_team_xp(mut cache,event_key,.Some(match_key),true)`. The exact
match uses pre-match expectations when possible. Other teams use their
latest rating. Set `cache.allow_network = false` for offline work. The
cache reads `data/match13_cache` and older event snapshots under
`docs/blog/cmp/data`. An unavailable rating source yields empty priors.

## Video

`download_video` delegates downloading to the system yt-dlp command.
`match_stream_url` caches direct stream URLs for ten minutes. `grab_frame`
uses FFmpeg to emit a cropped JPEG and returns its dimensions and base64
content. Both modes honor an existing `YTDLP_COOKIES_FILE` and the home
directory's Deno installation.

`calibration_videos` lists footage and replay-linked uploads. Pass all
client-supplied local paths through `resolve_calib_video_path`, which
checks resolved paths against the permitted directories. The HTTP handler
checks `X-FRC-Calibrate: 1` before calling `store_calibration_video`.
The helper validates names, enforces the 8 GiB limit and uses an exclusive
sibling file and OpenCV first-frame decode before publishing. Without
`force`, a concurrent upload to the same path produces HTTP 409.

## Publication

The host owns `drive_queue()` and `push_queue()`. Guard queue transitions
with a lock. Run computation, uploads and checks outside the lock. Keep
background publication off unless selected in the job or environment.

- `schedule_push` coalesces by event. After `take_push`, compute fresh
  metric envelopes for the entire event. Pass these to `run_push` and the
  result to `finish_push`. Use `push_event` for a manual push.
- `schedule_match` combines repeated match requests. For each `take_drive`
  result, pass a map of match documents and the compact event export bytes
  to `upload_batch`, then call `finish_drive`. Each file has an independent
  result. The export runs even if individual match files fail.
- `expect_video_after_render` and `on_render_done` handle deferred renders.
  A restarted worker can recover the upload decision from replay metadata.
  `take_video`, `run_video` and `finish_video` serialize uploads.
- `push_json_files` writes local scouting envelopes atomically. RoboRecon
  batches split at whole-team boundaries. A rejected envelope is reported
  independently of any accepted envelopes in the same request.

External tools are invoked with argument arrays. TBA and Match13 use curl
with authorization over stdin. RoboRecon requires curl 8.3 or newer for
header variable expansion and streams the JSON request body over stdin.
Drive uses rclone with the configured remote and root folder. The server
needs `ffmpeg` and `yt-dlp` on PATH for remote videos. These optional
external programs run only when the corresponding operation is called.

## Verification

Run `blood test events --engine native` from `web/`. The package tests use
in-memory filesystems, synthetic records and isolated process providers.
They do not perform network requests or publish data.
