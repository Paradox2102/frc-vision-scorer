# Native media and field geometry

The `vision` Blood package provides frame I/O, camera calibration, field
geometry, composite layout detection and recording. It depends on `domain`.
`host` supplies the HTTP adapters, event state and optional model services.
`hud` renders review frames and replays.

## Build and test

On Linux, install the Blood toolchain pinned in `web/workspace.blood`, a C++
compiler, OpenCV 4 development files, FFmpeg with libx264, and the development
libraries for libavformat, libavcodec, libavutil, libswscale and zlib.
The OpenCV headers are expected in `/usr/include/opencv4`. Tag detection uses
`libapriltag.so.3` at runtime. Without that library, decoding and projection
still work and detection reports `MissingDetector`.

On Apple Silicon, use the arm64 Blood toolchain and Xcode Command Line
Tools. The native packages use Homebrew's default prefix at
`/opt/homebrew`. Install `opencv`, `ffmpeg` and `apriltag` there. Check that
`ffmpeg -encoders` lists `libx264`. The launcher can also locate the
`pupil_apriltags` dylib in the selected model environment. Camera projection,
tag detection, solving and video I/O use the same native paths on both
platforms. macOS uses Chrome app mode when available and otherwise opens
the loopback interface in the default browser. Model inference uses the
Apple Silicon profile and the PyTorch MPS backend.

Run these from the repository root.

```sh
(cd web && blood test vision)
bash web/host/build.sh
python -m pytest -q tests/test_native_calibration.py
```

The HTTP tests start a local server with an isolated database and uploads.
Set `PARALLAX_TEST_HOST` to use a separately built server. The tests use
synthetic footage and saved calibration fixtures. They require no hosted
inference, GPU or event credentials.

## Contracts

- `Frame` owns a contiguous BGR image with three bytes per pixel. Crop and
  resize return independent images. `Reader`, `Writer` and `Recorder` own
  resources linearly. Close on success and abort an unfinished recording on
  failure. Keep a reader or writer local to its processing task.
- The native ABI in `media.blood` exposes decoder handles, image operations,
  AprilTag detection, feature matching and numerical solvers. The C++ bindings
  borrow Blood slices for each call. Decoder conversion reads the video's
  colour metadata. The H.264 writer sends raw BGR to FFmpeg using an argument
  vector and closes stdin before collecting the encoder's exit status.
- `load_layout`, `load_views` and `select_epoch` resolve a physical camera
  and its calibration for a match. `CameraView.active_at` accounts for cuts.
  `inspect_cameras` checks motion and orientation. `register_views` estimates
  overlap before transferring a solution between related views. With
  `camera_segments_transfer` enabled, a corner can reuse its previous lens
  through a measured pan or zoom. The transfer fits the rotation, focal scale
  and principal point, checks keypoint inliers and rejects solutions that
  disagree with visible field tags. Broadcast cuts remain check-only.
- `run_camera` and `calibrate_prepared` aggregate detected field landmarks,
  solve candidate lenses and validate the pose. The host schedules calibration,
  stores version history and applies operator review. Keypoint inference and
  the tag judge enter through explicit services. The disabled services support
  operation without those models.
- Position and occlusion routines take field coordinates in metres, pixel
  coordinates in the selected camera image and heights above the field.
  `compute_blind_zone`, `main_shadow` and the zone and prism helpers are
  shared by tracking and review.
