# Camera orientation fault injection

20 December 2026. The question was whether a mirror or a camera swap can be corrected independently on broadcasts outside the original Dripping Springs checks.

## What the detector recovered

Each of 17 recordings supplied five decoded frames at 18%, 30%, 42%, 54% and 66% of its duration. One broadcast had only a main view. The other 16 had two corners. All source panels were upright. Each trial used the original pixels as the control. Flips took place inside the camera rectangles with any declared graphic masks held fixed. A swap resized each corner to the other panel's dimensions. It should change the calibration associated with a panel without causing a reflection.

| Injected change | Outcome |
|---|---|
| Clean recording | All 49 panels classified as normal |
| Main only | 17 of 17 corrected |
| Left only, right only, both corners | 16 of 16 recordings corrected for each case |
| All three cameras | 16 of 16 corrected |
| Corners exchanged | No flips on 16 recordings |
| Corners exchanged and main mirrored | Only the main corrected on all 16 |
| Main mirrored after a 720p round trip | 17 of 17 corrected |
| Main mirrored after a 540p round trip | 16 of 17 corrected. Utah Q20 was inconclusive |
| Main switches direction after the second sample | 16 of 17 reported conflicting evidence. All 17 left the recording unchanged |

Across 130 native-resolution cases with a stable orientation, 145 of 145 injected panel flips were corrected. The reconstructed frames matched the expected pixels exactly, including declared overlays and black areas where an overlay hid the source. The comparison used the exchanged layout as the target for swaps. Across all 215 cases there were zero unintended flips. The trials reuse recordings, so these counts measure specific faults and cannot establish a population error rate.

The resolution tests downsampled the composite and enlarged it back to the original canvas. Each had a clean control. The main camera was the only injected fault in those tests. Several low-resolution corners were inconclusive. In the Utah 540p case the image had insufficient detail for a confident correction. In Chezy Champs Q2 the broadcast cut away from the three-camera layout after the first two samples. The planted change was invisible to the tag reader in the later main crops. A single decision per recording cannot correct a switch within a match.

## What changed during the test

- The first 13 events exposed two washed-out corners at Rocket City and City of Fountains. The original detector missed those two left-camera flips. A second pass expands contrast in highlights on unreadable corner frames. The main view gets mild sharpening on unreadable frames. Repeated processing of a frame still gives at most one vote per direction. This also recovered a faint opposing read that prevented an incorrect whole-match flip in Amarillo Q42.
- Orlando, Chicago, Oklahoma and Galileo were additional checks after the tag-reading change. Reviewing Galileo Q32 exposed a layout error. Its endgame transition split a 955 px corner into a 470 px crop and a discarded region. Layout detection now retries before endgame when that season changes layouts and there are extra regions. The retry must retain every camera and reduce the split count. The counts above use the full-width Galileo panels.
- A separate video test encoded 30 seconds of play at three frames per second per event. It used the existing corner calibrations as starting points in an isolated store, then processed a control, a mirrored main with exchanged corners, and the restored layout. Both field ends were correct at each step for all four events. This tests camera geometry and orientation. No robot identity or scoring accuracy was measured.

## Reproduce locally

Use the local recordings and event layouts from the scorer host. The script detects a layout in memory when no usable event record exists. It writes no source video or event changes. Its exit status is nonzero for missed faults, including the two limitations above.

```bash
.venv/bin/python -m scripts.camera_orientation_stress --jobs 3 \
  2026cc_qm2 2026cascmp_qm45 2026utwv_qm20 2026capoh_qm3 2026casgv_qm37 \
  2026hiho_qm41 2026alhu_qm51 2026paben_qm45 2026bcvi_qm48 2026incmp_qm48 \
  2026txama_qm42 2026mose_qm45 2026mosl_qm46 2026flor_qm33 2026ilch_qm33 \
  2026okok_qm34 2025gal_qm32
FRC_ORIENTATION_FOOTAGE=1 .venv/bin/python -m pytest -q \
  tests/field/test_camera_orientation_footage.py
```

The video test requires the saved corner poses for CAPOH Q3, CASGV Q37, CC Q2 and CASCMP Q45. It skips an event if the source, layout or either calibration is absent. The test redirects writes to a temporary directory, disables the judge and includes an additional mid-play switch check.
