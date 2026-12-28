#!/usr/bin/env bash
# Deliberate allowlist. No model downloads, provider access or reader lifecycle tests.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 YOLO_OFFLINE=true
bash web/blood/build.sh --if-needed
bash web/host/build.sh --if-needed
python -m pytest -q "$@" tests/test_native_*.py
bash tests/with-reference.sh --blood-abi python -m pytest -q "$@" tests/test_blood_pipeline.py
bash tests/with-reference.sh python -m pytest -q --deselect=tests/field/test_tracker_colourless_stationary.py::test_app_tracker_constructor_passes_knobs "$@" \
  tests/test_settings_oracle.py tests/test_whole_match_oracle.py tests/test_{launcher*,ab_window_labels,sam3_rocm,cpu_budget,gt_scoring}.py \
  tests/test_scouting_{rankings,defense_types,auto_paths}.py \
  tests/test_runpod_{rest_v2,no_judge,fresh}.py \
  tests/test_field_{model,corners}.py \
  tests/field/test_hindsight_*.py \
  tests/field/test_camera_orientation.py \
  tests/test_orientation_browser.py \
  tests/field/test_robot_{heading,orientation}.py \
  tests/field/test_{fusion,mask_tracker,tracker_*,identity_confidence,number_lock,view_stride,window_labels}.py \
  tests/field/test_{radar,season,reef_geometry,algae_geometry,overlay_geometry,sam3_checkpoint}.py
