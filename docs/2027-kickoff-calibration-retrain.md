# 2027 kickoff calibration and retraining

**Before training, verify both alliance walls, the carpet and both Blender overlays against the official field.** The [rehearsal](#december-2026-rehearsal) used REBUILT. Keep 2026 as the default until the new game and assets are available. Start with the existing robot, bumper and re-identification models and measure them on 2027 footage before deciding what else to retrain.

<a id="step-1--kickoff-day-assets-15-min"></a>

## Step 1 — Kickoff day assets

1. Save the official FRC JSON from [WPILib's field resources](https://github.com/wpilibsuite/allwpilib/tree/main/fields/src/main/native/resources/org/wpilib/fields/frc) unchanged in `data/field/`. Record the source commit and variant. Set `SYNTH_SEASON` to its filename without `.json` and `BLEND_FILE` to the matching scene. The examples below use shell variables so that the same layout reaches every stage.
2. Add the season to [the registry](../web/field/season.py) using the confirmed year, game, layout stems, dimensions, tag family, black-square size and match periods. Set `structures=None` and `wireframe=None` until those assets are ready. Confirm the event key resolves to the intended variant. Do not reuse REBUILT hubs or timings by default.
3. Compare known tag IDs on **each** alliance wall with the field drawings. Verify X, Y, mounting height and facing direction. In Parallax, blue is near X = 0 and the red wall is near X = L. An inward-facing blue wall tag points toward +X and a red one toward −X. Check asymmetric Y positions so a mirror cannot pass unnoticed.

```bash
# Replace these example paths with the released layout and prepared scene.
export SYNTH_SEASON=2027-game-welded
export BLEND_FILE=/path/to/field.blend
export SYNTH_OUT="$PWD/.parallax-dev/$SYNTH_SEASON/synth"

.venv/bin/python - <<'PY'
import os
from web.field.field_model import FieldModel
from web.field.keypoints_2026 import keypoints_for_season
from web.field.season import season_for_event

stem = os.environ["SYNTH_SEASON"]
fm = FieldModel.load(stem)
season = season_for_event("2027example")
assert stem == season.tag_layout, (stem, season.tag_layout)  # primary layout
assert season.field_m == (fm.length_m, fm.width_m)
print(stem, fm.source_frame, fm.length_m, fm.width_m)
for kp in keypoints_for_season(stem):
    print(kp.name, fm.alliance_side(kp.xyz), kp.xyz, kp.normal or "")
PY
```

### Which coordinates to use

[WPILib's 2027 convention](https://docs.wpilib.org/en/latest/docs/software/basic-programming/coordinate-system.html#field-centered-origin) puts the origin at midfield with +X toward blue. **WPILib republished prior seasons too.** [FieldModel](../web/field/field_model.py) reads `field-dimensions` and `field-tags` and converts once on load. Parallax keeps the blue-right floor corner as its origin with +X toward red. For field length L and width W in metres, the conversion is `(L/2 − x, W/2 − y, z)`. Rotate the entire tag orientation 180° about world Z, including any tilt. Do not preconvert the resource.

Legacy `field` and `tags` files retain their blue-corner frame. For third-party files with those keys, a layout that fits only centered bounds is converted automatically. In an ambiguous partial layout, add top-level `"coordinate_frame": "field-centered"` or `"coordinate_frame": "blue-corner"` to declare the source. Small wall overhangs are valid.

The ordered keypoints are the tag centers in ascending ID order, four carpet corners, two midline endpoints, field center and any structural extras. The carpet spans `(0,0)` through `(L,W)` at Z = 0. Optional `data/field/<stem>_extra_keypoints.json` uses **Parallax metres** directly. Give each point a unique name and keep the order fixed after rendering.

```json
{"keypoints": [{"name": "blue_structure_base", "kind": "structure", "x": 4.0, "y": 3.4, "z": 0.0}]}
```

## Step 2 — Check the scene before rendering

- Align the CAD or AdvantageScope mesh in metres. Blender world origin is carpet center, +X toward red, +Z up. Subtract `(L/2, W/2, 0)` from Parallax coordinates. For a mesh already centered with +X toward blue, rotate 180° about Z without translating. In a 2D radar drawing, put blue on the left and Parallax +Y up.
- For an AdvantageScope GLB, run [the wireframe extractor](../scripts/extract_field_wireframe.py) with the corresponding config and JSON. Check the preview and the 5 mm mesh residual gate. Use `--extra-z-rot 180` only if the source axes require it. Symmetric geometry can pass the distance test with the alliances reversed.
- In the active scene (or `cam_main`), put a textured mesh per ID under an object named `apriltags`. Give each face and optional backing plate an integer `tag_id` custom property. Center each mesh on its origin with local −Y facing out, +X right and +Z up. Confirm the printed IDs and actual tag size. The original Manta scene alone supports its implicit mesh numbering. Save lighting in the new scene. The local Manta lighting script also installs 2026 geometry.
- Run from the checkout root with NumPy and OpenCV available to Blender's bundled Python. If Blender lacks OpenCV, the following optional setup keeps it local to this checkout.

```bash
BL_PY=$(blender -b --factory-startup --python-expr 'import sys; print("BL_PY=" + sys.executable)' | sed -n 's/^BL_PY=//p')
uv pip install --python "$BL_PY" --target .parallax-dev/blender-python --no-deps opencv-python-headless
```

Check placement and projection without rendering, then produce two annotated views. Both commands exit without writing training labels.

```bash
SYNTH_CHECK_ONLY=1 blender -b "$BLEND_FILE" --python-exit-code 1 -P scripts/calib_kp/render_synth.py
SYNTH_PREVIEW="$SYNTH_OUT/../review" SYNTH_SAMPLES=8 \
  blender -b "$BLEND_FILE" --python-exit-code 1 -P scripts/calib_kp/render_synth.py
```

Inspect `overlay_-1.png` and `overlay_1.png` beside the raw views. The yellow lines must follow all four carpet edges and the midline. Check that the colored circles land on the corresponding alliance's tags in both views, including the wall IDs from Step 1. The proof draws front-facing tags through occluders. Training uses ray casts for visibility. Fix any shifted, mirrored or mislabeled geometry before running a batch.

## Step 3 — Train a synthetic-only candidate

Use a fresh output directory whenever geometry, landmark order, scene or variant changes. Keep preview images out of the training set. Start small and inspect the images, manifest and visible counts. The renderer skips views with fewer than six visible landmarks, so the requested count is an upper bound.

```bash
SYNTH_COUNT=32 SYNTH_DET_FRAC=0 blender -b "$BLEND_FILE" --python-exit-code 1 -P scripts/calib_kp/render_synth.py
# After reviewing the sample, resume the same shard.
SYNTH_COUNT=12000 SYNTH_DET_FRAC=0 blender -b "$BLEND_FILE" --python-exit-code 1 -P scripts/calib_kp/render_synth.py

export RUN_DIR="$PWD/.parallax-dev/$SYNTH_SEASON/training"
.venv/bin/python scripts/calib_kp/train_keypoints.py \
  --season "$SYNTH_SEASON" --synth-dir "$SYNTH_OUT" --out "$RUN_DIR/v1_zeroshot" \
  --init-ckpt data/teacher/models/field_keypoints_2026.pt --epochs 25 --batch 32
```

The trainer skips the old heatmap head on a layout change, even when the landmark count happens to match. With no `--real-manifest`, it selects `best.pt` by held-out synthetic loss. This gives no estimate of real-event accuracy.

For a provisioned training pod, [run_pod_a.sh](../scripts/calib_kp/run_pod_a.sh) is an alternative to the full render and training commands. Stage the checkout, scene and assets on the pod first. Set `SYNTH_SEASON`, `BLEND_FILE`, a fresh `SYNTH_OUT` for three shards, `RUN_DIR`, and optionally `INIT_CKPT` and `BL_BIN` there. Leave `REAL_MANIFEST` unset for 2027 kickoff. Confirm the installed Blender and GPU driver can render the sample. Estimate runtime and cost from the measured rate, copy the checkpoint and report back and terminate rented hardware.

## Step 4 — Validate on real events

Use verified pinhole calibrations and videos from multiple venues. Keep the test venues entirely separate. Replace the example event keys below, verify camera crops and match epochs, and inspect projected landmarks on real frames.

```bash
.venv/bin/python scripts/calib_kp/build_real_val.py --season "$SYNTH_SEASON" \
  --val-events 2027examplea 2027exampleb --test-events 2027examplec 2027exampled \
  --out "$RUN_DIR/real"
.venv/bin/python scripts/calib_kp/train_keypoints.py \
  --season "$SYNTH_SEASON" --synth-dir "$SYNTH_OUT" --out "$RUN_DIR/v2_sim2real" \
  --real-manifest "$RUN_DIR/real/manifest.json" --init-ckpt "$RUN_DIR/v1_zeroshot/best.pt" \
  --mix-real-val --epochs 10 --lr 1e-4
```

Review solve coverage and ground error by camera on held-out TEST events. VAL frames used in adaptation are training data. Only install a reviewed checkpoint as `data/teacher/models/field_keypoints_2027.pt`. Preserve `config` (including season, count and ordered names) and EMA weights if slimming it. Restart the scorer, check `/api/calibration/tag-map?event=<event>` and compare the main and corner overlays with real field lines before accepting calibration. Check broadcast layout, match clock, robot detection and identity separately.

## December 2026 rehearsal

On December 27, the [centered REBUILT resource](https://github.com/wpilibsuite/allwpilib/blob/c656bb81420a2412cf43d79dcf1f6c7c534b3ec5/fields/src/main/native/resources/org/wpilib/fields/frc/2026-rebuilt-welded.json) matched all 32 legacy tag poses and all 128 ordered corners. Blue wall IDs 29–32 and red wall IDs 13–16 stayed on their own halves. The regenerated AdvantageScope wireframe matched all 3,682 segments, with a maximum tag-to-mesh distance of 0.14 mm. Blender and OpenCV agreed within 0.001 px in both check views. A temporary 39-landmark rehearsal completed one epoch without real data. Repeat the checks with the released game before relying on 2027 calibration.
