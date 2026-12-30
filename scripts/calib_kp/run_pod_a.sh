#!/usr/bin/env bash
# Pod A (RTX 6000 Ada / L40S): Blender OptiX synthetic render + FieldKeypointNet training
set -euo pipefail

cd /workspace/frc
export SYNTH_SEASON="${SYNTH_SEASON:-2026-rebuilt-welded}"
if [[ "$SYNTH_SEASON" == 2026-rebuilt-welded ]]; then
  BLEND_FILE="${BLEND_FILE:-/workspace/manta_qm8_bl45.blend}"
  REAL_MANIFEST="${REAL_MANIFEST-data/calib_kp/real_val/manifest.json}"
  SYNTH_DET_FRAC="${SYNTH_DET_FRAC:-0.35}"
  SYNTH_OUT="${SYNTH_OUT:-/workspace/synth_data}"
  RUN_DIR="${RUN_DIR:-/workspace/calib_kp_runs}"
else
  : "${BLEND_FILE:?Set BLEND_FILE to the verified scene for this layout}"
  REAL_MANIFEST="${REAL_MANIFEST:-}"
  SYNTH_DET_FRAC="${SYNTH_DET_FRAC:-0}"
  SYNTH_OUT="${SYNTH_OUT:-/workspace/synth_data/$SYNTH_SEASON}"
  RUN_DIR="${RUN_DIR:-/workspace/calib_kp_runs/$SYNTH_SEASON}"
fi
export SYNTH_OUT
test -f "$BLEND_FILE" && test -f "data/field/$SYNTH_SEASON.json" || {
  echo "Missing scene or layout for $SYNTH_SEASON" >&2
  exit 1
}
mkdir -p /workspace/logs "$SYNTH_OUT" "$RUN_DIR"

echo "[pod_a] GPU info:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# 1. Install Python deps (fast on RunPod PyTorch image)
pip install --break-system-packages -q --upgrade timm opencv-python-headless scipy

# 2. Use the selected Blender installation for both OpenCV and rendering.
if [[ -z "${BL_BIN:-}" && -x /opt/blender45/blender ]]; then
  BL_BIN=/opt/blender45/blender
fi
BL_BIN="${BL_BIN:-/opt/blender/blender}"
if [[ ! -x "$BL_BIN" && "$BL_BIN" == /opt/blender/blender ]]; then
  echo "[pod_a] Installing Blender headless..."
  apt-get update -qq && apt-get install -y -qq libxi6 libxrender1 libxkbcommon0 libsm6 libgl1 libegl1 xz-utils wget >/dev/null 2>&1 || true
  mkdir -p /opt/blender
  BL_URL="${BLENDER_URL:-}"
  if [ -z "$BL_URL" ]; then
    # Auto-detect Blender 5.3+ release tarball dynamically from download.blender.org
    BL_URL=$(python3 -c "
import re, urllib.request
for ver in ('5.3', '5.2', '5.1', '5.0'):
    try:
        html = urllib.request.urlopen(f'https://download.blender.org/release/Blender{ver}/', timeout=10).read().decode()
        m = sorted(set(re.findall(r'blender-' + re.escape(ver) + r'\.\d+-linux-x64\.tar\.xz', html)))
        if m:
            print(f'https://download.blender.org/release/Blender{ver}/{m[-1]}')
            break
    except Exception:
        pass
")
  fi
  if [ -z "$BL_URL" ]; then
    echo "[pod_a] Checking Blender daily builds for 5.3..."
    BL_URL=$(python3 -c "
import re, urllib.request
html = urllib.request.urlopen('https://builder.blender.org/download/daily/', timeout=15).read().decode()
m = re.findall(r'https://builder\.blender\.org/download/daily/blender-5\.3[^\"]+linux\.x86_64-release\.tar\.xz', html)
if m: print(m[0])
")
  fi
  echo "[pod_a] Downloading $BL_URL"
  wget -q "$BL_URL" -O /tmp/blender.tar.xz
  tar -xf /tmp/blender.tar.xz -C /opt/blender --strip-components=1
  rm -f /tmp/blender.tar.xz
fi

"$BL_BIN" --version
# Ensure Blender's bundled python has cv2 (opencv-python-headless)
BL_PY=$(find "$(dirname "$(realpath "$BL_BIN")")" -path "*/python/bin/python3*" -type f -executable -print -quit)
echo "[pod_a] Blender python: $BL_PY"
"$BL_PY" -m pip install -q opencv-python-headless

if [[ "${SYNTH_CHECK_ONLY:-}" == 1 || -n "${SYNTH_PREVIEW:-}" ]]; then
  exec "$BL_BIN" -b "$BLEND_FILE" --python-exit-code 1 -P scripts/calib_kp/render_synth.py
fi

# 4. Launch full synthetic render (12,000 diverse views across 3 parallel OptiX workers on 48GB RTX 6000 Ada!)
SYNTH_COUNT="${SYNTH_COUNT:-12000}"
SYNTH_SAMPLES="${SYNTH_SAMPLES:-10}"
SYNTH_DEVICE="${SYNTH_DEVICE:-OPTIX}"
SYNTH_DENOISER="${SYNTH_DENOISER:-OPTIX}"
echo "[pod_a] Starting full render: $SYNTH_COUNT frames ($SYNTH_SAMPLES spp, device=$SYNTH_DEVICE) with 3 parallel workers..."
PIDS=()
for S in 0 1 2; do
  SYNTH_DEVICE="$SYNTH_DEVICE" SYNTH_DENOISER="$SYNTH_DENOISER" \
    SYNTH_COUNT="$SYNTH_COUNT" SYNTH_SAMPLES="$SYNTH_SAMPLES" \
    SYNTH_SHARD_IDX=$S SYNTH_SHARD_TOTAL=3 SYNTH_DET_FRAC="$SYNTH_DET_FRAC" \
    "$BL_BIN" -b "$BLEND_FILE" --python-exit-code 1 \
    -P scripts/calib_kp/render_synth.py > /workspace/logs/render_s${S}.log 2>&1 &
  PIDS+=($!)
done

for PID in "${PIDS[@]}"; do
  wait "$PID"
done
echo "[pod_a] Render complete! Total synth frames:"
wc -l "$SYNTH_OUT"/manifest_shard*.jsonl

# 5. Train Stage 1: Pure Zero-Shot Synthetic -> Real FieldKeypointNet (ConvNeXt-S + FPN + DSNT)
echo "[pod_a] Training Stage 1 for $SYNTH_SEASON"
TRAIN_ARGS=(--season "$SYNTH_SEASON" --synth-dir "$SYNTH_OUT")
if [[ -n "$REAL_MANIFEST" ]]; then TRAIN_ARGS+=(--real-manifest "$REAL_MANIFEST"); fi
INIT_ARGS=()
if [[ -n "${INIT_CKPT:-}" ]]; then INIT_ARGS+=(--init-ckpt "$INIT_CKPT"); fi
python3 scripts/calib_kp/train_keypoints.py "${TRAIN_ARGS[@]}" "${INIT_ARGS[@]}" \
  --out "$RUN_DIR/v1_zeroshot" \
  --epochs 25 --batch 32 --workers 8 2>&1 | tee /workspace/logs/train_v1.log

if [[ -n "$REAL_MANIFEST" ]]; then
  echo "[pod_a] Training Stage 2 with real VAL events"
  python3 scripts/calib_kp/train_keypoints.py "${TRAIN_ARGS[@]}" \
    --init-ckpt "$RUN_DIR/v1_zeroshot/best.pt" --mix-real-val \
    --out "$RUN_DIR/v2_sim2real" \
    --epochs 10 --batch 32 --lr 1e-4 --workers 8 2>&1 | tee /workspace/logs/train_v2.log
fi

echo "[pod_a] ALL DONE!"
touch /workspace/POD_A_DONE
