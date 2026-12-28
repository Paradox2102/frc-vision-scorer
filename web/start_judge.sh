#!/bin/bash
# Start the local Gemma 4 E4B FRC Judge server (SystemOne /v1/systemone).
#
#   web/start_judge.sh
#
# Env knobs:
#   FRC_JUDGE_PORT    (default 8105)
#   FRC_JUDGE_MODEL   (default google/gemma-4-E4B-it)
#   FRC_JUDGE_ADAPTER (default data/teacher/models/frc_judge_e4b_v3.tar, else
#                      checkpoints/frc_judge_e4b_v3_polish/last)
#   FRC_JUDGE_4BIT    (0 = bf16 14.8 GiB [default], 1 = 4-bit 8.8 GiB)
#   FRC_JUDGE_VENV    (default $PROJECT_ROOT/.venv-gemma4)
set -euo pipefail

cd "$(dirname "$0")/.."
source web/judge_process.sh
MODEL_ROOT="${PARALLAX_MODEL_ROOT:-$PROJECT_ROOT}"
VENV="${FRC_JUDGE_VENV:-$MODEL_ROOT/.venv-gemma4}"
PY="${FRC_JUDGE_PYTHON:-$VENV/bin/python}"
export FRC_JUDGE_PYTHON="$PY"
JUDGE="${PARALLAX_JUDGE_BINARY:-$PROJECT_ROOT/.parallax-dev/blood/judge}"

if [[ ! -x "$JUDGE" ]]; then
  echo "ERROR: build the native judge with web/host/build.sh" >&2
  exit 1
fi

if [ ! -x "$PY" ]; then
  echo "ERROR: Gemma 4 venv not found at $PY" >&2
  exit 1
fi

if [ -f "$PIDF" ] && owns_judge "$(cat "$PIDF")"; then
  echo "FRC Judge already running (pid $(cat "$PIDF"))"
  exit 0
fi

# Also catch a judge already serving on $PORT without our pid file.
if curl --disable --noproxy "*" --max-time 2 -sf "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then
  echo "FRC Judge already answering on :$PORT"
  exit 0
fi

ARGS=(--port "$PORT")
if [ -n "${FRC_JUDGE_MODEL:-}" ]; then
  ARGS+=(--model "$FRC_JUDGE_MODEL")
fi
if [ -n "${FRC_JUDGE_ADAPTER:-}" ]; then
  ARGS+=(--adapter "$FRC_JUDGE_ADAPTER")
fi
if [ "${FRC_JUDGE_4BIT:-0}" = "1" ]; then
  ARGS+=(--4bit)
fi

echo "=== start $(date -Is) port=$PORT 4bit=${FRC_JUDGE_4BIT:-0}" >> "$LOG"
export FRC_JUDGE_INSTANCE="$(cat /proc/sys/kernel/random/uuid)"
printf '%s\n' "$FRC_JUDGE_INSTANCE" > "$PIDF.owner"
setsid nohup "$JUDGE" "${ARGS[@]}" >> "$LOG" 2>&1 < /dev/null 9>&- &
echo $! > "$PIDF"
echo "Started FRC Judge pid $(cat "$PIDF") on :$PORT (log: $LOG)"
