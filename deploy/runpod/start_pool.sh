#!/bin/bash
# Run once on a fresh disposable snapshot, before any scorer opens its DB.
# Each scorer has a private checkout, logs, SQLite database and replay tree.
# All workers share the installed environments, immutable assets and one judge.
set -euo pipefail
cd /home/frc
case "$1" in
  1|2|3|4) ;;
  5|6) [[ ${2:-} == --balanced && ${3:-} == --shared && ${8:-} == --scheduled-memory ]] || exit 2 ;;
  *) exit 2 ;;
esac
if [[ ${2:-} == --balanced ]]; then
  (( $1 >= 4 )) || exit 2
  # Each lane already has four concurrent JPEG decoders. Avoid multiplying
  # that by the entire host's OpenMP pool for every small tensor conversion.
  export FRC_TORCH_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 OMP_WAIT_POLICY=PASSIVE
fi
if (( $1 > 1 )); then
  gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits)
  echo "$gpu"
  [[ "$gpu" != *$'\n'* && "$gpu" == *"RTX PRO 6000"*"Blackwell"* ]]
  (( ${gpu##*,} >= 90000 ))
  grep -Eq '^((export )?JUDGE_PHASE_EXCLUSIVE=)(0|"0")$' profile.env
fi
for ((i=1; i<$1; i++)); do
  dest=/home/frc-$i
  mkdir "$dest"
  # Copy writable paths before starting lane zero. No hard-linked DB or caches.
  tar --exclude='./.venv*' --exclude='./data/videos' --exclude='./runs' \
      --exclude='./models' -cf - . | tar -xf - -C "$dest"
  for path in .venv .venv-gemma4 runs models data/videos; do
    ln -s "$PWD/$path" "$dest/$path"
  done
done
if [[ ${3:-} == --shared ]]; then
  [[ $1 -ge 4 && $2 == --balanced ]] || exit 2
  export FRC_SAM3_LANES="$1"
  set -a
  source profile.env
  set +a
  mkdir -p "$FRC_LOGS"
  bash web/start_judge.sh
  # All processes must use CUDA IPC-compatible storage. Only the parent
  # opens the checkpoint. Spawned children change to their own checkout.
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False FRC_SAM3_SHARED=1
  if [[ ${4:-} == --predictive ]]; then export FRC_SAM3_PREDICTIVE=1; fi
  if [[ ${5:-} == --adaptive ]]; then
    [[ ${4:-} == --predictive ]] || exit 2
    export FRC_SAM3_ADAPTIVE=1
    if [[ ${6:-} == --continuity ]]; then export FRC_CONTINUITY=1; fi
    if [[ ${7:-} == --pipeline && ${6:-} == --continuity ]]; then
      export FRC_ANALYSIS_PIPELINE=1
      if [[ ${8:-} == --scheduled-memory ]]; then export FRC_SCHEDULED_MEMORY=1; fi
    fi
    # Isolate warmup, profiling hooks and memory from the four timed scorers.
    timeout 180 .venv/bin/python -u -m deploy.runpod.profile_sam3
  fi
  log="$FRC_LOGS/shared-sam3.log"
  setsid nohup .venv/bin/python -u -m deploy.runpod.shared_sam3 >"$log" 2>&1 < /dev/null &
  owner=$!
  echo "$owner" >"$FRC_LOGS/shared-sam3.pid"
  for _ in $(seq 1 240); do
    kill -0 "$owner" 2>/dev/null || break
    if curl -fs --max-time 2 "http://127.0.0.1:${FRC_JUDGE_PORT:-8105}/healthz" >/dev/null; then
      ready=0
      for ((port=8004; port<8004+$1; port++)); do
        if curl -fs --max-time 2 "http://127.0.0.1:$port/" >/dev/null; then
          ready=$((ready + 1))
        fi
      done
      if (( ready == $1 )); then echo "Shared SAM 3 and $1 scorers ready"; exit 0; fi
    fi
    sleep 1
  done
  tail -30 "$log"
  for file in "$FRC_LOGS"/server*.log; do
    if [[ -f "$file" ]]; then tail -12 "$file"; fi
  done
  exit 1
fi
bash deploy/runpod/serve.sh start
for ((i=1; i<$1; i++)); do
  FRC_APP=/home/frc-$i FRC_PORT=$((8004+i)) bash deploy/runpod/serve.sh start
done
