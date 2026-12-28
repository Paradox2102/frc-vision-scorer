#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source web/vllm_process.sh
if [[ "${1:-}" == --status ]]; then owns_vllm; exit $?; fi
if owns_vllm; then
    pid=$(cat "$PIDF")
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do owns_vllm || break; sleep 1; done
    if owns_vllm; then kill -KILL "$pid" 2>/dev/null || true; fi
    rm -f "$PIDF" "$PIDF.owner"
    echo "Stopped vLLM reader $pid"
fi
