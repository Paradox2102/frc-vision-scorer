#!/bin/bash
# Release a local model server started by this checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
source web/judge_process.sh

if [[ -f "$PIDF" ]]; then
    pid="$(cat "$PIDF" 2>/dev/null || true)"
    if owns_judge "$pid"; then
        # An automatic handoff only releases this scorer's own warm process.
        # An explicit stop from the command line still uses the checkout and
        # instance checks above.
        if [[ -n "${PARALLAX_JUDGE_SCOPE:-}" ]] &&
           ! grep -Fzxq "PARALLAX_JUDGE_SCOPE=$PARALLAX_JUDGE_SCOPE" "/proc/$pid/environ" 2>/dev/null; then
            exit 0
        fi
        echo "Stopping FRC Judge pid $pid"
        kill -TERM "$pid" 2>/dev/null || true
        for _ in $(seq 1 15); do
            owns_judge "$pid" || break
            sleep 1
        done
        if owns_judge "$pid"; then kill -KILL "$pid" 2>/dev/null || true; fi
    fi
    if ! kill -0 "$pid" 2>/dev/null || [[ ! -s "$PIDF" ]]; then
        rm -f "$PIDF" "$PIDF.owner"
    fi
fi
