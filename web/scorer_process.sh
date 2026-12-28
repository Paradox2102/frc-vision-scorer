# Caller has changed to the project root. A PID alone cannot prove ownership.
SCORER_ROOT=$(pwd -P)
SCORER_RUN="$SCORER_ROOT/.parallax-dev/blood/run"
PIDF="${FRC_SCORER_PID:-$SCORER_RUN/server.pid}"
LOG="${FRC_SCORER_LOG:-$SCORER_RUN/server.log}"
umask 077
mkdir -p "$(dirname "$PIDF")" "$(dirname "$LOG")"
exec 8>"$PIDF.lock"
flock -x 8

owns_scorer() {
    local pid=$1 marker
    [[ "$pid" =~ ^[1-9][0-9]*$ && -r "$PIDF.owner" && -r "/proc/$pid/environ" ]] || return 1
    IFS= read -r marker < "$PIDF.owner" || return 1
    [[ -n "$marker" && "$(readlink "/proc/$pid/cwd")" == "$SCORER_ROOT" ]] &&
        grep -Fzxq "FRC_SCORER_INSTANCE=$marker" "/proc/$pid/environ" 2>/dev/null
}

scorer_running() {
    [[ -f "$PIDF" ]] && owns_scorer "$(cat "$PIDF")"
}

start_scorer() {
    if scorer_running; then echo "Scorer already running (pid $(cat "$PIDF"))"; return 0; fi
    export FRC_SCORER_INSTANCE="$(cat /proc/sys/kernel/random/uuid)"
    printf '%s\n' "$FRC_SCORER_INSTANCE" > "$PIDF.owner"
    export FRC_HOST="${FRC_HOST:-127.0.0.1}"
    setsid nohup ./parallax native >> "$LOG" 2>&1 </dev/null 8>&- &
    echo $! > "$PIDF"
    echo "Starting scorer $(cat "$PIDF") on $FRC_HOST:${FRC_PORT:-8004}. Logs in $LOG"
}

stop_scorer() {
    local pid
    if scorer_running; then
        pid=$(cat "$PIDF")
        kill -TERM "$pid" 2>/dev/null || true
        for _ in $(seq 1 30); do owns_scorer "$pid" || break; sleep 1; done
        if owns_scorer "$pid"; then kill -KILL "$pid" 2>/dev/null || true; fi
        echo "Stopped scorer $pid"
        rm -f "$PIDF" "$PIDF.owner"
    else
        echo 'No scorer owned by this checkout is running.'
    fi
}
