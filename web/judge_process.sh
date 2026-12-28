# Shared only by the local judge launchers. Scope files to this checkout and
# port even if the host uses one FRC_LOGS directory for several scorers.
PROJECT_ROOT="$(pwd -P)"
PORT="${FRC_JUDGE_PORT:-8105}"
if ! [[ "$PORT" =~ ^[0-9]{1,5}$ ]] || (( 10#$PORT < 1 || 10#$PORT > 65535 )); then
    echo "Invalid FRC_JUDGE_PORT" >&2
    exit 1
fi
RUNTIME_DIR="$PROJECT_ROOT/.parallax-dev/blood/run"
PIDF="${FRC_JUDGE_PID:-$RUNTIME_DIR/judge-$PORT.pid}"
LOG="${FRC_JUDGE_LOG:-${FRC_LOGS:-$RUNTIME_DIR}/frc-judge-$PORT.log}"
umask 077
mkdir -p "$(dirname "$PIDF")" "$(dirname "$LOG")"
exec 9>"$PIDF.lock"
flock -x 9

# A stale PID, including one recycled by the OS, is never enough to signal a
# process. Match the unique launch token and project with the live process.
owns_judge() {
    local pid="$1" marker
    [[ "$pid" =~ ^[1-9][0-9]*$ && -r "$PIDF.owner" && -r "/proc/$pid/environ" ]] || return 1
    IFS= read -r marker < "$PIDF.owner" || return 1
    [[ -n "$marker" ]] && [[ "$(readlink "/proc/$pid/cwd")" == "$PROJECT_ROOT" ]] &&
        grep -Fzxq "FRC_JUDGE_INSTANCE=$marker" "/proc/$pid/environ" 2>/dev/null
}
