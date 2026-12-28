# Caller has changed to the checkout root. Dev sleep routes are local only.
PROJECT_ROOT=$(pwd -P)
MODEL_ROOT="${PARALLAX_MODEL_ROOT:-$PROJECT_ROOT}"
PORT="${VLM_SERVER_PORT:-8006}"
if ! [[ "$PORT" =~ ^[0-9]{1,5}$ ]] || (( 10#$PORT < 1 || 10#$PORT > 65535 )); then
    echo 'Invalid vLLM port' >&2
    exit 2
fi
RUNTIME_DIR="$PROJECT_ROOT/.parallax-dev/blood/run"
PIDF="$RUNTIME_DIR/vllm-$PORT.pid"
LOG="$RUNTIME_DIR/vllm-$PORT.log"
umask 077
mkdir -p "$RUNTIME_DIR"
exec 7>"$PIDF.lock"
flock -x 7
owns_vllm() {
    local marker pid
    [[ -r "$PIDF" && -r "$PIDF.owner" ]] || return 1
    IFS= read -r pid < "$PIDF" || return 1
    [[ "$pid" =~ ^[1-9][0-9]*$ && -r "/proc/$pid/environ" ]] || return 1
    IFS= read -r marker < "$PIDF.owner" || return 1
    [[ -n "$marker" && "$(readlink "/proc/$pid/cwd")" == "$PROJECT_ROOT" ]] &&
        grep -Fzxq "FRC_VLLM_INSTANCE=$marker" "/proc/$pid/environ" 2>/dev/null
}
