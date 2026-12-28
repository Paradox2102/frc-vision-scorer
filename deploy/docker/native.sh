#!/bin/bash
# Compile against the image's own glibc, OpenCV and FFmpeg. A host binary may
# require a different ABI. Keep this cache separate from native host outputs.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PARALLAX_MODEL_PYTHON=/opt/parallax/bin/python
export PARALLAX_MODEL_ROOT="${PARALLAX_MODEL_ROOT:-/workspace/frc}"
export PYTHONDONTWRITEBYTECODE=1
export BLOOD_CC="${BLOOD_CC:-clang}"
backend="${PARALLAX_CONTAINER_BACKEND:-CUDA}"
dest="$HOME/.cache/parallax/blood/$backend-$(uname -m)"
mkdir -p "$dest"
export PARALLAX_JUDGE_BINARY="$dest/judge"
export FRC_JUDGE_LOG="$dest/judge.log"
export FRC_JUDGE_PID="$dest/judge.pid"
export FRC_JUDGE_ADAPTER_CACHE="$dest/adapters"
for directory in /opt/parallax/lib/python*/site-packages/pupil_apriltags/lib64; do
    if [[ -d "$directory" ]]; then
        export LD_LIBRARY_PATH="$directory${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done

case "${1:-}" in
    launcher) targets=(launcher); shift ;;
    --serve-rocm) targets=(launcher parallax) ;;
    --serve) targets=(judge parallax) ;;
    *) echo 'Expected --serve, --serve-rocm or launcher' >&2; exit 2 ;;
esac

# A mounted checkout may switch revisions without changing source mtimes.
# Fingerprint only build inputs. No local media or keys enter this cache.
(
    flock -x 9
    cd web
    tree=$(find . \( -name uploads -o -name replays -o -name logs -o -name static \) -prune -o -type f \( -name '*.blood' -o -name '*.cpp' -o -name '*.h' -o -name '*.c' -o -name package.lock \) \
        -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum | sha256sum | cut -d' ' -f1)
    key="$tree-$(blood --version)-$(pkg-config --modversion libavformat)-$(pkg-config --modversion opencv4)"
    prepared=0
    tmp=$(mktemp -d "$dest/build-XXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    for target in "${targets[@]}"; do
        if [[ -x "$dest/$target" && -e "$dest/$target.key" && "$(cat "$dest/$target.key")" == "$key" ]]; then
            continue
        fi
        if (( prepared == 0 )); then blood pkg fetch; prepared=1; fi
        case "$target" in
            parallax) entry=host.main ;;
            judge) entry=judge.main ;;
            launcher) entry=launch.main ;;
        esac
        blood build "$entry" --frozen -o "$tmp/$target"
        mv "$tmp/$target" "$dest/$target"
        printf '%s\n' "$key" >"$dest/$target.key"
    done
) 9>"$dest/build.lock" >&2

if [[ "${1:-}" == --serve-rocm ]]; then
    "$dest/launcher" __rocm_gate
    exec "$dest/parallax"
elif [[ "${1:-}" == --serve ]]; then
    exec "$dest/parallax"
fi
exec "$dest/launcher" "$@"
