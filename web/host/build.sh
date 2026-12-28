#!/usr/bin/env bash
# Produce an independent native server. Run this script from any directory.
set -euo pipefail
cd "$(dirname "$0")/.."
dest="$PWD/../.parallax-dev/blood"
mkdir -p "$dest"
# A launcher and its child scorer may both encounter an outdated build.
# Re-evaluate freshness after the previous builder has published all outputs.
if command -v flock >/dev/null; then
    exec 9>"$dest/compile.lock"
    flock -x 9
fi
if [[ ${1:-} == --if-needed && -x "$dest/parallax" && -x "$dest/judge" && -x "$dest/launcher" ]]; then
    if ! find . \( -name uploads -o -name logs -o -name replays -o -name static \) -prune -o -type f \( -name '*.blood' -o -name '*.c' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' -o -name package.lock \) \
        \( -newer "$dest/parallax" -o -newer "$dest/judge" -o -newer "$dest/launcher" \) -print -quit | grep -q .; then
        exit 0
    fi
fi
temp=$(mktemp -d "$dest/native-XXXXXXXX")
trap 'rm -f "$temp/parallax" "$temp/judge" "$temp/launcher"; rmdir "$temp"' EXIT
if ! command -v blood >/dev/null; then
    echo 'Install Anomaly Blood 0.0.25 and the native libraries in docs/blood-native.md.' >&2
    exit 1
fi
blood pkg fetch
blood build host.main --frozen -o "$temp/parallax"
blood build judge.main --frozen -o "$temp/judge"
blood build launch.main --frozen -o "$temp/launcher"
mv "$temp/launcher" "$dest/launcher"
mv "$temp/judge" "$dest/judge"
mv "$temp/parallax" "$dest/parallax"
