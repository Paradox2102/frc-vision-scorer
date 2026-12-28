#!/usr/bin/env bash
# Produce an independent native server. Run this script from any directory.
set -euo pipefail
cd "$(dirname "$0")/.."
dest="$PWD/../.parallax-dev/blood"
mkdir -p "$dest"
if [[ ${1:-} == --if-needed && -x "$dest/parallax" && -x "$dest/judge" && -x "$dest/launcher" ]]; then
    if ! find . -type f \( -name '*.blood' -o -name '*.c' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' -o -name package.lock \) \
        \( -newer "$dest/parallax" -o -newer "$dest/judge" -o -newer "$dest/launcher" \) -print -quit | grep -q .; then
        exit 0
    fi
fi
temp=$(mktemp -d "$dest/native-XXXXXXXX")
trap 'rm -f "$temp/parallax" "$temp/judge" "$temp/launcher"; rmdir "$temp"' EXIT
blood pkg fetch
blood build host.main --frozen -o "$temp/parallax"
blood build judge.main --frozen -o "$temp/judge"
blood build launch.main --frozen -o "$temp/launcher"
mv "$temp/launcher" "$dest/launcher"
mv "$temp/judge" "$dest/judge"
mv "$temp/parallax" "$dest/parallax"
