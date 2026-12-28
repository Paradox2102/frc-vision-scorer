#!/usr/bin/env bash
# Produce an independent native server. Run this script from any directory.
set -euo pipefail
cd "$(dirname "$0")/.."
dest="$PWD/../.parallax-dev/blood"
mkdir -p "$dest"
if [[ ${1:-} == --if-needed && -x "$dest/parallax" ]]; then
    if ! find . -type f \( -name '*.blood' -o -name '*.c' -o -name '*.cpp' -o -name package.lock \) \
        -newer "$dest/parallax" -print -quit | grep -q .; then
        exit 0
    fi
fi
temp=$(mktemp -d "$dest/native-XXXXXXXX")
trap 'rm -f "$temp/parallax"; rmdir "$temp"' EXIT
blood pkg fetch
blood build host.main --frozen -o "$temp/parallax"
mv "$temp/parallax" "$dest/parallax"
