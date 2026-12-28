#!/usr/bin/env bash
# Build once on the scorer host. Deploy only the matching platform artifact.
set -euo pipefail
cd "$(dirname "$0")"
dest="$PWD/../../.parallax-dev/blood"
current() {
    [[ -f "$dest/$2.so" ]] && [[ -z "$(find "$1" -name '*.blood' -newer "$dest/$2.so" -print -quit)" ]]
}
if [[ ${1:-} == --if-needed ]] && current . scorer && current ../domain domain && current ../scouting/blood scouting; then
    exit 0
fi
if ! command -v blood >/dev/null; then
    echo 'The Blood branch needs Blood 0.0.25 and Clang. See docs/blood-pipeline.md.' >&2
    exit 1
fi
mkdir -p "$dest"
temp=$(mktemp -d "$dest/build-XXXXXXXX")
trap 'rm -f "$temp"/{scorer,scouting,domain}.{h,so}; rmdir "$temp"' EXIT
build_package() (
    cd "$1"
    blood test "$2"
    blood check "$2"
    blood lint "$2"
    blood build "$2" --emit cdylib --emit-header "$temp/$2.h" -o "$temp/$2.so"
)
build_package . scorer
build_package ../domain domain
build_package ../scouting/blood scouting
mv "$temp"/{scorer,scouting,domain}.{h,so} "$dest/"
