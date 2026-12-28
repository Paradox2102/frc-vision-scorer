#!/usr/bin/env bash
# Build once on the scorer host. Deploy only the matching platform artifact.
set -euo pipefail
cd "$(dirname "$0")"
dest="$PWD/../../.parallax-dev/blood"
mkdir -p "$dest"
blood test
blood check
blood lint
blood build scorer --emit cdylib --emit-header "$dest/scorer.h" -o "$dest/scorer.next.so"
mv "$dest/scorer.next.so" "$dest/scorer.so"
