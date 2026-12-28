#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f web/workspace.blood ]]; then bash web/host/build.sh --if-needed; fi
source web/scorer_process.sh
start_scorer
