#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source web/scorer_process.sh
stop_scorer
