#!/usr/bin/env bash
# Assemble a host-specific run directory with only the model bindings in Python.
# Model weights and virtual environments are supplied via PARALLAX_MODEL_ROOT.
set -euo pipefail
cd "$(dirname "$0")/../.."
ready=0
if [[ ${1:-} == --from-build ]]; then ready=1; shift; fi
if [[ $# != 1 || -z "$1" ]]; then
    echo 'Usage: bash web/host/bundle.sh [--from-build] /new/directory' >&2
    exit 2
fi
out=$1
if [[ -e "$out" || -L "$out" ]]; then
    echo 'Choose a new directory to avoid mixing versions.' >&2
    exit 1
fi
if (( !ready )); then bash web/host/build.sh --if-needed >&2; fi
umask 077
mkdir -p "$out/.parallax-dev/blood"
cp .parallax-dev/blood/{parallax,launcher,judge} "$out/.parallax-dev/blood/"
copy_file() {
    [[ -f "$1" && ! -L "$1" ]] || { echo "Expected regular file $1" >&2; return 1; }
    mkdir -p "$out/$(dirname "$1")"
    cp "$1" "$out/$1"
}
for f in parallax pyproject.toml tools/{box_annotator,gt_annotator,negative_pruner}.html launcher/{index.html,launcher.css,launcher.js} \
         web/{start,stop,scorer_process,start_vllm,stop_vllm,vllm_process,start_judge,stop_judge,judge_process}.sh; do
    copy_file "$f"
done
while IFS= read -r f; do
    [[ "$f" == web/*.py && "$f" != *..* ]] || exit 1
    copy_file "$f"
done <web/host/model-files.txt
# Only tracked public assets may enter the bundle. Never traverse uploads,
# caches, job logs, local events, model repositories or the user's .env.
git ls-files -z -- web/static 'web/scouting/*.json' data/field 'benchmarks/results/*.json' benchmarks/concurrency.csv benchmarks/RESULTS.md \
    'deploy/runpod/requirements-*.txt' 'deploy/mac/requirements-*.txt' |
while IFS= read -r -d '' f; do
    copy_file "$f"
done
