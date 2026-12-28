#!/usr/bin/env bash
# Explicit offline oracle for legacy tests and research scripts. No production
# executable, worker, packaging step or normal launch imports this tree.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$root"
rev=79d1f58aad4f007879eb049f907a1a24117bedbf
# The intermediate application contained ctypes adapters for the Blood
# shared libraries. Keep that ABI suite separate from the Python scorer.
abi=0
if [[ ${1:-} == --blood-abi ]]; then
    shift
    abi=1
    rev=24efc1efbc08eb3929cd4118ae0ad53027cf16dd
fi
base="$root/.parallax-dev"
dest="$base/python-reference-${rev:0:9}"
mkdir -p "$base"
(
    flock -x 9
    if [[ ! -e "$dest" ]]; then
        if ! git cat-file -e "$rev^{commit}" 2>/dev/null; then
            echo "The offline Python comparison needs commit $rev in git history." >&2
            exit 1
        fi
        temp=$(mktemp -d "$base/prepare-reference.XXXXXXXX")
        trap 'rm -rf "$temp"' EXIT
        git archive "$rev" -- web launcher benchmarks | tar -xf - -C "$temp"
        mkdir -p "$temp/.parallax-dev" "$temp/data"
        if ((abi)); then ln -s "$base/blood" "$temp/.parallax-dev/blood"; fi
        # Only share tracked resources. Local events, credentials, job data
        # and the scorer database stay outside the reference directory.
        for path in data/field data/eval docs AGENTS.md CLAUDE.md pyproject.toml tests deploy scripts; do
            ln -s "$root/$path" "$temp/$path"
        done
        printf '%s\n' "$rev" > "$temp/revision"
        mv "$temp" "$dest"
        trap - EXIT
    fi
    [[ $(cat "$dest/revision") == "$rev" ]] || { echo 'Unexpected test reference revision' >&2; exit 1; }
    if [[ ! -d "$dest/oracle-commands" ]]; then
        tools=$(mktemp -d "$base/prepare-commands.XXXXXXXX")
        trap 'rm -rf "$tools"' EXIT
        git archive "$rev" -- scripts/export_scouting.py scripts/upload_gdrive.py |
            tar --strip-components=1 -xf - -C "$tools"
        mv "$tools" "$dest/oracle-commands"
        trap - EXIT
    fi
) 9>"$base/reference.lock"
if [[ ${1:-} == --prepare ]]; then exit 0; fi
if [[ $# -eq 0 ]]; then echo 'Usage: tests/with-reference.sh [--blood-abi] COMMAND [arg ...]' >&2; exit 2; fi
if ((abi)); then bash web/blood/build.sh --if-needed >&2; fi
export PYTHONSAFEPATH=1
export PYTHONPATH="$dest:$root${PYTHONPATH:+:$PYTHONPATH}"
exec "$@"
