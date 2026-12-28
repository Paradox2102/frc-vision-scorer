"""Compare scouting reports with a clean export of the Python revision on identical replay data."""

import argparse
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from .pipeline import lineup, read
from .reference import BASELINE, ROOT


def reports(run, event):
    from web.scouting.loader import build_match
    from web.scouting.metrics.archetype import Archetype
    from web.scouting.metrics.auto_paths import AutoPaths
    from web.scouting.metrics.cycles import Cycles
    from web.scouting.metrics.defense_types import DefenseTypes
    from web.scouting.metrics.movement import Movement
    from web.scouting.metrics.shift_heatmap import ShiftHeatmap

    job = read(run, "job.json")
    match = job["match_key"]
    replay = job["replay"]
    year = int(match[:4])
    md, issue = build_match(
        replay["event_key"],
        match,
        replay,
        read(run, "meta.json"),
        False,
        {"alliances": lineup(event, match)},
        year,
    )
    if issue or not md.teams:
        raise ValueError(issue or "empty replay")
    metrics = (AutoPaths, Cycles, Movement, DefenseTypes, ShiftHeatmap, Archetype)
    return {metric.key: metric().compute([md], {}) for metric in metrics}


def compare(runs, event):
    # Modules register themselves on import. Use another interpreter to keep
    # the reference registry and every dependency separate from this checkout.
    archive = subprocess.check_output(
        ["git", "archive", BASELINE, "--", "web", "data/field"], cwd=ROOT
    )
    with TemporaryDirectory() as td:
        with tarfile.open(fileobj=io.BytesIO(archive)) as src:
            files = [m for m in src if m.isfile() and m.name.endswith((".py", ".json"))]
            src.extractall(td, members=files, filter="data")
        for run in runs:
            paths = [str(run.resolve()), str(event.resolve())]
            program = (
                "import sys, json; from pathlib import Path; "
                "sys.path[:0] = [str(Path.cwd()),sys.argv[1]]; "
                "from benchmarks.languages.scouting import reports; "
                "print(json.dumps(reports(Path(sys.argv[2]), Path(sys.argv[3])), "
                "default=lambda x:x.tolist(), sort_keys=True))"
            )
            expected = json.loads(
                subprocess.check_output(
                    [sys.executable, "-I", "-c", program, str(ROOT), *paths], cwd=td
                )
            )
            actual = json.loads(
                json.dumps(reports(run, event), default=lambda x: x.tolist())
            )
            if actual != expected:
                keys = [key for key in expected if actual.get(key) != expected[key]]
                raise AssertionError(f"{run.name}: different scouting reports {keys}")
            print(f"{run.name} matched {len(actual)} reports ({', '.join(actual)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    compare(args.runs, args.event)
