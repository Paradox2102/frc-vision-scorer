"""Add the announcer's calls to finished one-pass runs: listen, read, and check every call against the cameras.

    python -m scripts.onepass.announce REPLAY_ID_OR_PICKLE ... [--names NAMES.json] [--abroad]

Takes replay folders of the scorer (2026) and pickles of reefscape_run (2025). NAMES.json maps team numbers to nicknames. New jobs of
the scorer do this by themselves.
"""

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

from web import announcer
from web.field.onepass import calls, ear, layers, lights, reader

NET_2025 = 17.55  # length of the 2025 field in metres


def of_2025(match, result, end, climbs, heard):
    """(calls of a reefscape_run result, checked; climb verdicts with what the announcer adds)."""
    roster = {str(t): side for side in ("blue", "red") for t in match[side]}
    climbs = [{**r, "answer": r["cameras"], "since": None} if r.get("cameras") else r for r in climbs]  # from before an earlier round
    climbs = [{k: v for k, v in r.items() if k not in ("heard", "cameras")} for r in climbs]
    seen = calls.Seen(result["frames"], match["fps"], roster, {r["team"]: r["answer"] for r in climbs}, length=NET_2025, end=end)
    checked = calls.join(heard["calls"], seen)
    return {**heard, "calls": checked}, calls.told_climbs(climbs, checked, end)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--names", type=Path)
    p.add_argument("--abroad", action="store_true", help="Events outside the US: the announcer may speak another language")
    a = p.parse_args()
    names, listener, read = json.loads(a.names.read_text()) if a.names else {}, ear.Ear(), reader.Reader(reader.WORLD if a.abroad else reader.MODEL)
    for run in a.runs:
        if run.endswith(".pkl"):
            with open(run, "rb") as f:
                d = pickle.load(f)
            m, year = d["match"], 2025
            key, video, red, blue = m["key"], m["video"], m["red"], m["blue"]
        else:
            folder = Path("web/replays") / run
            m, year = layers.Match(folder), 2026
            key, red, blue = m.key, *([t for t, side in m.roster.items() if side == c] for c in ("red", "blue"))
            video = next(x for x in (Path(q) / f"{key}.mp4" for q in ("data/videos", "data/test_footage")) if x.exists()).resolve()
        roster = announcer.build_roster(red, blue, names)
        heard = {**calls.hear(video, roster, year, world=a.abroad, ear=listener, reader=read), "roster": roster}
        if year == 2025:
            heard, d["climbs"] = of_2025(m, d["robots"], d["end"], d["climbs"], heard)
            d["heard"] = heard
            with open(run, "wb") as f:
                pickle.dump(d, f)
        else:
            paths = json.loads((folder / "whole_match.json").read_text())
            shown = json.loads(file.read_text()) if (file := folder / lights.FILENAME).is_file() else None
            heard = calls.save(folder, heard, paths["frames"], m.fps, m.roster, lights=shown)
        print(key, heard["seconds"], len(heard["calls"]), "calls", dict(Counter(c["verdict"] for c in heard["calls"])), flush=True)


if __name__ == "__main__":
    main()
