"""Judge the climbs of prepared 2025 matches from their last seconds and compare with the official result.

    python -m scripts.onepass.climbs_run ROOT OUT CAGES.pt MATCH [MATCH ...]
"""

import argparse
import json
import pickle
import time
from pathlib import Path

from ultralytics import YOLO

from scripts.onepass.season_test import cameras
from web.field import season
from web.field.onepass import engine, hang_net, reefscape
from web.students.paths import MAIN

YEARS = MAIN / "data/prior_years"


def official(key):
    """{team: endgame} of a match from the official result. Empty where the results were not downloaded: then nobody counts as having climbed."""
    file = YEARS / key.split("_")[0] / "reef_gt.json"
    if not file.is_file():
        return {}
    doc = json.loads(file.read_text())[key]
    return {t[3:]: e for s in ("red", "blue") for t, e in zip(doc["teams"][s], doc["reef"][s]["endgame"], strict=True)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("cages")
    p.add_argument("matches", nargs="+")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    models, net = engine.Models(unified="models/onepass/detector_2025.pt", fields=["main", "corners"], cloth_conf=0.3, raw=True), YOLO(a.cages)
    hang = hang_net.load()
    for key in a.matches:
        start, match = time.perf_counter(), json.loads((a.root / "matches" / f"{key}.json").read_text())
        end, layout = json.loads((a.root / "cal" / f"{key}.json").read_text())["end"], season.season_for_event(key.split("_")[0]).tag_layout
        result, cages, view, rows = reefscape.finish(match, cameras(a.root, key), end, models, net, official(key), layout=layout, hang=hang)
        with (a.out / f"{key}.pkl").open("wb") as f:
            pickle.dump({"match": match, "end": end, "robots": result, "cages": None if cages is None else {"times": cages.times, "tilt": cages.tilt, "cal": cages.cal.to_json()}, "view": view, "climbs": rows}, f)
        print(key, f"{time.perf_counter() - start:.0f} s", [(r["team"], r["official"], r["answer"], r["cage"], r["tilt"]) for r in rows], flush=True)


if __name__ == "__main__":
    main()
