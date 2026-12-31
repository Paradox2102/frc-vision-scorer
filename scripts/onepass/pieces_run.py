"""Run the one-pass engine over prepared 2025 matches and keep the coral and algae it sees, for work on the pieces without a GPU.

    python -m scripts.onepass.pieces_run ROOT DETECTOR.pt OUT MATCH [MATCH ...]

ROOT is a season_test folder. OUT/<match>.pkl holds the robots' result, the pieces of every view, the cameras and the match.
"""

import argparse
import json
import pickle
import time
from pathlib import Path

from scripts.onepass.season_test import cameras


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("detector", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("matches", nargs="+")
    a = p.parse_args()
    from web.field.onepass import engine

    a.out.mkdir(parents=True, exist_ok=True)
    models = engine.Models(unified=str(a.detector), fields=["main", "corners"], cloth_conf=0.3, raw=True)
    for key in a.matches:
        match, cams = json.loads((a.root / "matches" / f"{key}.json").read_text()), cameras(a.root, key)
        start = time.perf_counter()
        obs, _ = engine.observe_fast(match, cams, models, until=match["corners_until"])
        trace, packed = engine.assemble(obs, cams)
        result = engine.solve(match, trace, packed, obs["panels"], obs["roster"])
        spent = time.perf_counter() - start
        with (a.out / f"{key}.pkl").open("wb") as f:
            pickle.dump({"match": match, "result": result, "pieces": obs["pieces"], "cameras": {n: c.to_json() for n, c in cams.items()}}, f)
        print(key, sorted(cams), f"{spent:.0f} s,", {n: sum(map(len, v.values())) for n, v in obs["pieces"].items()}, "pieces seen", flush=True)


if __name__ == "__main__":
    main()
