"""Make a second benchmark excluding every 2025 training game and test roster."""

import argparse
from pathlib import Path

import numpy as np

from scripts.heading.holdout_data import TEAMS
from scripts.lineup.matched import MATCHES


def split(root, out):
    roster = set(map(str, TEAMS))
    events = {k.split("_")[0] for k in MATCHES}
    for k in MATCHES:
        with np.load(root / f"replays/{k}.npz") as a:
            roster.update(map(str, a["teams"]))
    for q in (116, 118, 121):
        with np.load(f".parallax-dev/heading/qm{q}.npz") as a:
            roster.update(map(str, a["teams"]))
    files = sorted((root / "sets").glob("*.npz"))
    for p in files:
        with np.load(p) as z:
            if str(z["split"]) == "val":
                roster.update(map(str, z["teams"]))
                events.add(p.stem.split("_")[0])
    if len(files) != 44:
        raise ValueError("Incomplete input games")
    (out / "sets").mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    count = 0
    for p in files:
        with np.load(p) as z:
            if str(z["split"]) == "train":
                if (
                    not p.stem.startswith("2026")
                    or p.stem.split("_")[0] in events
                    or roster.intersection(map(str, z["teams"]))
                ):
                    print("Exclude", p.stem)
                    continue
                count += 1
        dest = out / "sets" / p.name
        if dest.exists():
            if dest.resolve() != p.resolve():
                raise FileExistsError(dest)
        else:
            dest.symlink_to(p.resolve())
    replay = out / "replays"
    if not replay.exists():
        replay.symlink_to((root / "replays").resolve())
    if count != 35 or len(list((out / "sets").glob("*.npz"))) != 39:
        raise ValueError("Unexpected split")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    split(a.root, a.out)
