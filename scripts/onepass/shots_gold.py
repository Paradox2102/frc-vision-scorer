"""Score shot detection on hand-labelled firing seconds: did this robot shoot in this second?

    python -m scripts.onepass.shots_gold GOLD_DIR REPLAY_ID [REPLAY_ID ...]

Reads the ``shots`` block a one-pass replay saves. Passing seconds are left out, as in the fuel-speed comparison.
The cut-off is fixed before looking: a second counts as shooting from half an expected ball.
"""

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

CUT = 0.5


def truth(gold, first, last):
    fps = gold["fps"]
    teams = sorted(gold["robots"])
    start, stop = math.ceil(first / fps), math.floor(last / fps)
    y = np.zeros((len(teams), stop - start), np.int8)
    for j, team in enumerate(teams):
        for lo, hi, label in gold["robots"][team]:
            for s in range(int(lo / fps), int(hi / fps) + 1):
                if min(hi, (s + 1) * fps) - max(lo, s * fps) >= 0.5 * fps and start <= s < stop:
                    y[j, s - start] = 1 if label == "firing" else -1
    return teams, start, y


def score(pred, y):
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    return {"true": tp, "false": fp, "missed": fn, "precision": round(tp / max(1, tp + fp), 3), "recall": round(tp / max(1, tp + fn), 3),
            "f1": round(2 * tp / max(1, 2 * tp + fp + fn), 3)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gold", type=Path)
    p.add_argument("replays", nargs="+")
    a = p.parse_args()
    everything = []
    for rid in a.replays:
        folder = Path("web/replays") / rid
        meta = json.loads((folder / "meta.json").read_text())
        doc = json.load(gzip.open(folder / "floor_fuel.json.gz", "rt"))
        gold = json.loads((a.gold / f"{doc['meta']['match_key']}.json").read_text())
        teams, start, y = truth(gold, meta["frames"][0]["frame_num"], meta["frames"][-1]["frame_num"])
        seconds = np.array([f["frame_num"] for f in meta["frames"]]) / gold["fps"]
        expected = np.zeros(y.shape)
        for j, team in enumerate(teams):
            for t, rate in zip(seconds, doc["shots"]["hub"].get(team, ()), strict=False):
                if 0 <= (k := int(t) - start) < y.shape[1]:
                    expected[j, k] += rate
        everything.append((expected, y))
        print(doc["meta"]["match_key"], json.dumps(score(expected > CUT, y)))
    x, y = (np.concatenate([e[i].ravel() for e in everything]) for i in (0, 1))
    print("both", json.dumps(score(x > CUT, y)))
    print("other cut-offs, for information:", {c: score(x > c, y)["f1"] for c in (0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5)})


if __name__ == "__main__":
    main()
