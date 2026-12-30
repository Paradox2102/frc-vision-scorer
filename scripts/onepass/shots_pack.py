"""Join shot pictures of all cameras with their labels into files a trainer can map from disk.

    python -m scripts.onepass.shots_pack SITE ROOT OUT      ROOT holds shots/, shots_corner/ and shots_sim/

For each match: OUT/key.bin with the JPEG bytes, and OUT/key.npz with slot, tick, view, byte ends and per-robot labels.
``trust`` marks tenths where a missing shot really means no shot.
"""

import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

SLOTS = ("R1", "R2", "R3", "B1", "B2", "B3")


def export_labels(site, key, count):
    """hub, other and trust [6, T] from a public export, also for moments when the main camera lost the robot."""
    event = key.split("_")[0]
    with zipfile.ZipFile(site / f"{event}.zip") as z:
        data = json.loads(z.read(f"{event}/{key}/frames.json"))
    first, tracks = data["tracks_f0"], data["tracks"]
    ix = {n: i for i, n in enumerate(data["launches"]["fields"])}
    hub, other, unsure = np.zeros((6, count), np.int16), np.zeros((6, count), np.int16), np.zeros((6, count), bool)
    for r in data["launches"]["rows"]:
        i = (r[ix["launch_frame"]] - first) // 3
        if not 0 <= i < count:
            continue
        if (s := r[ix["slot"]]) in SLOTS:
            (hub if r[ix["target"]] == "own_hub" else other)[SLOTS.index(s), i] += 1
        elif r[ix["unassigned_reason"]] in ("ambiguous", "stream"):
            for s in str(r[ix["candidates"]] or "").split(";"):
                if s in SLOTS:
                    unsure[SLOTS.index(s), max(0, i - 1):i + 2] = True
    seen = np.array([[tracks[s]["b0"][3 * i] is not None for i in range(count)] for s in SLOTS])
    return hub, other, (seen & ~unsure) | (hub + other > 0)


def write(out, key, rows, blobs, hub, other, trust, simulated, scored=None, missed=None):
    order = sorted(range(len(rows)), key=lambda n: rows[n])
    with (out / f"{key}.bin").open("wb") as f:
        for n in order:
            f.write(blobs[n])
    table = np.array([rows[n] for n in order], np.int32)
    zero = np.zeros_like(hub)
    np.savez(out / f"{key}.npz", slot=table[:, 0], tick=table[:, 1], view=table[:, 2], ends=np.cumsum([0, *(len(blobs[n]) for n in order)]),
             hub=hub, other=other, trust=trust, simulated=simulated, scored=zero if scored is None else scored, missed=zero if missed is None else missed)


def main(site, root, out):
    site, root, out = Path(site), Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for file in sorted((root / "shots").glob("*.pkl")):
        key = file.stem
        if (out / f"{key}.npz").exists():
            continue
        d = pickle.loads(file.read_bytes())
        rows, blobs = [(SLOTS.index(r[0]), r[1], 0) for r in d["rows"]], list(d["pictures"])
        extra = root / "shots_corner" / f"{key}.pkl"
        corner = 0
        if extra.exists():
            c = pickle.loads(extra.read_bytes())
            rows += [(SLOTS.index(r[0]), r[1], r[2]) for r in c["rows"]]
            blobs += c["pictures"]
            corner = len(c["rows"])
        write(out, key, rows, blobs, *export_labels(site, key, d["ticks"]), False)
        print(key, len(rows), corner, flush=True)
    for file in sorted((root / "shots_sim").glob("*.pkl")):
        key = "sim_" + file.stem
        if (out / f"{key}.npz").exists():
            continue
        d = pickle.loads(file.read_bytes())
        label = {n: np.stack([d["labels"][s][n] for s in SLOTS]) for n in ("hub", "other", "scored", "missed")}
        write(out, key, [(SLOTS.index(s), i, v) for s, i, v in d["rows"]], d["pictures"], label["hub"], label["other"],
              np.ones(label["hub"].shape, bool), True, label["scored"], label["missed"])
        print(key, len(d["rows"]), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
