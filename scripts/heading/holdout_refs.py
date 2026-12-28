"""Build two team-specific training archives without any target-match views."""

import csv
import os
from pathlib import Path

import cv2
import numpy as np

from .holdout_data import OUT, REF, TEAMS, TEST, check_split, digest


def rows():
    with Path(__file__).with_name("holdout_refs.csv").open() as src:
        for row in csv.DictReader(src):
            m = row["match"]
            team = int(row["team"])
            if m in TEST or m not in REF or team not in REF[m]:
                raise ValueError("Reference split violation")
            yield m, team, int(row["frame"]), row["view_degrees"]


def build():
    check_split({m: digest(m) for m in REF}, {m: digest(m) for m in TEST})
    refs = {}
    for m in REF:
        with np.load(OUT / (m + ".npz")) as z:
            if str(z["sha"]) != digest(m) or not np.array_equal(z["teams"], REF[m]):
                raise ValueError("Wrong gallery")
            refs[m] = dict(z)
    examples = []
    for m, team, f, label in rows():
        r = refs[m]
        j = REF[m].index(team)
        (i,) = np.flatnonzero(r["frames"][:, j] == f)
        for c in np.flatnonzero(r["valid"][i, j]):
            if c and (label == "-" or r["support"][i, j, c] < 1):
                continue
            tile = cv2.resize(
                r["images"][i, j, c], (64, 64), interpolation=cv2.INTER_AREA
            )
            angle = (
                0
                if label == "-"
                else np.deg2rad(float(label))
                + r["bearing"][i, j, 0]
                - r["bearing"][i, j, c]
            )
            examples.append(
                (
                    tile,
                    TEAMS.index(team),
                    angle,
                    label != "-",
                    1 if not c else 0.65,
                    m,
                    f,
                    c,
                )
            )
    keys = ["tiles", "team", "angle", "quality", "weight", "match", "frame", "camera"]
    bank = {k: np.array(col) for k, col in zip(keys, zip(*examples))}
    for k in ("weight", "angle", "quality"):
        bank[k] = bank[k].astype(np.float32)
    for name in ("first", "second"):
        path = OUT / name
        path.mkdir(exist_ok=True)
        use = (
            np.isin(bank["match"], ["sf7m1", "sf3m1"])
            if name == "first"
            else np.ones(len(examples), bool)
        )
        part = {k: val[use] for k, val in bank.items()}
        if name == "second":
            sector = np.floor((np.degrees(part["angle"]) + 45) % 360 / 90).astype(int)
            for j in range(len(TEAMS)):
                sel = (part["team"] == j) & (part["quality"] > 0)
                counts = np.bincount(sector[sel], minlength=4)
                part["weight"][sel] *= np.clip(
                    np.sqrt(counts.mean() / counts[sector[sel]]), 0.7, 1.8
                )
        np.savez_compressed(path / "views.npz", **part)
        print(
            name, len(part["tiles"]), part["quality"].sum(), (part["camera"] > 0).sum()
        )
    for m, teams in TEST.items():
        use = np.isin(bank["team"], [TEAMS.index(t) for t in teams])
        part = {k: v[use] for k, v in bank.items()}
        part["team"] = np.array([teams.index(TEAMS[j]) for j in part["team"]])
        np.savez_compressed(OUT / m / "views.npz", **part)


if __name__ == "__main__":
    os.umask(0o077)
    build()
