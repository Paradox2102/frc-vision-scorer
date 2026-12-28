"""Score new views using the same earlier-match gallery and both frozen ensembles."""

import os
import sys

import cv2
import numpy as np

from .curie_track import predict
from .holdout_data import OUT, REF, TEAMS, TEST, check_split, digest
from .recover_views import DEST
from .reference_match import estimate, extract


def verify_banks(m):
    check_split({k: digest(k) for k in REF}, {k: digest(k) for k in TEST})
    for directory in ("first", "second", m):
        with np.load(OUT / directory / "views.npz") as bank:
            expected = {"sf7m1", "sf3m1"} if directory == "first" else set(REF)
            roster = TEST[m] if directory == m else TEAMS
            expected = {k for k in expected if set(roster) & set(REF[k])}
            if set(bank["match"]) != expected or any(
                roster[j] not in REF[k]
                for k, j in zip(bank["match"], bank["team"], strict=True)
            ):
                raise ValueError("Unexpected training or reference match")


def infer(m):
    verify_banks(m)
    folder = DEST / m
    data = np.load(folder / "search.npz")
    d = {
        "images": np.load(folder / "queries.npy", mmap_mode="r"),
        "valid": data["eligible"],
        "bearing": data["bearing"],
    }
    if not np.array_equal(data["teams"], TEST[m]):
        raise ValueError("Roster changed")
    for name in ("first", "second"):
        predict(
            d,
            OUT / name,
            destination=folder / f"{name}.npz",
            roster=TEST[m],
            heads=TEAMS,
        )
    print(m, "ensemble", flush=True)
    extract(d, folder=folder, active=d["valid"], references=OUT / m)
    np.savez(
        folder / "direct.npz", moments=estimate(d, folder=folder, references=OUT / m)
    )
    print(m, "matcher", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    for name in sys.argv[1:] or TEST:
        infer(name)
