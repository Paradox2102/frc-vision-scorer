"""Run both frozen Curie models and reference matching on the two new matches."""

import os
import sys

import cv2
import numpy as np

from .curie_track import predict
from .holdout_data import OUT, REF, TEAMS, TEST, check_split, digest
from .reference_match import estimate, extract
from .wireframe_refine import fuse


def infer(m, stage):
    folder = OUT / m
    check_split({s: digest(s) for s in REF}, {s: digest(s) for s in TEST})
    with np.load(folder / "dense.npz") as z:
        d = {key: z[key] for key in ("valid", "bearing", "support")}
    d["images"] = np.load(folder / "images.npy", mmap_mode="r")
    if stage == "match":
        with np.load(folder / "views.npz") as bank:
            if set(bank["match"]) != {k for k in REF if set(REF[k]) & set(TEST[m])}:
                raise ValueError("Wrong reference provenance")
        extract(d, folder=folder, active=d["valid"], references=folder)
        np.savez(
            folder / "direct.npz", moments=estimate(d, folder=folder, references=folder)
        )
        return
    models = []
    for name in ["first", "second"]:
        file = folder / f"{name}.npz"
        predict(d, OUT / name, destination=file, roster=TEST[m], heads=TEAMS)
        with np.load(file) as net:
            models.append(net["moments"] * net["quality"][..., None])
    models.append(np.load(folder / "direct.npz")["moments"])
    np.savez(
        folder / "moments.npz",
        combined=fuse(models, d["support"]),
        primary=models[0] * d["support"][..., None],
    )


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    for match in TEST:
        infer(match, sys.argv[1])
        print(match, sys.argv[1], flush=True)
