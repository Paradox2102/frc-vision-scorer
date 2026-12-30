"""Run frozen nets on exact and replay crops without loading test headings or visibility."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from scripts.heading.train import ORDERS, inputs, network


@torch.inference_mode()
def infer(tiles, bearing, present, weights, mask, device):
    x = torch.from_numpy(tiles[present])
    model = network()
    with np.load(weights, allow_pickle=False) as params:
        model.load_state_dict({k: torch.from_numpy(params[k]) for k in params.files})
    model.to(device).eval()
    pred = torch.cat(
        [model(inputs(chunk.to(device), mask)).cpu() for chunk in x.split(256)]
    )
    vectors = torch.view_as_complex(pred.reshape(len(pred), len(ORDERS), 2)).numpy()
    # Convert camera-relative Fourier moments into field coordinates.
    field = np.zeros((*present.shape, len(ORDERS)), np.complex64)
    field[present] = vectors * np.exp(1j * bearing[present, None] * np.array(ORDERS))
    return field


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("matches", nargs="+", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    for q in args.matches:
        d = np.load(args.directory / f"qm{q}.npz")
        tiles, bearing = d["tiles"], d["bearing"]
        present = np.isfinite(d["positions"]).all(axis=-1)
        predictions = {}
        for kind in ("rgb", "mask"):
            predictions[kind] = np.mean(
                [
                    infer(
                        tiles,
                        bearing,
                        present,
                        args.directory / f"{kind}-{s}.npz",
                        kind == "mask",
                        device,
                    )
                    for s in (41, 42)
                ],
                axis=0,
            )
        np.savez(args.directory / f"pred{q}.npz", **predictions)
        print(q, present.sum(), device, flush=True)


if __name__ == "__main__":
    main()
