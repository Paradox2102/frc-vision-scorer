"""CPU inference only for the optional three-model orientation ensemble."""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn


def network(count):
    layers = []
    channels = 3
    for width in (32, 64, 96, 128):
        for _ in range(2):
            layers.extend(
                [
                    nn.Conv2d(channels, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.SiLU(),
                ]
            )
            channels = width
        layers.append(nn.MaxPool2d(2))
    layers.extend(
        [
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(256, count * 7),
        ]
    )
    return nn.Sequential(*layers)


def load(directory, count):
    root = Path("data/orientation").resolve()
    ensemble = []
    for seed in (1, 2, 3):
        path = (root / directory / f"curie-{seed}.npz").resolve()
        if not path.is_relative_to(root):
            raise ValueError("invalid checkpoint")
        model = network(count)
        with np.load(path, allow_pickle=False) as weights:
            model.load_state_dict({k: torch.from_numpy(weights[k]) for k in weights.files})
        ensemble.append(model.eval())
    return ensemble


@torch.inference_mode()
def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    models = load(sys.argv[1], int(sys.argv[2]))
    pipe = sys.stdin.buffer
    while line := pipe.readline():
        heads = json.loads(line)
        if not 1 <= len(heads) <= 128:
            raise ValueError("invalid batch")
        batch = bytearray(pipe.read(len(heads) * 64 * 64 * 3))
        tiles = torch.frombuffer(batch, dtype=torch.uint8).reshape(-1, 64, 64, 3)
        x = tiles.float().permute(0, 3, 1, 2) / 255 - 0.25
        output = []
        for model in models:
            y = model(x).reshape(len(x), -1, 7)
            reflected = model(x.flip(3)).reshape_as(y)
            reflected *= x.new_tensor([-1, 1, 1, -1, 1, -1, 1])
            values = 0.5 * (y + reflected)
            values[:, :, 6] = values[:, :, 6].sigmoid()
            output.append(values[torch.arange(len(x)), heads])
        print(json.dumps(torch.stack(output).mean(0).tolist(), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
