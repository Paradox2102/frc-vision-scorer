"""Self-contained GPU job. Only requires this file, train.npz, NumPy and PyTorch."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ORDERS = (1, 2, 4)


def network():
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
    layers += [
        nn.Flatten(),
        nn.Linear(128 * 4 * 4, 256),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(256, 2 * len(ORDERS)),
    ]
    return nn.Sequential(*layers)


def inputs(x, mask):
    x = x.float().permute(0, 3, 1, 2) / 255
    if mask:
        # Red or blue dominance, including any similarly coloured body/field pixels.
        b, g, r = x.unbind(1)
        ink = torch.maximum(b - torch.maximum(r, g), r - torch.maximum(b, g))
        x = (ink > 0.16).float()[:, None].expand_as(x)
    return x - 0.25


def augment(x, angle):
    n = len(x)
    random = torch.rand((6, n), device=x.device)
    flip = random[0] < 0.5
    x = torch.where((random[1] < 0.5)[:, None, None, None], x.flip(1), x)
    transform = torch.zeros((n, 2, 3), device=x.device)
    scale = 0.92 + random[2] * 0.16
    transform[:, 0, 0] = scale * (1 - 2 * flip.float())
    transform[:, 1, 1] = scale
    transform[:, 0, 2] = (random[3] - 0.5) * 0.60
    transform[:, 1, 2] = (random[4] - 0.5) * 0.34
    grid = F.affine_grid(transform, x.size(), align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="border")
    return x * (0.8 + 0.4 * random[5, :, None, None, None]), torch.where(
        flip, torch.pi - angle, angle
    )


def fit(tiles, angle, mask, seed, out):
    torch.manual_seed(seed)
    start = time.monotonic()
    model = network().to(device=tiles.device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.01)
    epochs, batch = 30, 256
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        0.003,
        epochs=epochs,
        steps_per_epoch=(len(tiles) + batch - 1) // batch,
    )
    k = angle.new_tensor(ORDERS)
    for epoch in range(epochs):
        total = angle.new_zeros(())
        for idx in torch.randperm(len(tiles), device=tiles.device).split(batch):
            x, a = augment(inputs(tiles[idx], mask), angle[idx])
            phase = a[:, None] * k
            target = torch.stack([phase.cos(), phase.sin()], dim=-1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(x.contiguous(memory_format=torch.channels_last))
                loss = F.mse_loss(prediction.view_as(target), target)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.detach() * len(idx)
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(
                out,
                epoch + 1,
                float(total) / len(tiles),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    np.savez(out, **{key: v.cpu().numpy() for key, v in model.state_dict().items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    data = np.load(args.directory / "train.npz")
    tiles = torch.from_numpy(data["tiles"]).cuda()
    angle = torch.from_numpy(data["angle"]).cuda()
    for seed in (41, 42):
        for kind in ("rgb", "mask"):
            fit(
                tiles,
                angle,
                kind == "mask",
                seed,
                args.directory / f"{kind}-{seed}.npz",
            )


if __name__ == "__main__":
    main()
