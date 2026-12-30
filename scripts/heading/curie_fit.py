"""Adapt the simulated encoder to annotated broadcast crops and team-specific heading heads."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .train import ORDERS, augment, inputs, network
else:
    from train import ORDERS, augment, inputs, network


def create(count=5):
    model = network()
    model[-1] = nn.Linear(256, count * 7)
    return model


def fit(directory, seed):
    torch.manual_seed(seed)
    data = np.load(directory / "views.npz")
    count = int(data["team"].max()) + 1
    model = create(count)
    with np.load(directory / "rgb-41.npz") as weights:
        params = {k: torch.from_numpy(weights[k]) for k in weights.files}
    last = str(len(model) - 1)
    for item in ("weight", "bias"):
        key = f"{last}.{item}"
        params[key] = torch.cat([params[key], torch.zeros_like(params[key][:1])])
        params[key] = torch.cat([params[key]] * count)
    model.load_state_dict(params)
    model.cuda().to(memory_format=torch.channels_last)
    tiles, team, angle, quality, weight = [
        torch.from_numpy(data[k]).cuda()
        for k in ("tiles", "team", "angle", "quality", "weight")
    ]
    k = angle.new_tensor(ORDERS)
    # Balance the development match with the independent reference matches.
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.02)
    epochs, steps, batch = 65, round(12 * count / 5), 128
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 0.0012, epochs=epochs, steps_per_epoch=steps
    )
    for epoch in range(epochs):
        total = angle.new_zeros(())
        for _ in range(steps):
            idx = torch.multinomial(weight, batch, replacement=True)
            x, a = augment(inputs(tiles[idx], False), angle[idx])
            x = x + 0.022 * torch.randn_like(x)
            phase = a[:, None] * k
            target = torch.stack([phase.cos(), phase.sin()], dim=-1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                raw = model(x.contiguous(memory_format=torch.channels_last)).reshape(
                    -1, count, 7
                )
                pred = raw[torch.arange(batch, device="cuda"), team[idx]]
                ok = quality[idx]
                diff = (
                    (pred[:, :6].float().view_as(target) - target * ok[:, None, None])
                    .square()
                    .mean(0)
                    .mean(-1)
                )
                loss = diff @ angle.new_tensor(
                    [1.0, 0.25, 0.15]
                ) + 0.18 * F.binary_cross_entropy_with_logits(pred[:, 6], ok)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.detach()
        if (epoch + 1) % 10 == 0:
            print(seed, epoch + 1, float(total) / steps, flush=True)
    np.savez(
        directory / f"curie-{seed}.npz",
        **{k: v.cpu().numpy() for k, v in model.state_dict().items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(torch.cuda.get_device_name(), flush=True)
    for seed in (1, 2, 3):
        fit(args.directory, seed)
