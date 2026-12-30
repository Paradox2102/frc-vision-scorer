"""Small crop encoder for association and camera-relative heading.

Contrast each robot against both of its alliance partners within the match.
No classification weights are tied to a roster, year or game.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def bearing(boxes, reversed_view):
    u = (boxes[..., 0] + boxes[..., 2]) / 2
    return (np.pi if reversed_view else 0.0) - np.arctan((u - 960) / 1350.0)


class VisionNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        prev = 3
        for n, stride in ((24, 2), (32, 1), (48, 2), (64, 2), (96, 2)):
            layers += [
                nn.Conv2d(prev, n, 3, stride, padding=1, bias=False),
                nn.BatchNorm2d(n),
                nn.SiLU(),
            ]
            prev = n
        self.extract = nn.Sequential(
            *layers,
            nn.Flatten(),
            nn.Linear(96 * 9, 192),
            nn.BatchNorm1d(192),
            nn.SiLU(),
        )
        self.identity = nn.Linear(192, 64)
        self.direction = nn.Linear(192, 4)

    def forward(self, x):
        z = self.extract(x)
        return F.normalize(self.identity(z)), self.direction(z)


def images(x):
    return x.permute(0, 3, 1, 2).float() / 100.0 - 1.0


def training_set(directory, device):
    blocks = []
    keys = []
    rows = []
    for file in sorted(directory.glob("*.npz")):
        with np.load(file, allow_pickle=False) as a:
            if "tiles" not in a or str(a["split"]) != "train":
                continue
            present = a["mask"]
            b = a["boxes"]
            state = a["state"]
            # Layout from the training camera only, used to convert angle targets.
            reversed_view = (
                np.corrcoef(state[:, :, 0][present], b[:, :, 0][present])[0, 1] < 0
            )
            angle = state[:, :, 2] - bearing(b, reversed_view)
            keys.append(file.stem)
            for j in [0, 3]:
                ok = present[:, j : j + 3].all(1)
                if ok.sum() < 16:
                    continue
                blocks.append(torch.from_numpy(a["tiles"][ok, j : j + 3]).to(device))
                rows.append(
                    torch.from_numpy(angle[ok, j : j + 3].astype(np.float32)).to(device)
                )
    lengths = torch.tensor([len(r) for r in rows], device=device)
    return (
        torch.cat(blocks),
        torch.cat(rows),
        lengths.cumsum(0) - lengths,
        lengths,
        keys,
    )


def train(root, out, steps, device):
    torch.manual_seed(3128)
    net = VisionNet().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    raw, angles, offset, n, keys = training_set(root, device)
    print("games", len(keys), "views", len(raw) * 3, flush=True)
    start = time.perf_counter()
    batches = 48
    labels = torch.arange(3, device=device).repeat(batches)
    for i in range(steps):
        game = torch.randint(len(n), (batches, 1), device=device)
        index = offset[game] + (torch.rand(batches, 2, device=device) * n[game]).long()
        theta = angles[index].flatten()
        x = images(raw[index].flatten(0, 2))
        # Independently jitter crops to break background and colour shortcuts.
        x = x * (0.7 + 0.6 * torch.rand(len(x), 3, 1, 1, device=device))
        x = x + 0.09 * torch.randn_like(x)
        shift = torch.randint(-3, 4, (2,)).tolist()
        x = F.pad(x, (3, 3, 3, 3))[
            :, :, 3 + shift[0] : 51 + shift[0], 3 + shift[1] : 51 + shift[1]
        ]
        hidden = torch.rand(len(x), 1, 6, 6, device=device) < 0.06
        x = x.masked_fill(F.interpolate(hidden.float(), scale_factor=8).bool(), 0)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"
        ):
            embedding, pose = net(x.contiguous(memory_format=torch.channels_last))
        a, b = embedding.float().view(batches, 2, 3, -1).unbind(1)
        sim = (a @ b.transpose(1, 2)) * 10.0
        match = (
            F.cross_entropy(sim.flatten(0, 1), labels)
            + F.cross_entropy(sim.transpose(1, 2).flatten(0, 1), labels)
        ) * 0.5
        target = torch.stack(
            [theta.cos(), theta.sin(), (4 * theta).cos(), (4 * theta).sin()], dim=1
        )
        loss = match + 1.5 * F.mse_loss(pose.float(), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
        if (i + 1) % 400 == 0:
            print(
                i + 1,
                round(loss.item(), 4),
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    torch.save({"vision": net.state_dict(), "matches": keys, "steps": steps}, out)


def load(path, device="cpu"):
    model = VisionNet()
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["vision"]
    )
    return model.to(device).eval()


@torch.inference_mode()
def predict(net, tiles, mask, device):
    ids = np.zeros((*mask.shape, 64), np.float32)
    poses = np.zeros((*mask.shape, 4), np.float32)
    if mask.any():
        rows = [
            net(images(t.to(device))) for t in torch.from_numpy(tiles[mask]).split(512)
        ]
        ids[mask] = torch.cat([r[0] for r in rows]).cpu().numpy()
        poses[mask] = torch.cat([r[1] for r in rows]).cpu().numpy()
    return ids, poses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=3200)
    a = parser.parse_args()
    train(a.sets, a.out, a.steps, a.device)
