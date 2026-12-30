"""Bridge a hole in a sampled trajectory using only the tracks on its two sides.

The model operates in metres in a local frame. It never sees a team number,
match clock, field location, game object, score or broadcast layout.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HISTORY = 6
MAX_GAP = 30


def basis(delta):
    norm = delta.norm(dim=-1, keepdim=True)
    default = torch.tensor([1.0, 0.0], device=delta.device)
    axis = torch.where(norm > 1e-5, delta / norm.clamp_min(1e-5), default)
    return torch.stack([axis, torch.stack([-axis[:, 1], axis[:, 0]], dim=1)], dim=1)


def features(x, dt):
    # x is [batch, left/right, near-to-far, xy]. Align +x with the two endpoints.
    ends = x[:, :, 0]
    delta = ends[:, 1] - ends[:, 0]
    axes = basis(delta)
    rel = x - ends[:, :, None]
    local = rel.flatten(1, 2) @ axes.transpose(1, 2)
    speed = delta.norm(dim=-1) / dt
    return torch.cat([local.flatten(1), speed[:, None], dt[:, None]], dim=1), axes


class MotionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * HISTORY + 2, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        self.head = nn.Linear(64, 6)
        # A separate branch sees angular changes relative to the last orientation.
        # Swerve drive lets a robot turn independently of its direction of travel.
        self.angular = nn.Sequential(
            nn.Linear(4 * HISTORY + 1, 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, 4),
        )

    def forward(self, x, dt, u):
        z, axes = features(x, dt)
        p = self.head(self.net(z))
        # Cubic residual vanishes at both known endpoints.
        local = p[:, :2] + (2 * u[:, None] - 1) * p[:, 2:4]
        offset = (local[:, None] @ axes).squeeze(1)
        line = x[:, 0, 0] + u[:, None] * (x[:, 1, 0] - x[:, 0, 0])
        xy = line + (dt * u * (1 - u))[:, None] * offset
        return xy, p[:, 4], F.softplus(p[:, 5])

    def direction(self, theta, dt, u):
        start = theta[:, 0, 0]
        rel = theta.flatten(1) - start[:, None]
        p = self.angular(torch.cat([rel.cos(), rel.sin(), dt[:, None]], 1))
        # Unit complex interpolation avoids the 359-to-0 discontinuity.
        end = theta[:, 1, 0] - start
        w = (dt * u * (1 - u))[:, None]
        vec = torch.stack([1 - u + u * end.cos(), u * end.sin()], dim=1) + w * (
            p[:, :2] + (2 * u[:, None] - 1) * p[:, 2:]
        )
        return start + torch.atan2(vec[:, 1], vec[:, 0])


def traces(directory, split, device):
    data = []
    for p in sorted(directory.glob("*.npz")):
        with np.load(p, allow_pickle=False) as a:
            if str(a["split"]) != split:
                continue
            data.append((p.stem, a["state"]))
    if not data:
        raise ValueError("No training matches")
    # Each row contains one alliance with the same three robots throughout.
    tensor = torch.tensor(
        np.concatenate([s[:, k : k + 3] for _, s in data for k in [0, 3]]),
        device=device,
    )
    valid = []
    i = 0
    for _, s in data:
        for _ in range(2):
            valid.extend(range(i + HISTORY, i + len(s) - HISTORY - MAX_GAP))
            i += len(s)
    return tensor, torch.tensor(valid, device=device), [m for m, _ in data]


def sample(tracks, index, n):
    device = tracks.device

    def rand(k):
        return torch.randint(k, (n,), device=device)

    def noise(*shape):
        return torch.randn((n, *shape), device=device)

    start = index[rand(len(index))]
    gap = rand(MAX_GAP - 1) + 2
    mid = (torch.rand(n, device=device) * (gap - 1)).long() + 1
    u = mid.float() / gap
    team = rand(3)
    alt = (team + 1 + rand(2)) % 3
    times = torch.arange(HISTORY, device=device)
    left = tracks[start[:, None] - times, team[:, None]]
    after = tracks[(start + gap)[:, None] + times, team[:, None]]
    false = tracks[(start + gap)[:, None] + times, alt[:, None]]
    y = tracks[start + mid, team]
    # Pick an impostor of the same alliance for half of the links.
    good = rand(2).bool()
    right = torch.where(good[:, None, None], after, false)
    xy = torch.stack([left[:, :, :2], right[:, :, :2]], 1)
    scale = torch.rand(n, 1, 1, 1, device=device)
    xy = xy + scale * (0.105 * noise(2, HISTORY, 2) + 0.14 * noise(2, 1, 2))
    theta = torch.stack([left[:, :, 2], after[:, :, 2]], 1) + 0.10 * noise(2, HISTORY)
    return xy, theta, gap / 10.0, u, y, good


def train(root, out, steps, device):
    torch.manual_seed(3128)
    net = MotionNet().to(device)
    tracks, index, keys = traces(root, "train", device)
    if len(keys) not in (35, 40):
        raise ValueError("Unexpected training set")
    print("games", len(keys), "robot positions", len(tracks) * 3, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    start = time.perf_counter()
    for step in range(steps):
        x, angles, dt, u, y, good = sample(tracks, index, 1024)
        xy, link, err = net(x, dt, u)
        rad = net.direction(angles, dt, u)
        dist = (xy - y[:, :2]).norm(dim=1)
        loss = (dist * good).mean() * 4 + F.binary_cross_entropy_with_logits(
            link, good.float()
        )
        loss += ((dist.detach() - err).abs() * good).mean()
        loss += (1 - (rad - y[:, 2]).cos()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if (step + 1) % 500 == 0:
            print(
                step + 1,
                round(loss.item(), 4),
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    torch.save({"motion": net.state_dict(), "matches": keys, "steps": steps}, out)


def load(path, device="cpu"):
    net = MotionNet()
    net.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["motion"]
    )
    return net.to(device).eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    train(a.sets, a.out, a.steps, a.device)
