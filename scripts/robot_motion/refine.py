"""Learn to localize a robot through jitter, partial observations and brief identity switches."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .motion import traces


class Refiner(nn.Module):
    """Translation independent. Predict a displacement, not a field coordinate."""

    def __init__(self):
        super().__init__()
        self.start = nn.Conv1d(5, 48, 1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(48, 48, 3, padding=d, dilation=d),
                    nn.SiLU(),
                    nn.Conv1d(48, 48, 1),
                )
                for d in [1, 2, 4, 8, 4, 2, 1]
            ]
        )
        self.finish = nn.Conv1d(48, 3, 1)

    def forward(self, xy, observed):
        dx = torch.diff(xy, dim=1)
        x = torch.cat(
            [F.pad(dx, (0, 0, 1, 0)), F.pad(dx, (0, 0, 0, 1)), observed[:, :, None]], 2
        )
        z = self.start(x.transpose(1, 2))
        for layer in self.blocks:
            z = z + layer(z)
        out = self.finish(z).transpose(1, 2)
        return out[:, :, :2], out[:, :, 2]


def examples(tracks, idx, batch):
    device = tracks.device
    frames = 55

    def random(*shape):
        return torch.rand(batch, *shape, device=device)

    def rand(k):
        return torch.randint(k, (batch,), device=device)

    def noise(n):
        return torch.randn(batch, n, 2, device=device)

    row = idx[rand(len(idx))]
    t = torch.arange(frames, device=device)
    target = rand(3)
    orig = tracks[row[:, None] + t, target[:, None], :2]
    other = tracks[row[:, None] + t, ((target + 1 + rand(2)) % 3)[:, None], :2]
    pos = orig + (0.01 + 0.16 * random(1, 1)) * noise(frames) + 0.1 * noise(1)
    # Either an offset lasting a few frames or a nearby competing trajectory.
    a = rand(24) + 5
    b = a + rand(17) + 1
    d = (
        other[torch.arange(batch, device=device), a]
        - orig[torch.arange(batch, device=device), a]
    )
    alt = torch.where(
        ((d.norm(dim=1) < 4) & (rand(2) == 1))[:, None, None],
        other - orig,
        noise(1) * (0.4 + random(1, 1)),
    )
    jump = (a[:, None] <= t) & (t < b[:, None]) & (random(1) < 0.52)
    pos = pos + alt * jump[:, :, None]
    # The tracker coasts through missing detections, sometimes onto a rival.
    a = rand(32) + 1
    b = a + rand(18) + 2
    u = ((t - a[:, None]) / (b - a)[:, None]).clamp(0, 1)
    lo = pos[torch.arange(batch, device=device), a]
    hi = pos[torch.arange(batch, device=device), b]
    gap = (t > a[:, None]) & (t < b[:, None]) & (random(1) < 0.83)
    interpolate = lo[:, None] + (hi - lo)[:, None] * u[:, :, None]
    pos = torch.where(gap[:, :, None], interpolate, pos)
    visible = (~gap) & (random(frames) > 0.04)
    return pos, visible.float(), orig


def train(root, out, steps, device):
    torch.manual_seed(3128)
    tracks, index, keys = traces(root, "train", device)
    # Keep the full 55-frame training window within its own alliance and game.
    # Rebuild the allowed range explicitly per match.
    valid = []
    offset = 0
    for k in keys:
        with np.load(root / f"{k}.npz", allow_pickle=False) as z:
            size = len(z["state"])
        for _ in range(2):
            valid.extend(range(offset, offset + size - 54))
            offset += size
    index = torch.tensor(valid, device=device)
    net = Refiner().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    start = perf_counter()
    for i in range(steps):
        noisy, vis, orig = examples(tracks, index, 128)
        offset, logit = net(noisy, vis)
        delta = orig - noisy
        large = delta.norm(dim=-1) > 0.75
        loss = F.smooth_l1_loss(
            offset, delta, beta=0.12
        ) + 0.12 * F.binary_cross_entropy_with_logits(logit, large.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
        if (i + 1) % 500 == 0:
            print(
                i + 1,
                round(loss.item(), 4),
                round(perf_counter() - start, 2),
                flush=True,
            )
    torch.save({"refine": net.state_dict(), "matches": keys, "steps": steps}, out)


def load(path):
    net = Refiner()
    net.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["refine"]
    )
    return net.eval()


@torch.inference_mode()
def predict(net, xy, visible, frames):
    # Break at any absent location or discontinuous clock. Pad by replicating
    # endpoints so a nearby lost robot can never become input to this segment.
    step = np.median(np.diff(frames))
    runs = []
    for j in range(xy.shape[1]):
        idx = np.flatnonzero(np.isfinite(xy[:, j]).all(1))
        for part in np.split(
            idx, np.where((np.diff(idx) != 1) | (np.diff(frames[idx]) != step))[0] + 1
        ):
            if len(part) >= 6:
                runs.append((j, part))
    delta = np.zeros_like(xy)
    risk = np.zeros(xy.shape[:2], np.float32)
    if not runs:
        return delta, risk
    length = max(len(ii) for _, ii in runs)
    j = np.array([a for a, _ in runs])[:, None]
    rows = np.stack([np.pad(ii, (0, length - len(ii)), mode="edge") for _, ii in runs])
    points = torch.as_tensor(xy[rows, j], dtype=torch.float32)
    obs = torch.as_tensor(visible[rows, j], dtype=torch.float32)
    offset, logits = net(points, obs)
    for k, (team, ii) in enumerate(runs):
        delta[ii, team] = offset[k, : len(ii)].numpy()
        risk[ii, team] = logits[k, : len(ii)].sigmoid().numpy()
    return delta, risk


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=3500)
    a = p.parse_args()
    train(a.sets, a.out, a.steps, a.device)
