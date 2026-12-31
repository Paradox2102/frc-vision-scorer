"""Is there coral on this branch? One look at a straightened reef picture answers for all 36 places.

The features are read along the tube each coral would form, so the network only learns what coral looks like, not where the
branches are. Every view also says how far it can be trusted for each place, and the views of one moment are joined by that.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from web.device import best_device

WEIGHTS = Path(__file__).resolve().parents[3] / "models/onepass/reef.pt"
KINDS = {"barge": 0, "main": 1}


class Block(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.path = nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        self.skip = nn.Identity() if a == b and stride == 1 else nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.path(x) + self.skip(x))


class ReefNet(nn.Module):
    def __init__(self, width=32, dim=96):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(3, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.SiLU(), Block(w, w))
        self.fine = nn.Sequential(Block(w, 2 * w, 2), Block(2 * w, 2 * w))
        self.wide = nn.Sequential(Block(2 * w, 4 * w, 2), Block(4 * w, 4 * w), Block(4 * w, 6 * w, 2), Block(6 * w, 6 * w))
        self.near, self.far = nn.Conv2d(2 * w, dim, 1), nn.Conv2d(6 * w, dim, 1)
        self.level, self.kind = nn.Embedding(3, dim), nn.Embedding(2, dim)
        self.head = nn.Sequential(nn.Linear(6 * dim + dim + 1, 256), nn.SiLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 2))

    def forward(self, x, spots, facing, kind):
        """x [N, 3, H, W] in 0..1, spots [N, 36, 6, 2] pixels, facing [N, 36], kind [N] -> (coral logit, trust) [N, 36]."""
        n, _, h, w = x.shape
        fine = self.fine(self.stem((x - 0.45) / 0.25))
        wide = self.far(self.wide(fine))
        grid = torch.stack([spots[..., 0] / w, spots[..., 1] / h], -1) * 2 - 1
        look = [nn.functional.grid_sample(f, grid, align_corners=False) for f in (self.near(fine), wide)]  # [N, dim, 36, 6]
        tube = (look[0] + look[1]).permute(0, 2, 3, 1).flatten(2)
        level = torch.arange(36, device=x.device) // 12
        note = self.level(level)[None] + self.kind(kind)[:, None]
        out = self.head(torch.cat([tube, note.expand(n, -1, -1), facing[..., None]], -1))
        return out[..., 0], out[..., 1]


def join(logits, trust, views):
    """Views of one moment to one answer. ``views`` [M, V] indexes into the N pictures, -1 where a view is missing."""
    have = (views >= 0)[..., None]
    pick = views.clamp(min=0)
    weight = trust[pick].masked_fill(~have, -1e4).softmax(1)
    return (logits[pick] * weight).sum(1)


def load(path=WEIGHTS, device=None):
    device = device or best_device()
    net = ReefNet()
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])
    return net.to(device).eval()


@torch.inference_mode()
def look(net, pictures, spots, facing, kind, batch=128):
    """(logits, trust) [N, 36] for pictures of one view."""
    out, device = [], next(net.parameters()).device
    s, f, k = torch.from_numpy(spots).to(device)[None], torch.from_numpy(facing).to(device)[None], torch.tensor([KINDS[kind]], device=device)
    for i in range(0, len(pictures), batch):
        x = torch.from_numpy(np.stack(pictures[i:i + batch])).to(device).permute(0, 3, 1, 2).float() / 255
        n = len(x)
        with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
            a, b = net(x, s.expand(n, -1, -1, -1), f.expand(n, -1), k.expand(n))
        out.append(torch.stack([a, b], -1).float().cpu().numpy())
    out = np.concatenate(out) if out else np.zeros((0, 36, 2), np.float32)
    return out[..., 0], out[..., 1]
