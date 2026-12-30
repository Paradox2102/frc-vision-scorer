"""Who sent a ball, and when: a small network over each robot's own pictures.

The eye runs during the single video pass on every detected robot, before anyone knows whose it is. Once the solver has
named the paths, the saved features of one team are read in order and become launch rates per tenth of a second.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

SIZE, REACH = 96, 2.4
VIEWS = ("main", "corner_left", "corner_right")
CORNER_CONF = 0.4
NEAR_M = 1.3  # a corner sighting this close to a path belongs to it
LAG_S = 0.034  # the motion picture compares with this long ago
WEIGHTS = Path(__file__).resolve().parents[3] / "models/onepass/shots.pt"


def window(box):
    """A square around the robot that reaches well above it, where its shots go."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * REACH
    cx, bottom = (x0 + x1) / 2, y1 + 0.1 * side
    return cx - side / 2, bottom - side, side


def cut(image, change, box):
    """96 x 192 picture: the view on the left, motion on the right. Outside the panel is black."""
    x, y, side = window(box)
    m = np.float32([[SIZE / side, 0, -x * SIZE / side], [0, SIZE / side, -y * SIZE / side]])
    flags = cv2.INTER_AREA if side > SIZE else cv2.INTER_LINEAR
    left = cv2.warpAffine(image, m, (SIZE, SIZE), flags=flags)
    right = cv2.warpAffine(change, m, (SIZE, SIZE), flags=flags)
    return np.hstack([left, cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)])


def motion(image, before):
    """The largest change of any colour channel, as one grey picture."""
    return cv2.absdiff(image, before).max(axis=2)


def stack(tile):
    """96 x 192 x 3 tile -> 4 x 96 x 96."""
    return np.concatenate([tile[:, :SIZE], tile[:, SIZE:, :1]], 2).transpose(2, 0, 1)


def block(a, b, stride):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(),
                         nn.Conv2d(b, b, 3, 1, 1, groups=b, bias=False), nn.Conv2d(b, b, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class ShotNet(nn.Module):
    """Balls sent per 0.1 s, from up to three cameras at once.

    The eye turns one picture [4, 96, 96] (colour and motion, 0..1) into ``dim`` numbers. For every tick a learned gate
    weighs the cameras that see the robot. The temporal part reads about five seconds around each tick and returns the log
    rates of balls to the own hub and of other balls.
    """

    VIEWS = 3  # main, corner left, corner right

    def __init__(self, width=24, dim=128):
        super().__init__()
        w = width
        self.eye = nn.Sequential(nn.Conv2d(4, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.SiLU(), block(w, 2 * w, 2),
                                 block(2 * w, 4 * w, 2), block(4 * w, 6 * w, 2), nn.Conv2d(6 * w, 32, 1), nn.SiLU(), nn.Flatten(),
                                 nn.Linear(32 * 6 * 6, dim), nn.LayerNorm(dim), nn.SiLU())
        self.place = nn.Embedding(2, dim)  # main or corner
        nn.init.normal_(self.place.weight, std=0.02)
        self.gate = nn.Linear(dim, 1)
        layers = []
        for d in (1, 2, 4, 8):
            layers += [nn.Conv1d(dim + 2 if d == 1 else dim, dim, 5, padding=2 * d, dilation=d), nn.GroupNorm(8, dim), nn.SiLU(),
                       nn.Dropout1d(0.1)]
        self.time = nn.Sequential(*layers)
        self.out = nn.Conv1d(2 * dim, 2, 1)
        nn.init.constant_(self.out.bias, -3.0)

    def look(self, x):
        return self.eye(x)

    def follow(self, z, seen):
        """z [N, T, 3, dim] features, seen [N, T, 3] which cameras saw the robot."""
        z = z + self.place(torch.tensor([0, 1, 1], device=z.device))
        weight = self.gate(z).squeeze(-1).float().masked_fill(seen == 0, -1e4).softmax(-1) * (seen.sum(-1, keepdim=True) > 0)
        z = (z * weight[..., None].to(z.dtype)).sum(2).transpose(1, 2)
        flags = torch.stack([seen[..., 0], seen[..., 1:].amax(-1)], 1).to(z.dtype)
        return self.out(torch.cat([z, self.time(torch.cat([z, flags], 1))], 1)).transpose(1, 2)

    def forward(self, pictures, where, seen):
        """pictures [K, 4, 96, 96] for the K true entries of ``where`` [N, T, 3], in order."""
        z = self.look(pictures)
        full = z.new_zeros(*seen.shape, z.shape[-1])
        full[where] = z
        return self.follow(full, seen)


def load(path=WEIGHTS, device="cuda"):
    saved = torch.load(path, map_location=device, weights_only=True)
    net = ShotNet()
    net.load_state_dict(saved["model"])
    return net.to(device).eval()


@torch.inference_mode()
def look(net, tiles, device="cuda", batch=1024):
    """[N, 128] features for a list of 96 x 192 pictures."""
    if not tiles:
        return np.zeros((0, 128), np.float32)
    x = np.stack([stack(t) for t in tiles])
    return np.concatenate([net.look(torch.from_numpy(x[i:i + batch]).to(device).float() / 255).float().cpu().numpy()
                           for i in range(0, len(x), batch)])


@torch.inference_mode()
def rates(net, features, count, device="cuda"):
    """{team: [count, 2]} balls per tick to the own hub and elsewhere. NaN where no camera saw the robot.

    ``features`` is {team: [(tick, view, vector)]} with views 0 main, 1 and 2 corners.
    """
    out = {}
    for team, rows in features.items():
        z, seen = torch.zeros(1, count, net.VIEWS, 128, device=device), torch.zeros(1, count, net.VIEWS, device=device)
        if rows:
            t, v = torch.tensor([r[0] for r in rows]), torch.tensor([r[1] for r in rows])
            z[0, t, v] = torch.from_numpy(np.stack([r[2] for r in rows])).to(device)
            seen[0, t, v] = 1.0
        rate = net.follow(z, seen)[0].exp().float().cpu().numpy()
        rate[seen[0].amax(-1).cpu().numpy() == 0] = np.nan
        out[team] = rate
    return out
