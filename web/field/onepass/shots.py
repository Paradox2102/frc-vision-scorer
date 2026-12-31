"""Who sent a ball, and when: a small network over each robot's own pictures.

The eye runs during the single video pass on every detected robot, before anyone knows whose it is. Once the solver has
named the paths, the saved features of one team are read in order and become launch rates per tenth of a second.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from web.device import best_device

SIZE, REACH = 96, 2.4
VIEWS = ("main", "corner_left", "corner_right")
CORNER_CONF = 0.4
NEAR_M = 1.3  # a corner sighting this close to a path belongs to it
LENGTH = 16.54  # of the field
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


class Mix(nn.Module):
    """Robots look at each other. Balls that a neighbour's own picture explains should not count twice."""

    def __init__(self, dim, heads=4):
        super().__init__()
        self.heads, self.norm = heads, nn.LayerNorm(dim)
        self.ask, self.answer = nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        self.place = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, heads + dim))
        self.out = nn.Linear(dim, dim)
        nn.init.zeros_(self.out.weight)  # starts as if every robot were alone
        nn.init.zeros_(self.out.bias)

    def forward(self, h, near):
        """h [N, R, T, dim], near [N, T, R, R, 6] where robot j stands as seen from robot i."""
        n, r, t, d = h.shape
        x = self.norm(h).transpose(1, 2)  # N T R dim
        q, k = self.ask(x).chunk(2, -1)
        bias, note = self.place(near).split([self.heads, d], -1)
        split = (n, t, r, self.heads, d // self.heads)
        score = torch.einsum("ntihd,ntjhd->ntijh", q.view(split), k.view(split)) / (d // self.heads) ** 0.5 + bias
        value = (self.answer(x)[:, :, None] + note).view(n, t, r, r, self.heads, d // self.heads)
        mixed = (score.softmax(3)[..., None] * value).sum(3).reshape(n, t, r, d)
        return h + self.out(mixed).transpose(1, 2)


def neighbours(spots, sides):
    """[N, T, R, R, 6] from field positions [N, R, T, 2] (NaN when unknown) and sides [N, R] of +1 or -1."""
    x = spots.transpose(1, 2)
    gap = x[:, :, None] - x[:, :, :, None]
    known = torch.isfinite(gap).all(-1)
    gap = torch.nan_to_num(gap) * known[..., None]
    far = gap.norm(dim=-1)
    same = (sides[:, :, None] == sides[:, None]).float()[:, None].expand(known.shape)
    return torch.cat([gap.clamp(-6, 6) / 3, torch.stack([far.clamp(max=12) / 6, torch.exp(-far) * known, same, known.float()], -1)], -1)


class TeamShotNet(ShotNet):
    """The same eye and memory, but the six robots of a match are judged together.

    With ``board`` it also knows where the robot stands and how fast its alliance is scoring. That is for the moments when
    no camera picks the robot out, behind the hub or another robot: 13% of the balls in our test matches left then."""

    def __init__(self, width=24, dim=128, board=False):
        super().__init__(width, dim)
        self.early, self.late = Mix(dim), Mix(dim)
        self.board = nn.Linear(5, dim) if board else None
        if board:  # starts as if there were no scoreboard
            nn.init.zeros_(self.board.weight)
            nn.init.zeros_(self.board.bias)

    def follow(self, z, seen, spots, sides, scored=None):
        """z [N, R, T, 3, dim], seen [N, R, T, 3], spots [N, R, T, 2], sides [N, R] -> log rates [N, R, T, 2].

        ``scored`` [N, R, T] balls going in per tick for the robot's alliance, NaN where the score is unknown."""
        n, r, t = seen.shape[:3]
        near = neighbours(spots, sides).to(z.dtype)
        z = z + self.place(torch.tensor([0, 1, 1], device=z.device))
        weight = self.gate(z).squeeze(-1).float().masked_fill(seen == 0, -1e4).softmax(-1) * (seen.sum(-1, keepdim=True) > 0)
        now = self.early((z * weight[..., None].to(z.dtype)).sum(3), near)
        flags = torch.stack([seen[..., 0], seen[..., 1:].amax(-1)], -1).to(z.dtype)
        if self.board is not None:
            scored = torch.full(seen.shape[:3], torch.nan, device=z.device) if scored is None else scored
            placed, known = torch.isfinite(spots).all(-1), torch.isfinite(scored)
            x, y = torch.nan_to_num(spots).unbind(-1)
            wall = torch.where(sides[:, :, None] > 0, LENGTH - x, x)  # metres from the own wall
            facts = [torch.nan_to_num(scored), known.float(), placed * (wall / 4 - 1), placed * ((y - 4.03).abs() / 2 - 1), placed.float()]
            now = now + self.board(torch.stack(facts, -1).to(z.dtype))
        past = self.time(torch.cat([now, flags], -1).reshape(n * r, t, -1).transpose(1, 2))
        past = self.late(past.transpose(1, 2).reshape(n, r, t, -1), near)
        return self.out(torch.cat([now, past], -1).reshape(n * r, t, -1).transpose(1, 2)).transpose(1, 2).reshape(n, r, t, 2)

    def forward(self, pictures, where, seen, spots, sides):
        z = self.look(pictures)
        full = z.new_zeros(*seen.shape, z.shape[-1])
        full[where] = z
        return self.follow(full, seen, spots, sides)


def load(path=WEIGHTS, device=None):
    device = device or best_device()
    saved = torch.load(path, map_location=device, weights_only=True)
    team, board = (any(k.startswith(n) for k in saved["model"]) for n in ("early.", "board."))
    net = TeamShotNet(board=board) if team else ShotNet()
    net.load_state_dict(saved["model"])
    return net.to(device).eval()


def flow(score, most=25):
    """[ticks] balls going in per tick, from an alliance's score at every tick. The score is read about once a second, so
    each gain is spread over the second before it. A jump of more than ``most`` is a climb or a corrected misread."""
    score = np.maximum.accumulate(np.asarray(score, float))
    gain, out = np.diff(score, prepend=score[:1]), np.zeros(len(score), np.float32)
    for i in np.flatnonzero((gain > 0) & (gain <= most)):
        a = max(0, i - 9)
        out[a:i + 1] += gain[i] / (i + 1 - a)
    return out


@torch.inference_mode()
def look(net, tiles, batch=1024):
    """[N, 128] features for a list of 96 x 192 pictures."""
    if not tiles:
        return np.zeros((0, 128), np.float32)
    x, device = np.stack([stack(t) for t in tiles]), next(net.parameters()).device
    return np.concatenate([net.look(torch.from_numpy(x[i:i + batch]).to(device).float() / 255).float().cpu().numpy()
                           for i in range(0, len(x), batch)])


@torch.inference_mode()
def rates(net, features, count, spots=None, sides=None, scored=None):
    """{team: [count, 2]} balls per tick to the own hub and elsewhere. NaN where the network cannot tell: where no camera
    saw the robot, or for one with a ``board`` where its place is unknown too.

    ``features`` is {team: [(tick, view, vector)]} with views 0 main, 1 and 2 corners. A TeamShotNet also needs
    ``spots`` {team: [count, 2] field positions} and ``sides`` {team: +1 or -1}, and may use ``scored`` {team: [count]},
    the balls its alliance scores per tick (see ``flow``).
    """
    teams, device = list(features), next(net.parameters()).device
    z, seen = torch.zeros(len(teams), count, net.VIEWS, 128), torch.zeros(len(teams), count, net.VIEWS)
    for i, team in enumerate(teams):
        if rows := features[team]:
            t, v = torch.tensor([r[0] for r in rows]), torch.tensor([r[1] for r in rows])
            z[i, t, v] = torch.from_numpy(np.stack([r[2] for r in rows]))
            seen[i, t, v] = 1.0
    z, seen = z.to(device), seen.to(device)
    if isinstance(net, TeamShotNet):
        where = torch.from_numpy(np.stack([spots[t] for t in teams])).float().to(device)
        side = torch.tensor([sides[t] for t in teams], dtype=torch.float32, device=device)
        board = None if scored is None else torch.from_numpy(np.stack([scored[t] for t in teams])).float().to(device)[None]
        rate = net.follow(z[None], seen[None], where[None], side[None], board)[0]
    else:
        rate = net.follow(z, seen)
    rate = rate.exp().float().cpu().numpy()
    blind = seen.amax(-1).cpu().numpy() == 0
    if getattr(net, "board", None) is not None:
        blind &= np.stack([np.isnan(spots[t]).any(1) for t in teams])
    rate[blind] = np.nan
    return dict(zip(teams, rate, strict=True))
