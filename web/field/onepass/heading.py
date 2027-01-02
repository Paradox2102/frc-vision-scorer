"""How is each robot's bumper box turned? One small network, one look per camera, one smooth answer along the solved path.

The network sees a picture of fixed scale around the bumper. Its answer is an angle relative to the line of sight, counter-clockwise
from above. Added to the direction of that line it becomes an angle on the field, so cameras can vote together. A robot is never
assumed to face the way it drives.

Nothing here knows the front of a robot. A square box looks the same after a quarter turn, so every angle only counts up to 90 degrees.
"""

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from web.device import best_device

WEIGHTS = Path(__file__).resolve().parents[3] / "models/onepass/box.pt"
BINS, W, H = 120, 120, 84
SIDE, STEP = BINS // 4, 360 / BINS  # different angles of a box, and the degrees between two of them
SCALE, AT, Z = 64.0, (60.0, 58.0), 0.12  # pixels per metre, where the bumper centre lands, its height above the floor
MIN_PPM = 32.0  # below this a robot is too small to read


class Block(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(),
                                  nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        self.skip = nn.Identity() if a == b and stride == 1 else nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        return nn.functional.silu(self.body(x) + self.skip(x))


class HeadingNet(nn.Module):
    """About 3 M parameters. ``tilt`` is the camera's downward angle in radians. Of the 120 answers only the sums over quarter turns are
    trained (``scripts/onepass/train_box.py``): which of the four sides gets most of it means nothing."""

    def __init__(self, width=32):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(3, w, 3, 2, 1, bias=False), nn.BatchNorm2d(w), nn.SiLU())
        self.body = nn.Sequential(Block(w, w), Block(w, 2 * w, 2), Block(2 * w, 2 * w), Block(2 * w, 4 * w, 2), Block(4 * w, 4 * w),
                                  Block(4 * w, 6 * w, 2))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(6 * w * 6 * 8 + 1, 192), nn.SiLU(), nn.Linear(192, BINS))

    def forward(self, x, tilt):
        z = self.body(self.stem(x))
        return self.head[2:](torch.cat([self.head[1](z.flatten(1)), tilt[:, None]], 1))


def load(path=WEIGHTS, device=None):
    device = device or best_device()
    saved = torch.load(path, map_location=device, weights_only=True)
    net = HeadingNet()
    net.load_state_dict(saved.get("model", saved))
    return net.to(device).eval()


def aim(cam, pos):
    """(2 x 3 crop transform, camera's downward angle, direction of the line of sight), or None when out of view."""
    x, y = float(pos[0]), float(pos[1])
    cx, cy, cz = (-cv2.Rodrigues(cam.rvec)[0].T @ np.ravel(cam.tvec)).tolist()
    dx, dy = x - cx, y - cy
    far = math.hypot(dx, dy)
    if far < 0.3:
        return None
    side = (-dy / far / 2, dx / far / 2)
    (u, v), a, b = (cam.field_to_image(p) for p in ((x, y, Z), (x + side[0], y + side[1], Z), (x - side[0], y - side[1], Z)))
    ppm = math.hypot(a[0] - b[0], a[1] - b[1])
    w, h = cam.image_size
    if ppm < MIN_PPM or not (-20 < u < w + 20 and -20 < v < h + 20):
        return None
    k = SCALE / ppm
    return np.float32([[k, 0, AT[0] - k * u], [0, k, AT[1] - k * v]]), math.atan2(cz - Z, far), math.atan2(dy, dx)


def cut(panel, how):
    return cv2.warpAffine(panel, how[0], (W, H), flags=cv2.INTER_AREA, borderValue=(114, 114, 114))


@torch.inference_mode()
def look(net, tiles, tilts, batch=2048):
    """[N, 30] log probabilities of the box angles 0, 3, .. 87 degrees relative to the line of sight."""
    out, device = [], next(net.parameters()).device
    for i in range(0, len(tiles), batch):
        x = torch.from_numpy(np.stack(tiles[i:i + batch])).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1
        logp = net(x, torch.tensor(tilts[i:i + batch], dtype=torch.float32, device=device)).float().log_softmax(1)
        out.append(torch.logsumexp(logp.view(-1, 4, SIDE), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, SIDE), np.float32)


def turned(logp, bearing):
    """The same evidence on the field: bin k is a box turned 3k degrees, counter-clockwise from +x."""
    shift = math.degrees(bearing) / STEP
    low = math.floor(shift)
    part = shift - low
    return (1 - part) * np.roll(logp, low) + part * np.roll(logp, low + 1)


def turning(slow=7.0, fast=28.0, rare=0.004):
    """How far a robot turns in a tenth of a second: mostly little, sometimes a lot, and almost never anything."""
    away = (np.arange(SIDE) * STEP)[:, None] + 90 * np.arange(-3, 4)  # turning by 80 degrees looks like turning back by 10
    k = (0.8 * np.exp(-0.5 * (away / slow) ** 2) / slow + 0.2 * np.exp(-0.5 * (away / fast) ** 2) / fast).sum(1)
    return (1 - rare) * k / k.sum() + rare / SIDE


def follow(looks, count, trust=0.45, reach=12):
    """How one robot's box is turned through a match.

    ``looks`` is [(tick, evidence on the field)]. Returns (angle in radians, -pi/4 to pi/4, and certainty: 0 knows nothing, 1 is sure),
    both [count], with NaN more than ``reach`` ticks from any look. ``trust`` softens the evidence: pictures a tenth of a second apart are alike.
    """
    seen, has = np.zeros((count, SIDE)), np.zeros(count, bool)
    for t, e in looks:
        seen[t] += trust * np.maximum(e - e.max(), -5.0)  # no single picture may rule a direction out
        has[t] = True
    angle, sure = np.full(count, np.nan), np.zeros(count)
    if not has.any():
        return angle, sure
    like = np.exp(seen - seen.max(1, keepdims=True))
    step = np.fft.rfft(turning())

    def sweep(rows):
        out, now = np.zeros((count, SIDE)), np.full(SIDE, 1 / SIDE)
        for t in rows:
            now = np.maximum(np.fft.irfft(np.fft.rfft(now) * step, SIDE), 1e-12)
            out[t] = now
            now = now * like[t]
            now /= now.sum()
        return out

    ahead, back = sweep(range(count)), sweep(range(count - 1, -1, -1))
    p = ahead * back * like
    p /= p.sum(1, keepdims=True)
    best, aside = p.argmax(1), np.arange(-5, 6)
    near = np.take_along_axis(p, (best[:, None] + aside) % SIDE, 1)
    angle = (np.deg2rad((best + (near * aside).sum(1) / near.sum(1)) * STEP) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    chance = len(aside) / SIDE  # what a blind guess would collect
    sure = np.clip((near.sum(1) - chance) / (1 - chance), 0, 1)
    marks = np.flatnonzero(has)
    gap = np.abs(np.arange(count)[:, None] - marks[np.clip(np.searchsorted(marks, np.arange(count))[:, None] + [-1, 0], 0, len(marks) - 1)]).min(1)
    angle[gap > reach], sure[gap > reach] = np.nan, 0
    return angle, sure
