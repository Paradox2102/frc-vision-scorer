"""Which way does each robot face? One small network, one look per camera, one smooth answer along the solved path.

The network sees a picture of fixed scale around the bumper and answers with 120 directions of 3 degrees, relative to the
line of sight: 0 faces straight away from the camera, counter-clockwise from above. Added to the direction of that line it
becomes a field heading, so cameras can vote together. A robot is never assumed to face the way it drives.
"""

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from web.device import best_device

WEIGHTS = Path(__file__).resolve().parents[3] / "models/onepass/heading.pt"
BINS, W, H = 120, 120, 84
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
    """About 3 M parameters. ``tilt`` is the camera's downward angle in radians."""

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
    """[N, 120] log probabilities relative to the line of sight."""
    out, device = [], next(net.parameters()).device
    for i in range(0, len(tiles), batch):
        x = torch.from_numpy(np.stack(tiles[i:i + batch])).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1
        out.append(net(x, torch.tensor(tilts[i:i + batch], dtype=torch.float32, device=device)).float().log_softmax(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, BINS), np.float32)


def turned(logp, bearing):
    """The same evidence in field directions: bin k is a heading of 3k degrees, counter-clockwise from +x."""
    shift = math.degrees(bearing) / (360 / BINS)
    low = math.floor(shift)
    part = shift - low
    return (1 - part) * np.roll(logp, low) + part * np.roll(logp, low + 1)


def turning(slow=7.0, fast=28.0, rare=0.004):
    """How far a robot turns in a tenth of a second: mostly little, sometimes a lot, and almost never anything."""
    away = (np.arange(BINS) * 360 / BINS + 180) % 360 - 180
    k = 0.8 * np.exp(-0.5 * (away / slow) ** 2) / slow + 0.2 * np.exp(-0.5 * (away / fast) ** 2) / fast
    return (1 - rare) * k / k.sum() + rare / BINS


def follow(looks, count, trust=0.45, reach=12):
    """One robot's heading through a match.

    ``looks`` is [(tick, evidence in field directions)]. Returns (heading in radians, certainty 0..1), both [count], with NaN
    more than ``reach`` ticks from any look. ``trust`` softens the evidence: pictures a tenth of a second apart are alike.
    """
    seen, has = np.zeros((count, BINS)), np.zeros(count, bool)
    for t, e in looks:
        seen[t] += trust * np.maximum(e - e.max(), -5.0)  # no single picture may rule a direction out
        has[t] = True
    heading, sure = np.full(count, np.nan), np.zeros(count)
    if not has.any():
        return heading, sure
    like = np.exp(seen - seen.max(1, keepdims=True))
    step = np.fft.rfft(turning())

    def sweep(rows):
        out, now = np.zeros((count, BINS)), np.full(BINS, 1 / BINS)
        for t in rows:
            now = np.maximum(np.fft.irfft(np.fft.rfft(now) * step, BINS), 1e-12)
            out[t] = now
            now = now * like[t]
            now /= now.sum()
        return out

    ahead, back = sweep(range(count)), sweep(range(count - 1, -1, -1))
    p = ahead * back * like
    p /= p.sum(1, keepdims=True)
    centre = np.deg2rad(np.arange(BINS) * 360 / BINS)
    best = p.argmax(1)
    around = (best[:, None] + np.arange(-5, 6)) % BINS
    near = np.take_along_axis(p, around, 1)
    heading = np.angle((near * np.exp(1j * centre[around])).sum(1))
    sure = near.sum(1)
    marks = np.flatnonzero(has)
    gap = np.abs(np.arange(count)[:, None] - marks[np.clip(np.searchsorted(marks, np.arange(count))[:, None] + [-1, 0], 0, len(marks) - 1)]).min(1)
    heading[gap > reach], sure[gap > reach] = np.nan, 0
    return heading, sure
