"""Train a small network that reads a robot's heading from one crop.

    python train_heading.py DATA OUT.pt [--epochs 30]

DATA is the unpacked public robot-angle-2026 set. The angle is relative to the line from the camera to the robot,
so it works for any camera and never assumes that a robot faces the way it drives. A label whose front is unknown
only fixes the angle up to quarter turns: those crops train the sum of the four candidate directions.
"""

import argparse
import csv
import gzip
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

BINS, W, H = 120, 120, 84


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


class Crops(torch.utils.data.Dataset):
    def __init__(self, root, rows, train):
        self.root, self.rows, self.train = root, rows, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        image = cv2.imread(str(self.root / "pictures" / r["file"]))
        angle = r["angle"]
        if self.train:
            if random.random() < 0.5:  # a mirror image turns the other way
                image, angle = image[:, ::-1], -angle
            m = cv2.getRotationMatrix2D((W / 2, H / 2), random.uniform(-3, 3), random.uniform(0.88, 1.12))
            m[:, 2] += random.uniform(-6, 6), random.uniform(-5, 5)
            image = cv2.warpAffine(np.ascontiguousarray(image), m, (W, H), borderValue=(114, 114, 114))
            if random.random() < 0.3:
                k = random.choice((3, 5, 7))
                image = cv2.blur(image, (k, 1))
            if random.random() < 0.3:
                w, h = random.randint(10, 45), random.randint(8, 35)
                x, y = random.randint(0, W - w), random.randint(0, H - h)
                image[y:y + h, x:x + w] = random.randint(0, 255)
            image = np.clip(image * random.uniform(0.65, 1.35) + random.uniform(-20, 20), 0, 255)
        x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1)
        return x, torch.tensor(math.radians(r["tilt"]), dtype=torch.float32), torch.tensor(angle, dtype=torch.float32), torch.tensor(r["front"])


def loss_fn(logits, angle, front):
    centre = torch.arange(BINS, device=logits.device) * 360 / BINS
    away = (centre[None] - angle[:, None] + 180) % 360 - 180
    soft = torch.softmax(-0.5 * (away / 5) ** 2, 1)
    logp = logits.log_softmax(1)
    exact = -(soft * logp).sum(1)
    q = BINS // 4  # the same shape, summed over quarter turns
    folded = torch.logsumexp(logp.view(-1, 4, q), 1)
    aside = (centre[None, :q] - angle[:, None] + 45) % 90 - 45
    turn = -(torch.softmax(-0.5 * (aside / 5) ** 2, 1) * folded).sum(1)
    return torch.where(front, exact + 0.5 * turn, turn).mean()


def decode(logits):
    """Circular mean around the strongest direction."""
    p = logits.softmax(1)
    centre = torch.arange(BINS, device=p.device) * 360 / BINS
    best = centre[p.argmax(1)]
    away = (centre[None] - best[:, None] + 180) % 360 - 180
    near = p * (away.abs() <= 15)
    return (best + (near * away).sum(1) / near.sum(1) + 180) % 360 - 180


@torch.no_grad()
def check(net, loader, dev):
    net.eval()
    out = []
    for x, tilt, angle, front in loader:
        got = decode(net(x.to(dev), tilt.to(dev)).float()).cpu()
        full = ((got - angle + 180) % 360 - 180).abs()
        axis = ((got - angle + 45) % 90 - 45).abs()
        out.append(torch.stack([axis, full, front.float()], 1))
    a = torch.cat(out).numpy()
    known = a[a[:, 2] > 0]
    return {"crops": len(a), "axis_median": float(np.median(a[:, 0])), "axis_within_15": float((a[:, 0] <= 15).mean()),
            "front_within_30": float((known[:, 1] <= 30).mean()), "full_median": float(np.median(known[:, 1]))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    torch.manual_seed(2102)
    random.seed(2102)
    with gzip.open(a.data / "pictures.csv.gz", "rt") as f:
        rows = [{"file": r["file"], "angle": float(r["angle"]), "front": r["front_known"] in ("1", "True"), "team": r["team"],
                 "match": r["match"], "tilt": float(r["camera_down_angle"] or 25)} for r in csv.DictReader(f)]
    # Unseen teams answer "does it know robots?", unseen matches of known teams answer "does it know this robot?"
    teams, matches = sorted({r["team"] for r in rows}), sorted({r["match"] for r in rows})
    held = set(random.sample(teams, len(teams) // 8))
    late = set(random.sample(matches, len(matches) // 10))
    train = [r for r in rows if r["team"] not in held and r["match"] not in late]
    tests = {"new_teams": [r for r in rows if r["team"] in held], "new_matches": [r for r in rows if r["team"] not in held and r["match"] in late]}
    print(len(train), "train", {k: len(v) for k, v in tests.items()}, flush=True)
    load = dict(num_workers=a.workers, pin_memory=True, persistent_workers=True)
    loader = torch.utils.data.DataLoader(Crops(a.data, train, True), a.batch, shuffle=True, drop_last=True, **load)
    checks = {k: torch.utils.data.DataLoader(Crops(a.data, v, False), 1024, num_workers=6) for k, v in tests.items()}
    dev = "cuda"
    net = HeadingNet().to(dev)
    print(sum(x.numel() for x in net.parameters()) / 1e6, "M parameters", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.epochs * len(loader), pct_start=0.1)
    start = time.time()
    for epoch in range(a.epochs):
        net.train()
        total = 0.0
        for x, tilt, angle, front in loader:
            with torch.autocast(dev, torch.bfloat16):
                logits = net(x.to(dev, non_blocking=True), tilt.to(dev))
            loss = loss_fn(logits.float(), angle.to(dev), front.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            plan.step()
            total += loss.item()
        line = {"epoch": epoch + 1, "loss": round(total / len(loader), 4), "s": round(time.time() - start)}
        if epoch % 5 == 4 or epoch + 1 == a.epochs:
            line.update({k: {m: round(v, 4) for m, v in check(net, c, dev).items()} for k, c in checks.items()})
            torch.save({"model": net.state_dict(), "bins": BINS, "size": [W, H], "held_teams": sorted(held), "report": line}, a.out)
        print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
