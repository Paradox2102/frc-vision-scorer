"""Train the small network that reads how a robot's bumper box is turned from one picture.

    python -m scripts.onepass.train_box REAL OUT.pt [--sim SIM] [--epochs 30]

REAL is the unpacked public robot-angle-2026 set. SIM has the same format (pictures.csv.gz and pictures/): close-ups cut from the
simulated matches at frcscout.app/data, where the box is known exactly. Angles are relative to the line from the camera to the robot, so the
network works for any camera. A box looks the same after a quarter turn: nothing here learns which side is the front.

Needs a card with 16 GB and takes about five minutes on an RTX 4090. The pictures live on the card, and so do the changes made to them.
"""

import argparse
import csv
import gzip
import json
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from web.field.onepass.heading import BINS, SIDE, H, HeadingNet, W

DEV = "cuda"
BATCH, EXTRA = 512, 170  # real pictures a step, simulated ones on top


def load(folder):
    """(pictures, angle, camera's downward angle) of a set."""
    with gzip.open(folder / "pictures.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    place = {r["file"]: i for i, r in enumerate(rows)}
    out, got = np.zeros((len(rows), H, W, 3), np.uint8), 0

    def files():
        for path in sorted(folder.glob("pictures_*.tar")):
            with tarfile.open(path) as t:
                for m in t:
                    if m.isfile():
                        yield m.name.removeprefix("pictures/"), t.extractfile(m).read()
        if (folder / "pictures").is_dir():
            yield from ((name, (folder / "pictures" / name).read_bytes()) for name in place)

    for name, data in files():
        if name in place:
            out[place[name]] = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            got += 1
    if got != len(rows):
        raise SystemExit(f"{folder}: {got} of {len(rows)} pictures found")
    numbers = lambda key, other=0: torch.tensor([float(r[key] or other) for r in rows], device=DEV)
    return torch.from_numpy(out).to(DEV), numbers("angle"), torch.deg2rad(numbers("camera_down_angle", 25))


def shake(x, angle):
    """Every picture a little different each time: mirrored, turned, moved, smeared, partly hidden, brighter or darker."""
    n, u = len(x), lambda a, b, shape=(): torch.empty((len(x), *shape), device=DEV).uniform_(a, b)
    x = x.permute(0, 3, 1, 2).float() / 127.5 - 1
    flip = u(0, 1) < 0.5  # a mirror image turns the other way
    a, k = torch.deg2rad(u(-3, 3)), 1 / u(0.88, 1.12)
    c, s, m = torch.cos(a) * k, torch.sin(a) * k, torch.where(flip, -1.0, 1.0)
    way = torch.stack([torch.stack([m * c, -s * H / W * m, u(-12, 12) / W], 1), torch.stack([s * W / H, c, u(-10, 10) / H], 1)], 1)
    grey = 114 / 127.5 - 1
    x = torch.nn.functional.grid_sample(x - grey, torch.nn.functional.affine_grid(way, x.shape, align_corners=False), align_corners=False) + grey
    width = torch.randint(1, 4, (n,), device=DEV) * (u(0, 1) < 0.3)  # smear of 3, 5 or 7 pixels
    for w in (1, 2, 3):
        j = (width == w).nonzero()[:, 0]
        x[j] = torch.nn.functional.avg_pool2d(x[j], (1, 2 * w + 1), 1, (0, w), count_include_pad=False)
    hide, bw, bh = u(0, 1) < 0.3, u(10, 45), u(8, 35)
    bx, by = u(0, 1) * (W - bw), u(0, 1) * (H - bh)
    gx, gy = torch.arange(W, device=DEV)[None, None], torch.arange(H, device=DEV)[None, :, None]
    box = (gx >= bx[:, None, None]) & (gx < (bx + bw)[:, None, None]) & (gy >= by[:, None, None]) & (gy < (by + bh)[:, None, None])
    x = torch.where((box & hide[:, None, None])[:, None], u(-1, 1, (1, 1, 1)), x)
    x = (x + 1) * u(0.65, 1.35, (1, 1, 1)) + u(-0.157, 0.157, (1, 1, 1)) - 1
    return x.clamp(-1, 1), torch.where(flip, -angle, angle)


def loss_fn(logits, angle):
    """The four sides' beliefs added up should be a narrow hill around the angle."""
    folded = torch.logsumexp(logits.log_softmax(1).view(-1, 4, SIDE), 1)
    aside = (torch.arange(SIDE, device=logits.device)[None] * 90 / SIDE - angle[:, None] + 45) % 90 - 45
    return -(torch.softmax(-0.5 * (aside / 5) ** 2, 1) * folded).sum(1).mean()


def deal(data, count, seed):
    """Endless batches: every picture once before any comes twice."""
    rng, order = torch.Generator(DEV).manual_seed(seed), torch.empty(0, dtype=torch.long, device=DEV)
    while True:
        if len(order) < count:
            order = torch.randperm(len(data[0]), device=DEV, generator=rng)
        yield [part[order[:count]] for part in data]
        order = order[count:]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("real", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sim", type=Path)
    p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args()
    torch.manual_seed(2102)
    torch.backends.cudnn.benchmark = True
    sets = [(load(a.real), BATCH), *([(load(a.sim), EXTRA)] if a.sim else [])]
    steps, hands = a.epochs * (len(sets[0][0][0]) // BATCH), [deal(data, count, 2102 + k) for k, (data, count) in enumerate(sets)]
    print({"real": len(sets[0][0][0]), "simulated": len(sets[1][0][0]) if a.sim else 0, "steps": steps}, flush=True)
    net = HeadingNet().to(DEV, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    net.train()
    start, total = time.time(), 0.0
    for step in range(1, steps + 1):
        x, angle, tilt = (torch.cat(part) for part in zip(*(next(h) for h in hands), strict=True))
        x, angle = shake(x, angle)
        with torch.autocast(DEV, torch.bfloat16):
            logits = net(x.contiguous(memory_format=torch.channels_last), tilt)
        loss = loss_fn(logits.float(), angle)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        plan.step()
        total += loss.detach()
        if step % (steps // 10) == 0:
            print(json.dumps({"step": step, "loss": round(float(total) / (steps // 10), 4), "s": round(time.time() - start)}), flush=True)
            total = 0.0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "bins": BINS, "size": [W, H], "sides": "only their sum is trained"}, a.out)


if __name__ == "__main__":
    main()
