"""Teach the climb panel network from official results alone.

    python -m scripts.onepass.train_hang DATA OUT.pt [--rounds 3]

After the buzzer the label is known: a robot that climbed hangs, one that did not stands. The seconds before a climb are unknown: the first
round leaves them out, later rounds use them where one change from standing to hanging explains the whole row of pictures. Without
them the network would learn which robots can climb, not which are climbing.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from web.field.onepass.hang_net import HangNet, look

NEVER = ("2025casd", "2025hop", "2025caph")


def load(folder):
    X, rows = [], []
    for f in sorted(folder.glob("*.npz")):
        z = np.load(f)
        table = json.loads(str(z["rows"]))
        for i, r in enumerate(table):
            X.append(cv2.imdecode(z["jpeg"][z["ends"][i]:z["ends"][i + 1]], 1))
            rows.append((f.stem, *r))
    return np.stack(X), rows


def change(times, logit):
    """Label per picture for a robot that climbed: 0 before one moment, 1 from it on, None close to it."""
    order = np.argsort(times)
    x = np.clip(logit[order], -4, 4)
    score = np.r_[0, np.cumsum(-x)][:-1] + np.cumsum(x[::-1])[::-1]
    k = int(np.argmax(score))
    out = np.full(len(times), -1)
    for n, i in enumerate(order):
        if abs(n - k) >= 1 or times[i] >= 0:
            out[i] = int(n >= k)
    return out


def augment(x, rng):
    n = len(x)
    if rng.random() < 0.5:
        x = x.flip(3)
    angle, scale = rng.normal(0, 0.04, n), rng.uniform(0.9, 1.12, n)
    theta = torch.tensor(np.stack([np.stack([np.cos(angle) * scale, -np.sin(angle) * scale, rng.uniform(-0.08, 0.08, n)], 1),
                                   np.stack([np.sin(angle) * scale, np.cos(angle) * scale, rng.uniform(-0.05, 0.05, n)], 1)], 1), dtype=torch.float32, device=x.device)
    x = nn.functional.grid_sample(x, nn.functional.affine_grid(theta, x.shape, align_corners=False), align_corners=False, padding_mode="border")
    gain = torch.tensor(rng.uniform(0.75, 1.3, (n, 3, 1, 1)), dtype=torch.float32, device=x.device)
    x = ((x + 0.45) * gain).clamp(0, 1) - 0.45
    if rng.random() < 0.3:
        a, b = rng.integers(0, 120), rng.integers(0, 100)
        x[:, :, a:a + 40, b:b + 40] = 0
    return x


def train(X, y, w, steps, seed):
    torch.manual_seed(seed)
    rng, net = np.random.default_rng(seed), HangNet().cuda()
    best = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(best, 3e-3, steps, pct_start=0.15)
    ones, zeros = np.flatnonzero((y == 1) & (w > 0)), np.flatnonzero((y == 0) & (w > 0))
    for _ in range(steps):
        i = np.r_[rng.choice(ones, 64), rng.choice(zeros, 64)]
        x = augment(torch.from_numpy(X[i]).cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255 - 0.45, rng) * 4
        t = torch.tensor(y[i], dtype=torch.float32, device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            loss = (nn.functional.binary_cross_entropy_with_logits(net(x).float(), t * 0.94 + 0.03, reduction="none") * torch.tensor(w[i], dtype=torch.float32, device="cuda")).mean()
        best.zero_grad(set_to_none=True)
        loss.backward()
        best.step()
        plan.step()
    return net.eval()


def report(rows, logit, keep):
    """Right answers per robot after the buzzer, on events the network never saw."""
    robots = {}
    for i in keep:
        if rows[i][1] >= 0:
            robots.setdefault((rows[i][0], rows[i][2]), []).append(i)
    out = {}
    for (match, _), ids in robots.items():
        up, said = "Cage" in rows[ids[0]][8], np.median(logit[ids]) > 0
        for name in (match.split("_")[0], rows[ids[0]][3], "all"):
            q = out.setdefault(name, [0, 0, 0, 0])
            q[0 if up else 2] += int(said == up)
            q[1 if up else 3] += 1
    return {k: f"climbed {a}/{b}, did not {c}/{d}" for k, (a, b, c, d) in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--steps", type=int, default=2500)
    a = p.parse_args()
    X, rows = load(a.data)
    learn = np.array([not r[0].startswith(NEVER) for r in rows])
    t, up, known = np.array([r[1] for r in rows]), np.array(["Cage" in r[8] for r in rows]), np.array([r[8] != "?" for r in rows])
    test = np.flatnonzero(~learn & known)
    print(len(rows), "pictures,", int(learn.sum()), "to learn from", flush=True)
    # A robot that did not climb stands all the time, but one that tried and fell was up for a while: only its end is sure at first.
    y, w = up.astype(int), (learn & known & ((t >= 0) | (~up & (t > -3)))).astype(float)
    logit = None
    for n in range(a.rounds):
        if logit is not None:
            robots = {}
            for i in np.flatnonzero(learn & known):
                robots.setdefault((rows[i][0], rows[i][2]), []).append(i)
            for ids in robots.values():
                ids = np.array(ids)
                if up[ids[0]]:
                    new = change(t[ids], logit[ids])
                    y[ids], w[ids] = np.maximum(new, 0), np.where(new < 0, 0.0, np.where(t[ids] >= 0, 1.0, 0.7))
                else:
                    y[ids], w[ids] = 0, np.where(t[ids] > -3, 1.0, np.where(logit[ids] > 1.5, 0.0, 0.7))
        net = train(X, y, w, a.steps, 2102 + n)
        logit = look(net, X)
        print("round", n + 1, "labelled", int((w > 0).sum()), report(rows, logit, test), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "size": (144, 176)}, a.out)
    np.savez(a.out.with_suffix(".npz"), logit=logit)


if __name__ == "__main__":
    main()
