"""Train the shot network on every camera: how many balls does this robot send, tenth of a second by tenth?

    python -m scripts.onepass.train_shots PACK OUT.pt [--steps 14000] [--main-only]

PACK comes from shots_pack. Real matches teach the look of real footage, simulated ones teach what no recording can: what
a robot does while the main camera cannot see it. Parts of the main view are blacked out so the corners have to help.
"""

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from web.field.onepass.shots import SIZE, ShotNet, stack

CLIP = 48  # tenths of a second
SIM_TEST = ("sim_2026arc_qm47", "sim_2026joh_qm29", "sim_2026mil_qm40")  # reserved for validation since D1


class Match:
    def __init__(self, file):
        d = np.load(file)
        self.key, self.simulated = file.stem, bool(d["simulated"])
        self.hub, self.other, self.trust = d["hub"], d["other"], d["trust"]
        self.ends, self.bytes = d["ends"], np.memmap(file.with_suffix(".bin"), np.uint8, "r")
        self.ticks = self.hub.shape[1]
        self.at = np.full((6, self.ticks, 3), -1, np.int32)
        keep = d["tick"] < self.ticks
        self.at[d["slot"][keep], d["tick"][keep], d["view"][keep]] = np.flatnonzero(keep)

    def tile(self, n):
        return stack(cv2.imdecode(np.asarray(self.bytes[self.ends[n]:self.ends[n + 1]]), cv2.IMREAD_COLOR))


class Clips(torch.utils.data.Dataset):
    def __init__(self, matches, length, main_only=False, sim_share=0.35):
        self.matches, self.length, self.main_only, self.sim_share = matches, length, main_only, sim_share
        self.pools = {}
        for sim in (False, True):
            hot, blind, robots = [], [], []
            for m, d in enumerate(matches):
                if d.simulated != sim:
                    continue
                for s in range(6):
                    if (d.at[s] >= 0).any():
                        robots.append((m, s))
                    fired = np.flatnonzero(d.hub[s])
                    hot += [(m, s, t) for t in fired if (d.at[s, t] >= 0).any()]
                    blind += [(m, s, t) for t in fired if d.at[s, t, 0] < 0 and (d.at[s, t, 1:] >= 0).any()]
            self.pools[sim] = hot, blind, robots

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        sim = bool(self.pools[True][0]) and random.random() < self.sim_share
        hot, blind, robots = self.pools[sim]
        dice = random.random()
        if dice < 0.2 and blind and not self.main_only:
            m, s, t = random.choice(blind)
        elif dice < 0.6:
            m, s, t = random.choice(hot)
        else:
            m, s = random.choice(robots)
            t = random.randrange(self.matches[m].ticks)
        d = self.matches[m]
        start = t - random.randrange(CLIP)
        ticks = np.arange(start, start + CLIP)
        ok = (ticks >= 0) & (ticks < d.ticks)
        at = np.full((CLIP, 3), -1, np.int32)
        at[ok] = d.at[s, ticks[ok]]
        y, use = np.zeros((CLIP, 2), np.float32), np.zeros(CLIP, np.float32)
        y[ok, 0], y[ok, 1], use[ok] = d.hub[s, ticks[ok]], d.other[s, ticks[ok]], d.trust[s, ticks[ok]]
        if self.main_only:
            at[:, 1:] = -1
        elif random.random() < 0.35 and (at[:, 1:] >= 0).any():
            a = random.randrange(CLIP)  # lose the main camera for a while
            at[a:a + random.randrange(8, CLIP), 0] = -1
        elif random.random() < 0.15:
            at[:, 1:] = -1
        at[np.random.random(at.shape) < 0.03] = -1
        use *= (at >= 0).any(1) | (y.sum(1) == 0)  # nobody can learn a shot no camera shows
        flip, light = random.random() < 0.5, random.uniform(0.7, 1.3)
        where = at >= 0
        x = np.zeros((int(where.sum()), 4, SIZE, SIZE), np.uint8)
        for j, n in enumerate(at[where]):
            tile = d.tile(n)
            if flip:
                tile = tile[:, :, ::-1]
            tile = tile.astype(np.float32)
            tile[:3] *= light
            x[j] = np.clip(tile, 0, 255)
        return x, where, y, use


def collate(rows):
    x, where, y, use = zip(*rows, strict=True)
    return tuple(torch.from_numpy(v) for v in (np.concatenate(x), np.stack(where), np.stack(y), np.stack(use)))


def smooth(y):
    """A launch frame is known to about a tenth of a second. Spread each ball a little."""
    k = torch.tensor([0.25, 0.5, 0.25], device=y.device).view(1, 1, 3)
    n, t, c = y.shape
    return torch.nn.functional.conv1d(y.transpose(1, 2).reshape(n * c, 1, t), k, padding=1).view(n, c, t).transpose(1, 2)


@torch.no_grad()
def whole(net, d, views=(0, 1, 2)):
    """[6, T] hub balls per tick for one packed match, from the given cameras only."""
    net.eval()
    at = d.at.copy()
    at[:, :, [v for v in range(3) if v not in views]] = -1
    need = at[at >= 0]
    z = torch.zeros(len(d.ends) - 1, 128, device="cuda")
    for i in range(0, len(need), 1024):
        part = need[i:i + 1024]
        z[part] = net.look(torch.from_numpy(np.stack([d.tile(n) for n in part])).cuda().float() / 255).float()
    where = torch.from_numpy(at >= 0).cuda()
    full = torch.zeros(*at.shape, 128, device="cuda")
    full[where] = z[torch.from_numpy(at[at >= 0]).long().cuda()]
    rate = net.follow(full, where.float())[..., 0].exp().float().cpu().numpy()
    rate[~(at >= 0).any(2)] = 0
    return rate


def tally(pred, true):
    tp, fp, fn = (pred & true).sum(), (pred & ~true).sum(), (~pred & true).sum()
    return {"f1": round(float(2 * tp / max(1, 2 * tp + fp + fn)), 3), "recall": round(float(tp / max(1, tp + fn)), 3), "seconds": int(tp + fn)}


def check(net, matches, views=(0, 1, 2), cut=0.5):
    """Robot-seconds with a hub shot. ``hidden``: the main camera saw the robot in at most 3 of the 10 tenths."""
    pred, true, dark, keep, error, total = [], [], [], [], [], []
    for d in matches:
        rate, n = whole(net, d, views), d.ticks // 10

        def second(x, n=n):
            return x[:, :10 * n].reshape(6, n, 10)

        pred.append(second(rate).sum(2) > cut)
        true.append(second(d.hub).sum(2) > 0)
        dark.append((second(d.at[:, :, 0] >= 0)).sum(2) <= 3)
        keep.append(second(d.trust).all(2) | (second(d.hub).sum(2) > 0))
        error += list(abs(rate.sum(1) - d.hub.sum(1)))
        total += list(d.hub.sum(1))
    p, t, h, k = (np.concatenate([v.ravel() for v in x]) for x in (pred, true, dark, keep))
    return {"all": tally(p[k], t[k]), "hidden": tally(p[k & h], t[k & h]), "balls_off": round(float(np.mean(error)), 1),
            "balls": round(float(np.mean(total)), 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=14000)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--check-every", type=int, default=3500)
    p.add_argument("--main-only", action="store_true")
    p.add_argument("--no-sim", action="store_true")
    a = p.parse_args()
    torch.manual_seed(2102)
    random.seed(2102)
    files = sorted(a.pack.glob("*.npz"))
    real, sim = [f for f in files if not f.stem.startswith("sim_")], [f for f in files if f.stem.startswith("sim_")]
    random.shuffle(real)
    held = {"real": [Match(f) for f in real[:11]], "sim": [Match(f) for f in sim if f.stem in SIM_TEST]}
    train = [Match(f) for f in real[11:]] + ([] if a.no_sim else [Match(f) for f in sim if f.stem not in SIM_TEST])
    data = Clips(train, a.steps * a.batch, a.main_only, 0.0 if a.no_sim else 0.35)
    print(json.dumps({"train_real": len(real) - 11, "train_sim": sum(d.simulated for d in train),
                      "held": {k: [d.key for d in v] for k, v in held.items()},
                      "shots_hidden_from_main": {("sim" if k else "real"): len(v[1]) for k, v in data.pools.items()}}), flush=True)
    loader = torch.utils.data.DataLoader(data, a.batch, num_workers=a.workers, pin_memory=True, collate_fn=collate, prefetch_factor=3,
                                         worker_init_fn=lambda i: (random.seed(torch.initial_seed() % 2**31),
                                                                   np.random.seed(torch.initial_seed() % 2**31), cv2.setNumThreads(1)))
    net = ShotNet().cuda()
    opt = torch.optim.AdamW(net.parameters(), 1.5e-3, weight_decay=0.03)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=a.steps, pct_start=0.1)
    start, total = time.time(), 0.0
    for step, (x, where, y, use) in enumerate(loader, 1):
        net.train()
        x, where, y, use = (v.cuda(non_blocking=True) for v in (x, where, y, use))
        with torch.autocast("cuda", torch.bfloat16):
            log_rate = net(x.float() / 255, where, where.float())
        loss = nn.functional.poisson_nll_loss(log_rate.float(), smooth(y), log_input=True, reduction="none")
        loss = (loss * use[..., None]).sum() / (2 * use.sum().clamp(min=1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        plan.step()
        total += loss.item()
        if step % 500 == 0:
            print(json.dumps({"step": step, "loss": round(total / 500, 4), "s": round(time.time() - start)}), flush=True)
            total = 0.0
        if step % a.check_every == 0 or step == a.steps:
            report = {k: check(net, v, (0,) if a.main_only else (0, 1, 2)) for k, v in held.items()}
            if not a.main_only:
                report |= {k + "_main_camera_only": check(net, v, (0,)) for k, v in held.items()}
            print(json.dumps({"step": step, **report}), flush=True)
            torch.save({"model": net.state_dict(), "report": report, "held": [d.key for v in held.values() for d in v]}, a.out)
            if step == a.steps:
                break


if __name__ == "__main__":
    main()
