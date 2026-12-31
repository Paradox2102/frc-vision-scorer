"""Teach the shot network to judge all six robots of a match together, starting from the single-robot one.

    python -m scripts.onepass.train_team_shots PACK SITE SIMS START.pt OUT.pt [--steps 7000]

Most real false alarms are a neighbour's balls. The new layers start at zero, so the first step equals START.
SITE holds the public exports and SIMS the simulated packs, both only for where the robots stand.
"""

import argparse
import json
import random
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from scripts.onepass.shots_pack import SLOTS
from scripts.onepass.train_shots import CLIP, SIM_TEST, Match, smooth, tally
from web.field.onepass.shots import SIZE, TeamShotNet

SIDES = np.array([1, 1, 1, -1, -1, -1], np.float32)


def stand(site, sims, d):
    """[6, ticks, 2] field positions, NaN where unknown."""
    out = np.full((6, d.ticks, 2), np.nan, np.float32)
    if d.simulated:
        key = d.key.removeprefix("sim_")
        with zipfile.ZipFile(next(sims.glob(f"sim_{key}_training_*.zip"))) as z:
            robots = json.loads(z.read(z.namelist()[0].split("/")[0] + "/positions_truth.json"))["robots"]
        rows, first = [robots[s] for s in SLOTS], 1
    else:
        event = d.key.split("_")[0]
        with zipfile.ZipFile(site / f"{event}.zip") as z:
            tracks = json.loads(z.read(f"{event}/{d.key}/frames.json"))["tracks"]
        rows, first = [tracks[s] for s in SLOTS], 0
    for i, r in enumerate(rows):
        for t in range(d.ticks):
            f = first + 3 * t
            if f < len(r["x"]) and r["x"][f] is not None and r["y"][f] is not None:
                out[i, t] = r["x"][f], r["y"][f]
    return out


class Scenes(torch.utils.data.Dataset):
    """Clips of a whole match, often at moments when a robot fires beside one that does not."""

    def __init__(self, matches, length, sim_share=0.35):
        self.matches, self.length, self.sim_share, self.pools = matches, length, sim_share, {}
        for sim in (False, True):
            hot, crowd, chosen = [], [], []
            for m, d in enumerate(matches):
                if d.simulated != sim:
                    continue
                chosen.append(m)
                fire = d.hub > 0
                gap = np.linalg.norm(d.stand[:, None] - d.stand[None], axis=-1)
                quiet = np.stack([fire[:, max(0, t - 3):t + 4].any(1) for t in range(d.ticks)], 1) == 0
                beside = (fire[:, None] & quiet[None] & (np.nan_to_num(gap, nan=99) < 3)).any((0, 1))
                hot += [(m, t) for t in np.flatnonzero(fire.any(0))]
                crowd += [(m, t) for t in np.flatnonzero(beside)]
            self.pools[sim] = hot, crowd, chosen

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        hot, crowd, chosen = self.pools[random.random() < self.sim_share]
        dice = random.random()
        if dice < 0.45 and crowd:
            m, t = random.choice(crowd)
        elif dice < 0.75:
            m, t = random.choice(hot)
        else:
            m = random.choice(chosen)
            t = random.randrange(self.matches[m].ticks)
        d = self.matches[m]
        ticks = np.arange(CLIP) + t - random.randrange(CLIP)
        ok = (ticks >= 0) & (ticks < d.ticks)
        at = np.full((6, CLIP, 3), -1, np.int32)
        at[:, ok] = d.at[:, ticks[ok]]
        y, use = np.zeros((6, CLIP, 2), np.float32), np.zeros((6, CLIP), np.float32)
        y[:, ok, 0], y[:, ok, 1], use[:, ok] = d.hub[:, ticks[ok]], d.other[:, ticks[ok]], d.trust[:, ticks[ok]]
        spots = np.full((6, CLIP, 2), np.nan, np.float32)
        spots[:, ok] = d.stand[:, ticks[ok]]
        for i in range(6):
            if random.random() < 0.25 and (at[i, :, 1:] >= 0).any():
                a = random.randrange(CLIP)
                at[i, a:a + random.randrange(8, CLIP), 0] = -1
        at[np.random.random(at.shape) < 0.03] = -1
        use *= (at >= 0).any(2) | (y.sum(2) == 0)
        spots += np.random.normal(0, 0.15, spots.shape).astype(np.float32)  # solved paths are not perfect
        spots[np.random.random((6, CLIP)) < 0.03] = np.nan
        flip, light, where = random.random() < 0.5, random.uniform(0.7, 1.3), at >= 0
        if flip:
            spots[..., 0] *= -1  # the main camera looks across the field, so a mirrored picture mirrors its length
        x = np.zeros((int(where.sum()), 4, SIZE, SIZE), np.uint8)
        for j, n in enumerate(at[where]):
            tile = d.tile(n)
            tile = (tile[:, :, ::-1] if flip else tile).astype(np.float32)
            tile[:3] *= light
            x[j] = np.clip(tile, 0, 255)
        return x, where, y, use, spots


def collate(rows):
    x, *rest = zip(*rows, strict=True)
    return (torch.from_numpy(np.concatenate(x)), *(torch.from_numpy(np.stack(v)) for v in rest))


@torch.no_grad()
def whole(net, d):
    net.eval()
    need = d.at[d.at >= 0]
    z = torch.zeros(len(d.ends) - 1, 128, device="cuda")
    for i in range(0, len(need), 1024):
        part = need[i:i + 1024]
        z[part] = net.look(torch.from_numpy(np.stack([d.tile(n) for n in part])).cuda().float() / 255).float()
    where = torch.from_numpy(d.at >= 0).cuda()
    full = torch.zeros(*d.at.shape, 128, device="cuda")
    full[where] = z[torch.from_numpy(need).long().cuda()]
    rate = net.follow(full[None], where.float()[None], torch.from_numpy(d.stand)[None].cuda(), torch.from_numpy(SIDES)[None].cuda())
    rate = rate[0, ..., 0].exp().float().cpu().numpy()
    rate[~(d.at >= 0).any(2)] = 0
    return rate


def check(net, matches, cut=0.5):
    """Robot-seconds with a hub shot. ``beside``: the robot has a firing neighbour within 3 m."""
    rows = []
    for d in matches:
        rate, n = whole(net, d), d.ticks // 10
        pred, true, keep, dark = ((v[:, :10 * n].reshape(6, n, 10)) for v in (rate, d.hub, d.trust, d.at[:, :, 0] < 0))
        true = true.sum(2) > 0
        spot = d.stand[:, 5:10 * n:10][:, :n]
        gap = np.linalg.norm(spot[:, None] - spot[None], axis=-1)
        gap[np.arange(6), np.arange(6)] = np.nan
        beside = ((np.nan_to_num(gap, nan=99) < 3) & true[None]).any(1)
        rows.append([v.ravel() for v in (pred.sum(2) > cut, true, keep.all(2) | true, dark.sum(2) >= 7, beside)])
    p, t, k, h, b = (np.concatenate(v) for v in zip(*rows, strict=True))
    alarms = p & ~t & k
    return {"all": tally(p[k], t[k]), "hidden": tally(p[k & h], t[k & h]), "beside": tally(p[k & b], t[k & b]),
            "precision": round(float((p & t & k).sum() / max(1, (p & k).sum())), 3), "false_alarms": int(alarms.sum()), "beside_alarms": int((alarms & b).sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("pack", "site", "sims", "start", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--steps", type=int, default=7000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    torch.manual_seed(2102)
    random.seed(2102)
    files = sorted(a.pack.glob("*.npz"))
    real, sim = [f for f in files if not f.stem.startswith("sim_")], [f for f in files if f.stem.startswith("sim_")]
    random.shuffle(real)  # the same seed and order as train_shots, so the same matches stay held out
    saved = torch.load(a.start, weights_only=True)
    matches = [Match(f) for f in real + sim]
    for d in matches:
        d.stand = stand(a.site, a.sims, d)
    held = {"real": [d for d in matches[:11]], "sim": [d for d in matches if d.key in SIM_TEST]}
    assert {d.key for v in held.values() for d in v} == set(saved["held"])
    train = [d for d in matches[11:] if d.key not in SIM_TEST]
    net = TeamShotNet().cuda()
    lost = net.load_state_dict(saved["model"], strict=False)
    assert not lost.unexpected_keys and all(k.split(".")[0] in ("early", "late") for k in lost.missing_keys)
    data = Scenes(train, a.steps * a.batch)
    print(json.dumps({"crowded_moments": {("sim" if k else "real"): len(v[1]) for k, v in data.pools.items()}, "start": {k: check(net, v) for k, v in held.items()}}), flush=True)
    loader = torch.utils.data.DataLoader(data, a.batch, num_workers=a.workers, pin_memory=True, collate_fn=collate, prefetch_factor=3,
                                         worker_init_fn=lambda i: (random.seed(torch.initial_seed() % 2**31), np.random.seed(torch.initial_seed() % 2**31), cv2.setNumThreads(1)))
    new = [q for n, q in net.named_parameters() if n.split(".")[0] in ("early", "late")]
    old = [q for n, q in net.named_parameters() if n.split(".")[0] not in ("early", "late")]
    opt = torch.optim.AdamW([{"params": new, "lr": 1e-3}, {"params": old, "lr": 2e-4}], weight_decay=0.03)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [1e-3, 2e-4], total_steps=a.steps, pct_start=0.1)
    sides, start, total = torch.from_numpy(SIDES).cuda(), time.time(), 0.0
    for step, (x, where, y, use, spots) in enumerate(loader, 1):
        net.train()
        x, where, y, use, spots = (v.cuda(non_blocking=True) for v in (x, where, y, use, spots))
        with torch.autocast("cuda", torch.bfloat16):
            log_rate = net(x.float() / 255, where, where.float(), spots, sides.expand(len(y), 6))
        loss = nn.functional.poisson_nll_loss(log_rate.float(), smooth(y.flatten(0, 1)).view_as(y), log_input=True, reduction="none")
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
        if step % 3500 == 0 or step == a.steps:
            report = {k: check(net, v) for k, v in held.items()}
            print(json.dumps({"step": step, **report}), flush=True)
            torch.save({"model": net.state_dict(), "report": report, "held": [d.key for v in held.values() for d in v]}, a.out)
            if step == a.steps:
                break


if __name__ == "__main__":
    main()
