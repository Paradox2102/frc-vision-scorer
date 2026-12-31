"""Teach the shot network to keep counting while no camera can pick a robot out.

    python -m scripts.onepass.shots_scored features PACK NET.pt OUT_DIR
    python -m scripts.onepass.shots_scored train PACK SITE SIMS MADE.npz FEATURES NET.pt OUT.pt      (MADE from shots_board)

Where a camera sees the robot, the network already agrees with the labels (99% of the balls). Where none does it used to
count nothing, and 13% of the labelled balls in the held-out matches left then. Labels cannot teach those moments: they
only exist where somebody fired. So robots the cameras did see are blacked out for as long as real gaps last, and the
network has to say what they did from before and after, their place, their partners and the balls their alliance scores.

Tried and dropped: making the totals agree with the official ball counts. It smears shots over time or overshoots by 18%.
"""

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.onepass.train_shots import Match
from web.field.onepass import shots


@torch.inference_mode()
def features(pack, start, out):
    """The eye's answer for every stored picture, once, as half precision."""
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    net, begin, total = shots.load(start), time.time(), 0
    with ThreadPoolExecutor(8) as pool:
        for i, file in enumerate(sorted(pack.glob("*.npz")), 1):
            target = out / f"{file.stem}.npy"
            if target.exists():
                continue
            d = Match(file)
            n, z = len(d.ends) - 1, []
            for a in range(0, n, 2048):
                x = np.stack(list(pool.map(d.tile, range(a, min(n, a + 2048)))))
                z.append(net.look(torch.from_numpy(x).cuda().float() / 255).half().cpu().numpy())
            np.save(target, np.concatenate(z) if z else np.zeros((0, 128), np.float16))
            total += n
            if i % 20 == 0:
                print(i, total, f"{time.time() - begin:.0f} s", flush=True)
    print("done", total, "pictures", f"{time.time() - begin:.0f} s", flush=True)


LAG = 10  # tenths of a second from leaving a robot to showing on the scoreboard
SIDES = np.array([1, 1, 1, -1, -1, -1], np.float32)


def total(x, width):
    """Running sum over ``width`` ticks, centred."""
    return np.apply_along_axis(np.convolve, -1, x, np.ones(width), "same")


class Whole:
    """One match in memory: the eye's answers, labels, positions and, for real matches, the balls scored."""

    def __init__(self, file, folder, site, sims, made):
        from scripts.onepass.train_team_shots import stand

        d = Match(file)
        self.key, self.simulated, self.ticks = d.key, d.simulated, d.ticks
        self.at, self.hub, self.other = d.at, d.hub.astype(np.float32), d.other.astype(np.float32)
        self.z = np.concatenate([np.load(folder / f"{d.key}.npy"), np.zeros((1, 128), np.float16)])  # last row: not seen
        self.stand, self.trust = stand(site, sims, d), np.stack([d.trust, d.trust], -1).astype(np.float32)
        self.scored = np.full((2, d.ticks), np.nan, np.float32)
        self.made = None
        self.seen = (d.at >= 0).any(2)
        if not d.simulated:  # labels in unseen moments exist only where somebody fired, which would teach "hidden means firing"
            self.trust *= self.seen[..., None]
        if d.simulated and f"{d.key}/raw" in made:
            self.scored = made[f"{d.key}/raw"]
        elif f"{d.key}/raw" in made:
            self.scored, self.made = made[f"{d.key}/raw"], made[f"{d.key}/made"]
            early = np.pad(self.made, ((0, 0), (0, LAG)))[:, LAG:]
            for j in range(2):  # balls went in and nobody is labelled: "nobody fired" is not to be believed there
                rows = slice(3 * j, 3 * j + 3)
                got, said = total(early[j], 50), total(self.hub[rows].sum(0), 50)
                doubt = got - said > np.maximum(3, 0.2 * got)
                near = total(self.hub[rows], 7) > 0
                self.trust[rows, :, 0] *= np.where(doubt & ~near, 0.05, 1.0)


def gaps(matches):
    """Lengths in ticks of the moments real robots went unseen between two sightings."""
    out = []
    for d in matches:
        for row in d.seen:
            edge = np.flatnonzero(np.diff(row.astype(np.int8)))
            out += [b - a for a, b in zip(edge, edge[1:], strict=False) if not row[a + 1]]
    return np.array(out)


def hide(at, spots, start, stop):
    """Black one robot out in every camera. Its place becomes a straight line between the last and next sighting."""
    at[start:stop] = -1
    a, b = max(0, start - 1), min(len(spots) - 1, stop)
    share = np.linspace(0, 1, stop - start + 2, dtype=np.float32)[1:-1, None]
    ends = np.where(np.isnan(spots[a]), spots[b], spots[a]), np.where(np.isnan(spots[b]), spots[a], spots[b])
    spots[start:stop] = ends[0] + share * (ends[1] - ends[0])


def batch(matches, rng, length, *, drop=True, holes=None, hot=0.0):
    """Stretches of whole matches as tensors. ``holes``: lengths of blackouts to train with. ``hot``: how often to start
    near a shot instead of anywhere."""
    n = len(matches)
    at, z = np.full((n, 6, length, 3), -1, np.int64), np.zeros((n, 6, length, 3, 128), np.float16)
    y, use = np.zeros((n, 6, length, 2), np.float32), np.zeros((n, 6, length, 2), np.float32)
    spots, scored = np.full((n, 6, length, 2), np.nan, np.float32), np.full((n, 6, length), np.nan, np.float32)
    for i, d in enumerate(matches):
        last = max(0, d.ticks - length)
        a = int(rng.integers(0, last + 1))
        if hot and rng.random() < hot and len(fired := np.flatnonzero(d.hub.any(0))):
            a = int(np.clip(rng.choice(fired) - rng.integers(length), 0, last))
        b = min(d.ticks, a + length)
        m = b - a
        at[i, :, :m] = d.at[:, a:b]
        y[i, :, :m, 0], y[i, :, :m, 1], use[i, :, :m] = d.hub[:, a:b], d.other[:, a:b], d.trust[:, a:b]
        spots[i, :, :m] = d.stand[:, a:b]
        if drop:
            for r in range(6):
                if rng.random() < 0.3 and (at[i, r, :, 1:] >= 0).any():
                    c = int(rng.integers(length))
                    at[i, r, c:c + int(rng.integers(8, 60)), 0] = -1
            at[i][rng.random(at[i].shape) < 0.03] = -1
        if holes is not None:
            for r in range(6):
                for _ in range(rng.poisson(length / 250)):
                    c = int(rng.integers(m))
                    hide(at[i, r], spots[i, r], c, min(m, c + int(rng.choice(holes))))
        z[i] = d.z[at[i]]
        if not drop or rng.random() > 0.15:  # sometimes the scoreboard cannot be read
            scored[i, :, :m] = np.repeat(d.scored[:, a:b], 3, 0)
    if drop:
        spots += rng.normal(0, 0.15, spots.shape).astype(np.float32)
        spots[rng.random(spots.shape[:-1]) < 0.03] = np.nan
    return tuple(torch.from_numpy(v).cuda(non_blocking=True) for v in (z, at >= 0, y, use, spots, scored))


@torch.inference_mode()
def predict(net, d, board=True):
    """[6, ticks] hub balls per tick for a whole match."""
    net.eval()
    z, seen, _, _, spots, scored = batch([d], np.random.default_rng(0), d.ticks, drop=False)
    rate = net.follow(z.float(), seen.float(), spots, torch.from_numpy(SIDES)[None].cuda(), scored if board and net.board is not None else None)
    rate = rate[0, ..., 0].exp().float().cpu().numpy()
    rate[~d.seen & (np.isnan(d.stand).any(2) | (net.board is None))] = 0
    return rate


@torch.inference_mode()
def blackout(net, matches, holes, board=True, share=0.12):
    """The only fair test of hidden shooters: hide robots a camera did see, and compare with what they really did."""
    net.eval()
    hit = false = lost = said = got = 0
    robots = []
    for n, d in enumerate(matches):
        rng = np.random.default_rng(2102 + n)
        at, spots, dark = d.at.copy(), d.stand.copy(), np.zeros((6, d.ticks), bool)
        for r in range(6):
            while dark[r].mean() < share:
                c, w = int(rng.integers(5, d.ticks - 5)), int(np.clip(rng.choice(holes), 3, 80))
                e = min(d.ticks - 1, c + w)
                if d.seen[r, c:e].mean() > 0.9 or rng.random() < 0.01:
                    hide(at[r], spots[r], c, e)
                    dark[r, c:e] = True
        c = object.__new__(Whole)
        c.__dict__.update({**d.__dict__, "at": at, "stand": spots, "seen": (at >= 0).any(2)})
        rate = predict(net, c, board)
        m = dark & d.seen & (d.trust[..., 0] >= 0.99)
        for r in range(6):
            edge = np.flatnonzero(np.diff(np.r_[0, m[r].astype(np.int8), 0]))
            for a, b in zip(edge[::2], edge[1::2], strict=True):
                for s in range(a, b, 10):
                    p, q = rate[r, s:min(b, s + 10)].sum(), d.hub[r, s:min(b, s + 10)].sum()
                    hit, false, lost = hit + (p > 0.5 and q > 0), false + (p > 0.5 and q == 0), lost + (p <= 0.5 and q > 0)
            robots.append((rate[r][m[r]].sum(), d.hub[r][m[r]].sum()))
        said, got = said + d.hub[m].sum(), got + rate[m].sum()
    r = np.array(robots)
    return {"f1": round(float(2 * hit / max(1, 2 * hit + false + lost)), 3), "true_shots": int(said), "model": int(got), "false_seconds": int(false), "missed_seconds": int(lost),
            "miss_per_robot": round(float(np.abs(r[:, 0] - r[:, 1]).mean()), 2), "miss_if_zero": round(float(r[:, 1].mean()), 2)}


def report(net, matches, board=True):
    """How the counts compare with labels, with balls scored and, in simulation, with the truth."""
    out, speed, sides, robots, tp, fp, fn, parts = {}, [], [], [], 0, 0, 0, np.zeros((2, 5))
    for d in matches:
        rate = predict(net, d, board)
        a, b = total(d.hub, 10), total(rate, 10)
        speed.append((a.ravel(), b.ravel()))
        n = d.ticks // 10
        p, t, k = (v[:, :10 * n].reshape(6, n, 10) for v in (rate, d.hub, d.trust[..., 0]))
        p, t, k = p.sum(2) > 0.5, t.sum(2) > 0, (k.min(2) >= 1) | (t.sum(2) > 0)
        tp, fp, fn = tp + (p & t & k).sum(), fp + (p & ~t & k).sum(), fn + (~p & t & k).sum()
        dark = d.seen[:, :10 * n].reshape(6, n, 10).mean(2) < 0.3
        for i, m in enumerate((~dark, dark)):
            parts[i] += [(p & t & k & m).sum(), (p & ~t & k & m).sum(), (~p & t & k & m).sum(), d.hub[d.seen != i].sum(), rate[d.seen != i].sum()]
        robots += [(rate[r].sum(), d.hub[r].sum()) for r in range(6)]
        if d.made is not None:
            sides += [(rate[3 * j:3 * j + 3].sum(), d.made[j].sum(), d.hub[3 * j:3 * j + 3].sum()) for j in range(2)]
    a, b = (np.concatenate(v) for v in zip(*speed, strict=True))
    out["f1"] = round(float(2 * tp / max(1, 2 * tp + fp + fn)), 3)
    for name, (hit, false, lost, said, got) in zip(("seen", "hidden"), parts, strict=True):
        out[name] = {"f1": round(float(2 * hit / max(1, 2 * hit + false + lost)), 3), "false_seconds": int(false), "labelled": int(said), "model": int(got)}
    out["model_at_label_speed"] = {f"{lo}-{hi}": [round(float(a[m].mean()), 1), round(float(b[m].mean()), 1)]
                                   for lo, hi in ((3, 6), (6, 10), (10, 15), (15, 99)) if (m := (a >= lo) & (a < hi)).any()}
    r = np.array(robots)
    out["per_robot"] = {"typical_miss": round(float(np.median(np.abs(r[:, 0] - r[:, 1]))), 1), "mean_miss": round(float(np.abs(r[:, 0] - r[:, 1]).mean()), 1),
                        "total": round(float(r[:, 0].sum() / r[:, 1].sum()), 3)}
    if sides:
        s = np.array(sides)
        out["shots_per_ball_scored"] = {"low": round(float(np.percentile(s[:, 0] / s[:, 1], 10)), 2), "middle": round(float(np.median(s[:, 0] / s[:, 1])), 2),
                                        "impossible": f"{int((s[:, 0] < s[:, 1]).sum())} of {len(s)}", "labels_impossible": f"{int((s[:, 2] < s[:, 1]).sum())} of {len(s)}",
                                        "follows_scored": round(float(np.corrcoef(s[:, 0], s[:, 1])[0, 1]), 3)}
    return out


def train(a):
    from scripts.onepass.train_shots import SIM_TEST, smooth

    torch.manual_seed(2102)
    rng = np.random.default_rng(2102)
    saved, made = torch.load(a.net, weights_only=True), np.load(a.made)
    made = {k: made[k] for k in made.files}
    everything = [Whole(f, a.features, a.site, a.sims, made) for f in sorted(a.pack.glob("*.npz"))]
    held = {"real": [d for d in everything if d.key in saved["held"] and not d.simulated], "sim": [d for d in everything if d.key in SIM_TEST]}
    learn = [d for d in everything if d.key not in saved["held"]]
    real, sim = [d for d in learn if not d.simulated], [d for d in learn if d.simulated]
    holes = gaps(real)
    print(len(real), "real and", len(sim), "simulated matches to learn from,", {k: len(v) for k, v in held.items()}, "held out", flush=True)

    def judge(net):
        return {k: {**report(net, v), "blackout": blackout(net, v, holes)} for k, v in held.items()}

    net = shots.TeamShotNet(board=True).cuda()
    net.load_state_dict(saved["model"], strict=False)
    for q in net.eye.parameters():
        q.requires_grad_(False)
    moving, sides = [q for q in net.parameters() if q.requires_grad], torch.from_numpy(SIDES).cuda()
    opt = torch.optim.AdamW(moving, lr=5e-4, weight_decay=0.03)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=a.steps, pct_start=0.1)
    begin, spent = time.time(), 0.0
    for step in range(1, a.steps + 1):
        net.train()
        net.eye.eval()
        pick = [real[i] for i in rng.integers(0, len(real), 9)] + [sim[i] for i in rng.integers(0, len(sim), 3)]
        z, seen, y, use, spots, scored = batch(pick, rng, 300, holes=holes, hot=0.6)
        with torch.autocast("cuda", torch.bfloat16):
            log_rate = net.follow(z.float(), seen.float(), spots, sides.expand(len(pick), 6), scored).float()
        loss = torch.nn.functional.poisson_nll_loss(log_rate, smooth(y.flatten(0, 1)).view_as(y), log_input=True, reduction="none")
        loss = (loss * use).sum() / use.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(moving, 1)
        opt.step()
        plan.step()
        spent += loss.item()
        if step % 1000 == 0:
            print(json.dumps({"step": step, "loss": round(spent / 1000, 4), "s": round(time.time() - begin)}), flush=True)
            spent = 0.0
    result = judge(net)
    print(json.dumps(result, indent=1), flush=True)
    torch.save({"model": net.state_dict(), "report": result, "held": saved["held"]}, a.out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    f = sub.add_parser("features")
    for n in ("pack", "net", "out"):
        f.add_argument(n, type=Path)
    f = sub.add_parser("train")
    for n in ("pack", "site", "sims", "made", "features", "net", "out"):
        f.add_argument(n, type=Path)
    f.add_argument("--steps", type=int, default=4000)
    a = p.parse_args()
    if a.what == "features":
        features(a.pack, a.net, a.out)
    else:
        train(a)


if __name__ == "__main__":
    main()
