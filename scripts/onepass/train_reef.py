"""Train the reef network on straightened pictures labelled by official results (see reef_data).

    python -m scripts.onepass.train_reef DATA OUT.pt [--more ENDS] [--blockers summary.json] [--steps 9000]

ENDS holds only the fully known moments of many more matches (reef_data --ends-only). summary.json is the list of the occlusion
gallery (reef_occlusion_atlas) that says which coral hides which. With it the four situations of a hidden place, front coral
or not and back coral or not, are drawn equally often. The gallery's pictures are Hopper's and stay out.

Port Hueneme, San Diego and Hopper are never trained on. Every tenth match of the other events is held out too.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from web.field.onepass.reef_net import KINDS, ReefNet, join, look

NEVER = ("2025caph", "2025casd", "2025hop")
LEVELS = ("L2", "L3", "L4")


class Reef:
    def __init__(self, file):
        d = np.load(file)
        self.key, self.times, self.kinds, self.sides = file.stem, d["times"], [str(k) for k in d["kinds"]], [str(s) for s in d["sides"]]
        self.spots, self.facing, self.ends = d["spots"], d["facing"], d["ends"]
        self.label = {"red": d["red"], "blue": d["blue"]}
        self.bytes = np.memmap(file.with_suffix(".bin"), np.uint8, "r")
        self.at = np.full((len(self.kinds), len(self.times)), -1, np.int64)
        self.at[d["rows"][:, 0], d["rows"][:, 1]] = np.arange(len(d["rows"]))

    def picture(self, n):
        return cv2.imdecode(np.asarray(self.bytes[self.ends[n]:self.ends[n + 1]]), cv2.IMREAD_COLOR)

    def views(self, side, i):
        """{kind: view number} that show this reef at this moment."""
        return {self.kinds[v]: v for v in range(len(self.kinds)) if self.sides[v] == side and self.at[v, i] >= 0}


def blockers(path):
    """{(side, place): [places in front of it]} as the reef cameras and the main camera see it."""
    out = {}
    for a in json.loads(path.read_text()):
        def number(name):
            return LEVELS.index(name[-2:]) * 12 + "ABCDEFGHIJKL".index(name.split("_")[1][0])
        if a["has_front_blocker"]:
            out.setdefault((a["alliance"], number(a["slot"])), set()).update(number(b["slot"]) for b in a["primary_blockers"])
    return {k: sorted(v) for k, v in out.items()}


class Moments(torch.utils.data.Dataset):
    def __init__(self, matches, length, hides=None):
        self.matches, self.length, self.rng = matches, length, None
        self.hidden = {(f, b): [] for f in (0, 1) for b in (0, 1)}  # situation -> [(match, side, moment, place)]
        for m, d in enumerate(matches):
            for (side, place), front in (hides or {}).items():
                L = d.label[side]
                known = (L[:, front] >= 0).all(1) & (L[:, place] >= 0)
                for i in np.flatnonzero(known)[::3]:
                    if d.views(side, i):
                        self.hidden[int((L[i, front] == 1).any()), int(L[i, place])].append((m, side, int(i), place))
        self.full = [(m, s, i) for m, d in enumerate(matches) for s in ("red", "blue") for i in np.flatnonzero((d.label[s] >= 0).all(1) & (d.label[s] == 1).any(1)) if d.views(s, i)]
        self.low = [(m, s, i) for m, d in enumerate(matches) for s in ("red", "blue") for i in np.flatnonzero((d.label[s][:, :24] == 1).any(1)) if d.views(s, i)]

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        rng = self.rng = self.rng or np.random.default_rng(torch.initial_seed() % 2**32)
        dice, place = rng.random(), None
        if self.hidden[1, 0] and rng.random() < 0.4:
            rows = self.hidden[int(rng.integers(2)), int(rng.integers(2))]
            m, side, i, place = rows[rng.integers(len(rows))]
        elif dice < 0.2:
            m, side, i = self.full[rng.integers(len(self.full))]
        elif dice < 0.5:
            m, side, i = self.low[rng.integers(len(self.low))]
        else:
            m, side = int(rng.integers(len(self.matches))), ("red", "blue")[rng.integers(2)]
            i = int(rng.integers(len(self.matches[m].times)))
        d, out = self.matches[m], {}
        views = d.views(side, i)
        if len(views) == 2 and rng.random() < 0.35:
            views.pop(list(views)[rng.integers(2)])
        for kind, v in views.items():
            image, spots = d.picture(d.at[v, i]), d.spots[v].copy()
            h, w = image.shape[:2]
            zoom, dx, dy = rng.uniform(0.9, 1.1), rng.uniform(-14, 14), rng.uniform(-14, 14)
            M = np.float32([[zoom, 0, w / 2 * (1 - zoom) + dx], [0, zoom, h / 2 * (1 - zoom) + dy]])
            image, spots = cv2.warpAffine(image, M, (w, h)), spots * zoom + M[:, 2]
            if rng.random() < 0.5:
                image, spots[..., 0] = image[:, ::-1], w - spots[..., 0]
            spots += rng.normal(0, 2.0 if kind == "barge" else 1.2, 2)  # a camera nudged since it was solved
            image = np.clip(image.astype(np.float32) * rng.uniform(0.65, 1.35) * rng.uniform(0.92, 1.08, 3) + rng.uniform(-12, 12), 0, 255)
            if rng.random() < 0.3:  # somebody stands in front
                a, b, c = rng.integers(20, 110), int(rng.integers(w)), int(rng.integers(h))
                image[c:c + 2 * a, b:b + a] = rng.uniform(20, 235, 3)
            out[kind] = image.astype(np.uint8), spots.astype(np.float32), d.facing[v]
        weight = np.ones(36, np.float32)
        if place is not None:
            weight[place] = 6.0
        return out, d.label[side][i].astype(np.float32), weight


def collate(rows):
    """Pictures of each kind together, and which of them belong to each moment."""
    groups, views, where = {k: [] for k in KINDS}, np.full((len(rows), 2), -1, np.int64), 0
    for n, (out, *_) in enumerate(rows):
        for kind, item in out.items():
            views[n, KINDS[kind]] = len(groups[kind])
            groups[kind].append(item)
    views[:, 1] += np.where(views[:, 1] >= 0, len(groups["barge"]), 0)
    packed = {k: tuple(torch.from_numpy(np.stack(v)) for v in zip(*g, strict=True)) for k, g in groups.items() if g}
    return packed, torch.from_numpy(views), torch.from_numpy(np.stack([r[1] for r in rows])), torch.from_numpy(np.stack([r[2] for r in rows]))


def forward(net, packed, views):
    logits, trust = [], []
    for kind in KINDS:
        if kind in packed:
            x, spots, facing = (v.cuda(non_blocking=True) for v in packed[kind])
            a, b = net(x.permute(0, 3, 1, 2).float() / 255, spots, facing, torch.full((len(x),), KINDS[kind], device="cuda"))
            logits.append(a)
            trust.append(b)
    return join(torch.cat(logits), torch.cat(trust), views.cuda())


@torch.inference_mode()
def judge(net, matches, every=4):
    """Per event: share right on known places, one picture at a time and at the end of the match."""
    net.eval()
    tally, final = {}, {}
    for d in matches:
        event = d.key.split("_")[0]
        picked = np.unique(np.r_[np.arange(0, len(d.times), every), np.flatnonzero(d.times > 1.0)[:1]])
        got = {}
        for v, kind in enumerate(d.kinds):
            rows = [(i, d.at[v, i]) for i in picked if d.at[v, i] >= 0]
            a, b = look(net, [d.picture(n) for _, n in rows], d.spots[v], d.facing[v], kind)
            for (i, _), p, q in zip(rows, a, b, strict=True):
                got.setdefault((d.sides[v], i), []).append((p, q))
        for (side, i), rows in got.items():
            p, q = (np.stack(v) for v in zip(*rows, strict=True))
            q = np.exp(q - q.max(0))
            yes, truth = (p * q / q.sum(0)).sum(0) > 0, d.label[side][i]
            for name, part in (("L2-3", slice(0, 24)), ("L4", slice(24, 36))):
                t, y = truth[part], yes[part]
                row = tally.setdefault(event, {}).setdefault(name, np.zeros(4, int))
                row += [(y & (t == 1)).sum(), (t == 1).sum(), (y & (t == 0)).sum(), (t == 0).sum()]
            if d.times[i] > 1.0 and (truth >= 0).all():
                final.setdefault(event, {})[d.key, side] = int((yes == (truth == 1)).sum())
    out = {}
    for event, rows in sorted(tally.items()):
        out[event] = {n: f"found {r[0] / max(1, r[1]):.1%} of {r[1]}, false {r[2] / max(1, r[3]):.2%} of {r[3]}" for n, r in rows.items()}
        if event in final:
            f = list(final[event].values())
            out[event]["end"] = f"{sum(f)} of {36 * len(f)} places right ({sum(f) / 36 / len(f):.1%}), {len(f)} reefs"
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--more", type=Path)
    p.add_argument("--blockers", type=Path)
    p.add_argument("--steps", type=int, default=9000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=9)
    a = p.parse_args()
    torch.manual_seed(2102)
    files = sorted(a.data.glob("*.npz"))
    away = [f for f in files if f.stem.startswith(NEVER)]
    home = [f for f in files if not f.stem.startswith(NEVER)]
    held, learn = home[::10], [f for i, f in enumerate(home) if i % 10]
    train, test = [Reef(f) for f in learn], [Reef(f) for f in held + away]
    print(len(train), "matches to learn from,", len(held), "held out,", len(away), "from events never seen", flush=True)
    if a.more:
        train += [Reef(f) for f in sorted(a.more.glob("*.npz")) if not f.stem.startswith(NEVER)]
    data = Moments(train, a.steps * a.batch, blockers(a.blockers) if a.blockers else None)
    print(len(train), "matches in all, hidden places (front coral, back coral):", {k: len(v) for k, v in data.hidden.items()}, flush=True)
    loader = torch.utils.data.DataLoader(data, a.batch, num_workers=a.workers, collate_fn=collate, pin_memory=True, prefetch_factor=4, worker_init_fn=lambda i: cv2.setNumThreads(1))
    net = ReefNet().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps, pct_start=0.08)
    begin, spent = time.time(), 0.0
    for step, (packed, views, label, extra) in enumerate(loader, 1):
        net.train()
        label = label.cuda(non_blocking=True)
        with torch.autocast("cuda", torch.bfloat16):
            logit = forward(net, packed, views)
        known, full = label >= 0, label == 1
        weight = known * (1 + full * torch.where(torch.arange(36, device="cuda") < 24, 4.0, 1.0)) * extra.cuda()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), full * 0.98 + 0.01, reduction="none")
        loss = (loss * weight).sum() / weight.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        plan.step()
        spent += loss.item()
        if step % 500 == 0:
            print(json.dumps({"step": step, "loss": round(spent / 500, 4), "s": round(time.time() - begin)}), flush=True)
            spent = 0.0
        if step % 3000 == 0 or step == a.steps:
            report = judge(net, test, 4 if step == a.steps else 16)
            print(json.dumps(report, indent=1), flush=True)
            torch.save({"model": net.state_dict(), "report": report, "held": [f.stem for f in held]}, a.out)
        if step == a.steps:
            break


if __name__ == "__main__":
    main()
