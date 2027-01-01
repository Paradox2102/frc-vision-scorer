"""Teach the referee step whether an arm is up, and test it on events it never saw.

    python -m scripts.onepass.train_referees SET OUT.pt [--test-only]

SET holds labels.npy (-1 not known, 0 no arm up, 1 foul signal, 2 swing of a count), features.npy (referee_net.features of every picture)
and rows.json, one row per clip of one person: {ev, match, start, x, h, n, official}. In a test round all clips of some events are left out.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

GROUPS = [("2026cabl",), ("2025caph", "2025casd"), ("2026cur", "2026txdri"), ("2026cascmp",), None]  # None: all others


class Data:
    def __init__(self, folder):
        self.rows = json.loads((folder / "rows.json").read_text())
        self.y, self.f = np.load(folder / "labels.npy"), np.load(folder / "features.npy", mmap_mode="r")
        n = [r["n"] for r in self.rows]
        self.at = np.cumsum([0, *n])
        self.ev, self.use = np.repeat([r["ev"] for r in self.rows], n), np.repeat([r.get("official", True) for r in self.rows], n)

    def features(self, i):
        return torch.tensor(np.asarray(self.f[i], np.float32)).cuda()


def line(d, i, rng, decay=0.03):
    """Logistic regression on the labelled pictures in ``i``, both answers with equal weight."""
    ones, zeros = i[d.y[i] > 0], i[d.y[i] == 0]
    k = np.sort(np.r_[ones, rng.choice(zeros, min(25000, len(zeros)), replace=False)])
    x, t = d.features(k), torch.tensor(d.y[k] > 0, dtype=torch.float32, device="cuda")
    mean, spread, w = x.mean(0), x.std(0) + 1e-3, torch.where(t > 0, 0.5 / t.sum(), 0.5 / (1 - t).sum())
    x, turn, shift = (x - mean) / spread, torch.zeros(x.shape[1], device="cuda", requires_grad=True), torch.zeros(1, device="cuda", requires_grad=True)
    best = torch.optim.LBFGS([turn, shift], max_iter=200, line_search_fn="strong_wolfe")

    def go():
        best.zero_grad()
        loss = (w * nn.functional.binary_cross_entropy_with_logits(x @ turn + shift, t, reduction="none")).sum() + decay * (turn ** 2).sum()
        loss.backward()
        return loss

    best.step(go)
    return {"mean": mean, "spread": spread, "turn": turn.detach(), "shift": shift.detach()}


def answers(d, fit, i):
    return np.concatenate([((d.features(i[a:a + 20000]) - fit["mean"]) / fit["spread"] @ fit["turn"] + fit["shift"]).cpu().numpy() for a in range(0, len(i), 20000)])


def held_out(d):
    """[all pictures] the answer of a fit that never saw the picture's event, NaN for people who are no officials."""
    named, said = {e for g in GROUPS if g for e in g}, np.full(len(d.y), np.nan, np.float32)
    for group in GROUPS:
        out = np.isin(d.ev, group) if group else ~np.isin(d.ev, list(named))
        said[out & d.use] = answers(d, line(d, np.flatnonzero(~out & d.use), np.random.default_rng(0)), np.flatnonzero(out & d.use))
    return said


def report(d, said):
    """What the rule in ``referees`` makes of every labelled clip."""
    from collections import Counter

    from web.field.onepass import referees

    table = Counter()
    for c, r in enumerate(d.rows):
        v, s = d.y[d.at[c]:d.at[c + 1]], said[d.at[c]:d.at[c + 1]]
        kinds = {e["kind"] for e in referees.read(np.arange(len(v)) / 3, s)} if not np.isnan(s[0]) else None
        if kinds is not None:
            truth = "count" if (v == 2).any() else "signal" if (v == 1).any() else "nothing" if (v == 0).all() else "not labelled"
            table[truth, "count" if "count" in kinds else "signal" if kinds else "nothing"] += 1
    for truth in ("signal", "count", "nothing", "not labelled"):
        print(f"{truth:13} called", ", ".join(f"{k} {table[truth, k]}" for k in ("signal", "count", "nothing")), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--test-only", action="store_true")
    a = p.parse_args()
    d = Data(a.data)
    said = held_out(d)
    report(d, said)
    if not a.test_only:
        fit = line(d, np.flatnonzero(d.use), np.random.default_rng(0))
        torch.save({k: v.cpu() for k, v in fit.items()}, a.out)
        print("saved", a.out, round(a.out.stat().st_size / 1e3), "kB")


if __name__ == "__main__":
    main()
