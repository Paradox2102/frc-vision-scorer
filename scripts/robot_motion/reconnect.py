"""Learn when to choose a continuation and when to leave a track unlinked."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.lineup.matched import MATCHES, job, read

from . import association, motion, vision

H = motion.HISTORY
GAPS = (5, 10, 20)


class Linker(nn.Module):
    """Shared weights across candidates. A fourth, fixed logit means no match."""

    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def forward(self, x, valid):
        raw = self.score(x).squeeze(-1).masked_fill(~valid, -torch.inf)
        return torch.cat((raw, torch.zeros_like(raw[:, :1])), 1)


def candidates(visible, segments, frames, breaks=True):
    if len(visible) < 2 * H + min(GAPS) - 1:
        return
    continuous = np.lib.stride_tricks.sliding_window_view(visible, H, axis=0).all(-1)
    continuous &= (
        np.ptp(np.lib.stride_tricks.sliding_window_view(segments, H, axis=0), axis=-1)
        == 0
    )
    stride = np.median(np.diff(frames))
    for gap in GAPS:
        for i in range(H - 1, len(visible) - gap - H + 1, 1 if breaks else 5):
            j = i + gap
            if np.any(np.diff(frames[i - H + 1 : j + H]) != stride):
                continue
            for t in np.where(continuous[i - H + 1])[0]:
                if (
                    breaks
                    and visible[i + 1, t]
                    and segments[i + 1, t] == segments[i, t]
                ):
                    continue
                k = 3 * (t // 3)
                choices = np.where(continuous[j, k : k + 3])[0] + k
                if len(choices):
                    yield i, j, t, choices, None


def inputs(net, xy, ids, queries):
    values = association.evidence(net, xy, ids, queries)
    x = np.zeros((len(queries), 3, 6), np.float32)
    valid = np.arange(3)[None, :] < np.array([len(q[3]) for q in queries])[:, None]
    x[valid] = values
    # Bound extreme extrapolations and logits outside the training range.
    x[:, :, 4] = x[:, :, 4].clip(-10.0, 10.0)
    return x, valid


def dataset(root, device):
    rng = np.random.default_rng(3128)
    net = motion.load(root / "models/motion.pt")
    encoder = vision.load(root / "models/vision.pt", device)
    for file in sorted((root / "sets").glob("*.npz")):
        with np.load(file, allow_pickle=False) as z:
            if str(z["split"]) != "train" or "tiles" not in z:
                continue
            visible = z["mask"]
            xy = z["state"][:, :, :2].copy()
            xy += rng.normal(0, 0.085, xy.shape)
            ids, _ = vision.predict(encoder, z["tiles"], visible, device)
        seg = np.broadcast_to(np.arange(6), visible.shape)
        queries = []
        target = []
        for i, j, t, c, _ in candidates(visible, seg, np.arange(len(xy)), False):
            # Drop the correct continuation explicitly in some examples.
            keep = rng.random(len(c)) > np.where(c == t, 0.38, 0.14)
            c = c[keep]
            if len(c):
                queries.append((i, j, t, c, None))
                target.append(list(c).index(t) if t in c else 3)
        if queries:
            x, valid = inputs(net, xy, ids, queries)
            yield file.stem, x, valid, np.array(target)


def train(root, device):
    torch.manual_seed(3128)
    keys, x, valid, target = zip(*dataset(root, device))
    x, valid, target = (
        torch.from_numpy(np.concatenate(group)).to(device)
        for group in (x, valid, target)
    )
    print(
        len(keys),
        "games",
        len(target),
        "queries",
        int((target == 3).sum()),
        "absent",
        flush=True,
    )
    model = Linker().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    steps = 2000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        idx = torch.randint(len(target), (512,), device=device)
        batch = x[idx].clone()
        # Perturb visual agreement to tolerate shifts between render and broadcast.
        batch[:, :, 2] += torch.randn_like(batch[:, :, 2]) * 0.09
        scores = model(batch, valid[idx])
        loss = nn.functional.cross_entropy(scores, target[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    torch.save(
        {"linker": model.state_dict(), "matches": list(keys), "steps": steps},
        root / "models/linker.pt",
    )


def load(path):
    model = Linker()
    model.load_state_dict(
        torch.load(path, weights_only=True, map_location="cpu")["linker"]
    )
    return model.eval()


@torch.inference_mode()
def predict(model, net, xy, ids, queries):
    x, valid = inputs(net, xy, ids, queries)
    probs = model(torch.from_numpy(x), torch.from_numpy(valid)).softmax(1).numpy()
    return probs, x, valid


def evaluate(root, archive):
    model = load(root / "models/linker.pt")
    net = motion.load(root / "models/motion.pt")
    for key in MATCHES:
        _, _, (rt, _) = job(key + "-routine", key, archive)
        docs = [
            read(p)
            for p in sorted((Path("data/eval/ground_truth") / key).glob("*.json"))
        ]
        with np.load(root / f"replays/{key}.npz") as z:
            xy, visible, frames, segments = (
                z[k] for k in ("xy", "visible", "frames", "segments")
            )
            if not np.array_equal(frames, rt.frame_nums) or rt.fingerprint != str(
                z["fingerprint"]
            ):
                raise ValueError("Detection and replay clocks differ")
        ids = association.vectors(root, archive, key)
        queries = list(candidates(visible, segments, frames))
        probs, x, valid = predict(model, net, xy, ids, queries)
        # No ground-truth filter or name is used to propose a continuation.
        labels = association.assignments(docs, rt, xy, visible)
        for gap in GAPS:
            rows = []
            for n, (i, j, t, c, _) in enumerate(queries):
                if j - i != gap or labels[i, t] < 0 or np.any(labels[j, c] < 0):
                    continue
                good = np.flatnonzero(labels[j, c] == labels[i, t])
                rows.append(
                    (
                        n,
                        int(good[0]) if len(good) else 3,
                        list(c).index(t) if t in c else 3,
                    )
                )
            if not rows:
                continue
            idx, truth, named = np.array(rows).T
            p = probs[idx]
            v = valid[idx]
            features = x[idx]
            methods = {"saved_names": named, "linker": p.argmax(1)}
            # Also compare to the full solver at its number of accepted links.
            confidence = p[:, :3].max(1)
            ranked = p[:, :3].argmax(1)
            ranked[
                np.argsort(-confidence, kind="stable")[int((named != 3).sum()) :]
            ] = 3
            methods["linker_saved_count"] = ranked
            for cutoff in [0.9, 0.99]:
                methods[f"linker_{cutoff}"] = np.where(
                    p.max(1) >= cutoff, p.argmax(1), 3
                )
            # Compare at identical *number of accepted links*, without using truth.
            limit = int((methods["linker"] != 3).sum())
            for name, score in [
                ("velocity", -features[:, :, 1]),
                ("motion", features[:, :, 4]),
                ("combined", features[:, :, 4] + 4 * features[:, :, 2]),
            ]:
                score = np.where(v, score, -np.inf)
                choice = score.argmax(1)
                choice[np.argsort(-score.max(1), kind="stable")[limit:]] = 3
                methods[name + "_matched"] = choice
            for name, pick in methods.items():
                yield {
                    "match": key,
                    "gap_s": gap / 10,
                    "method": name,
                    "queries": len(idx),
                    "present": int((truth != 3).sum()),
                    "correct_link": int(((truth == pick) & (pick != 3)).sum()),
                    "wrong_link": int(((truth != pick) & (pick != 3)).sum()),
                    "false_return": int(((truth == 3) & (pick != 3)).sum()),
                    "miss": int(((truth != 3) & (pick == 3)).sum()),
                    "correct_reject": int(((truth == 3) & (pick == 3)).sum()),
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--device", default="cuda")
    a = parser.parse_args()
    if a.train:
        train(a.root, a.device)
    rows = list(evaluate(a.root, a.archive))
    association.write(a.root / "breaks.csv", rows)
    for name in dict.fromkeys(r["method"] for r in rows):
        print(
            name,
            *[
                sum(r[k] for r in rows if r["method"] == name)
                for k in list(rows[0])[3:]
            ],
        )
