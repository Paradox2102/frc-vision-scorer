"""Compare links across hidden intervals. No labels enter the cost function."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from scripts.lineup.matched import MATCHES, job, read
from web.field.gt_scoring import gt_position_at, gt_track

from . import motion, replays, vision

H = motion.HISTORY


def assignments(docs, rt, xy, visible):
    """Determine independent link targets spatially before looking at identity."""
    pos = []
    for doc in docs:
        track = gt_track(doc, rt)
        if track.alignment.get("warning"):
            raise ValueError("Invalid alignment")
        track.xy[track.states != "visible"] = np.nan
        pos.append(gt_position_at(track, rt.frame_nums, max_gap_s=0.4))
    result = np.full(visible.shape, -1)
    for t, gt in enumerate(np.stack(pos, axis=1)):
        dist = np.linalg.norm(gt[:, None] - xy[t, None], axis=-1)
        ok = (dist <= 0.65) & visible[t, None]
        a, b = linear_sum_assignment(np.where(ok, dist, 100.0))
        keep = ok[a, b]
        result[t, b[keep]] = a[keep]
    return result


def probes(visible, segments, labels, frames):
    # Each side must be a separate continuous observation. Ignore the identity
    # of the track on the other side of the blackout, including its slot index.
    runs = np.lib.stride_tricks.sliding_window_view(visible, H, axis=0).all(-1)
    runs &= (
        np.ptp(np.lib.stride_tricks.sliding_window_view(segments, H, axis=0), axis=-1)
        == 0
    )
    stride = np.median(np.diff(frames))
    for gap in (5, 10, 20):
        for i in range(H - 1, len(visible) - gap - H + 1, 10):
            j = i + gap
            if frames[j + H - 1] - frames[i - H + 1] != (gap + 2 * H - 2) * stride:
                continue
            for k in (0, 3):
                candidates = np.where(runs[j, k : k + 3])[0] + k
                if len(candidates) < 2:
                    continue
                for team in np.where(runs[i - H + 1, k : k + 3])[0] + k:
                    origin = labels[i, team]
                    good = np.where(labels[j, candidates] == origin)[0]
                    if origin < 0 or len(good) != 1:
                        continue
                    yield i, j, team, candidates, int(good[0])


def evidence(net, xy, ids, queries):
    pairs = [(i, j, t, b) for i, j, t, candidates, _ in queries for b in candidates]
    if not pairs:
        return np.empty((0, 6), np.float32)
    i, j, t, b = np.asarray(pairs).T
    h = np.arange(H)
    left = i[:, None] - h
    right = j[:, None] + h
    x = np.stack([xy[left, t[:, None]], xy[right, b[:, None]]], 1)
    dt = (j - i) / 10.0
    f = ids[left, t[:, None]].mean(1)
    g = ids[right, b[:, None]].mean(1)
    sim = (f * g).sum(1) / np.maximum(
        1e-6, np.linalg.norm(f, axis=1) * np.linalg.norm(g, axis=1)
    )
    anchor = x[:, :, 0]
    jump = anchor[:, 1] - anchor[:, 0]
    dist = np.linalg.norm(jump, axis=1)
    v = (anchor - x[:, :, -1]) / 0.5
    # Both ends extrapolate inwards for half the gap.
    residual = jump + (v[:, 1] - v[:, 0]) * dt[:, None] / 2
    with torch.inference_mode():
        _, logit, err = net(
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(dt, dtype=torch.float32),
            torch.full((len(dt),), 0.5),
        )
    return np.column_stack(
        [dist, np.linalg.norm(residual, axis=1), sim, dt, logit.numpy(), err.numpy()]
    ).astype(np.float32)


def compare(net, xy, ids, queries):
    dist, residual, sim, _, logit, _ = evidence(net, xy, ids, queries).T
    scores = {
        "nearest": -dist,
        "velocity": -residual,
        "appearance": sim,
        "motion": logit,
        "combined": logit + 4 * sim,
    }
    offset = 0
    for i, j, t, candidates, answer in queries:
        n = len(candidates)
        sl = slice(offset, offset + n)
        for name, values in scores.items():
            local = values[sl]
            wrong = local[answer] < max(local)
            ties = int(np.sum(local == max(local)))
            yield {
                "gap": j - i,
                "method": name,
                "credit": 0.0 if wrong else 1.0 / ties,
                "hard": int(np.argmin(dist[sl]) != answer),
                "choices": n,
            }
        offset += n


def summarize(key, kind, records):
    for gap in (5, 10, 20):
        for name in ("nearest", "velocity", "appearance", "motion", "combined"):
            rows = [r for r in records if r["gap"] == gap and r["method"] == name]
            if rows:
                yield {
                    "match": key,
                    "source": kind,
                    "gap_s": gap / 10,
                    "method": name,
                    "queries": len(rows),
                    "correct": round(sum(r["credit"] for r in rows), 4),
                    "nearest_wrong": sum(r["hard"] for r in rows),
                    "recovered": round(sum(r["credit"] * r["hard"] for r in rows), 4),
                }


def signature(root, archive, key):
    digest = hashlib.sha256()
    for p in [root / "models/vision.pt", archive / f"{key}-routine/whole_match.json"]:
        digest.update(p.read_bytes())
    return digest.hexdigest()


def vectors(root, archive, key):
    with np.load(root / f"vectors-{key}.npz", allow_pickle=False) as a:
        if str(a["signature"]) != signature(root, archive, key):
            raise ValueError("Stale appearance cache. Run association again.")
        return a["ids"]


def evaluate(root, archive, device):
    motion_net = motion.load(root / "models/motion.pt")
    encoder = vision.load(root / "models/vision.pt", device)
    for key in MATCHES:
        _, _, (rt, _) = job(key + "-routine", key, archive)
        docs = [
            read(p)
            for p in sorted((Path("data/eval/ground_truth") / key).glob("*.json"))
        ]
        with np.load(root / f"replays/{key}.npz", allow_pickle=False) as z:
            xy, visible, frames, segments = (
                z[k] for k in ("xy", "visible", "frames", "segments")
            )
            if not np.array_equal(frames, rt.frame_nums) or rt.fingerprint != str(
                z["fingerprint"]
            ):
                raise ValueError("Detection and replay clocks differ")
            grid = replays.arrays(read(archive / f"{key}-routine/whole_match.json"))
            for cached, actual in zip(
                (frames, z["teams"], xy, visible, segments), grid, strict=True
            ):
                np.testing.assert_array_equal(cached, actual)
            ids, pose = vision.predict(encoder, z["tiles"], z["mask"], device)
        labels = assignments(docs, rt, xy, visible)
        queries = list(probes(visible, segments, labels, frames))
        np.savez(
            root / f"vectors-{key}.npz",
            ids=ids,
            pose=pose,
            signature=signature(root, archive, key),
        )
        rows = list(compare(motion_net, xy, ids, queries))
        yield from summarize(key, "broadcast", rows)
    for p in sorted((root / "sets").glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            if str(z["split"]) != "val" or "tiles" not in z:
                continue
            visible = z["mask"]
            xy = z["state"][:, :, :2]
            labels = np.broadcast_to(np.arange(6), visible.shape)
            ids, _ = vision.predict(encoder, z["tiles"], visible, device)
        queries = list(probes(visible, labels, labels, np.arange(len(xy))))
        yield from summarize(
            p.stem, "render", list(compare(motion_net, xy, ids, queries))
        )


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    rows = list(evaluate(args.root, args.archive, args.device))
    write(args.csv, rows)
    for source in ("broadcast", "render"):
        for name in ("nearest", "velocity", "appearance", "motion", "combined"):
            group = [r for r in rows if r["source"] == source and r["method"] == name]
            print(
                source,
                name,
                *[
                    sum(r[k] for r in group)
                    for k in ("correct", "queries", "recovered", "nearest_wrong")
                ],
            )
