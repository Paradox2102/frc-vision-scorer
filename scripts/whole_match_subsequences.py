"""Offline recovery on either side of an interrupted interval with separate raw anchors."""

import argparse
import itertools
import os
import time
from collections import Counter, defaultdict
from math import dist
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from scripts import hindsight as h
from scripts import whole_match_batch as batch
from scripts import whole_match_continuity as c
from scripts.whole_match_rail import iou
from scripts.whole_match_short_gap import gaps, recover, track


def graph(tr, meta, base, fps, context, repairs, images):
    """Recreate the frozen short-gap graph without renumbering raw anchors."""
    nodes, offsets, claims, patches, panel = context
    frames = {}
    flat = []
    ids = []
    bounds = [0]
    grid = []
    details = {}
    for i, s in enumerate(tr):
        f = s["frame"]
        grid.append(f)
        ds = list(s["fused"])
        ns = nodes[offsets[i] : offsets[i + 1]]
        keys = list(range(offsets[i], offsets[i + 1]))
        if i in repairs:
            d = repairs[i]
            ds.append(d)
            ns = c.observations(
                meta["frames"][i],
                dict(s, fused=ds),
                meta["summary"]["output_center_push"],
                [],
            )
            # Negative keys keep the original anchor/claim indices immutable.
            keys.append(-1 - i)
            details[f] = d
        for j, (n, key) in enumerate(zip(ns, keys, strict=True)):
            if key < 0:
                a, b, r, d = ds[j]["main_box"]
                patch = cv2.resize(
                    images[f][b:d, a:r], (64, 64), interpolation=cv2.INTER_AREA
                )
                for q in panel.get(f, []):
                    if q["exact"] and dist(q["xy"], n.xy) < 0.7:
                        claims[key].add(q["team"])
            elif (f, j) in patches:
                patch = patches[f, j]
            else:
                continue
            box = ds[j]["main_box"]
            crowded = any(
                k != j
                and (
                    dist(n.xy, q.xy) < 0.90
                    or ds[k].get("has_main_box")
                    and iou(box, ds[k]["main_box"]) > 0.12
                )
                for k, q in enumerate(ns)
            )
            frames[key] = SimpleNamespace(
                frame=f,
                source=n.source if key >= 0 else "short-gap/0",
                xy=n.xy,
                box=box,
                color=ds[j]["color"],
                patch=patch,
                crowded=crowded,
            )
        flat.extend(ns)
        ids.extend(keys)
        bounds.append(len(flat))
    _, links = c.links(
        flat,
        bounds,
        np.array(grid) / fps,
        np.searchsorted([b for _, b in base["summary"]["processing_ranges"]], grid),
    )
    after = {ids[k]: ids[v] for k, v in links.items()}
    return frames, after, grid, details


def distributed(a, b):
    # Normalize to the input scale used by the full-resolution corner matcher.
    # Use identical rounding across SIMD backends before counting corners.
    box = [8, 8, 120, 116]
    hit = track(
        [
            cv2.resize(x, (128, 128), interpolation=cv2.INTER_LINEAR_EXACT)
            for x in (a, b)
        ],
        [box, box],
    )
    return hit[1] if hit and iou(hit[0], box) >= 0.75 else 0


def extend(team, pair, stop, step, env, limit, floor, flow):
    """Validate a nearby seed pair and stop permanently at the first unsafe sample."""
    frames, after, before, grid, base, claims, owners, conflicts, fps, roster = env
    lo, hi = pair
    first, near = (lo, hi) if step == 1 else (hi, lo)
    a, b = first[1], near[1]
    args = after, frames, grid, base, claims, owners, conflicts, fps, roster
    if not 1 <= hi[0] - lo[0] <= 6 or min(a["p"], b["p"]) < floor:
        return [], "weak pair"
    reason, _ = c.check(team, lo, hi, *args)
    if reason != "stable":
        return [], "seed " + reason
    seeds = [frames[r["node"]] for r in (a, b)]
    key = b["node"]
    path = []
    for i in range(near[0] + step, stop, step):
        if abs(grid[i] - b["frame"]) > fps * limit:
            return path, "duration"
        key = (after if step == 1 else before).get(key)
        if key not in frames:
            return path, "broken link"
        end = (i, {"node": key})
        left, right = (first, end) if step == 1 else (end, first)
        reason, _ = c.check(team, left, right, *args)
        if reason != "stable":
            return path, reason
        x = frames[key]
        if any(dist(x.xy, q.xy) > 0.35 or iou(x.box, q.box) < 0.65 for q in seeds):
            return path, "displacement"
        score = min(c.similarity(q.patch, x.patch) for q in seeds)
        counts = []
        if score < 0.62:
            if not flow or score < 0.55:
                return path, "appearance"
            counts = [distributed(q.patch, x.patch) for q in seeds]
            if not all(counts):
                return path, "texture mismatch"
        path.append((x, score, counts))
    return path, "boundary"


def propose(votes, env, details, limit, floor, flow):
    frames, after, _, grid, base, claims, owners, conflicts, fps, roster = env
    prior = c.table(base)
    proposals = defaultdict(list)
    logs = []
    for t, points in votes.items():
        seq = sorted(points.items())
        for j, (l, r) in enumerate(itertools.pairwise(seq)):
            if not any((f, t) not in prior for f in grid[l[0] + 1 : r[0]]):
                continue
            why, _ = c.check(
                t,
                l,
                r,
                after,
                frames,
                grid,
                base,
                claims,
                owners,
                conflicts,
                fps,
                roster,
            )
            if why in ("stable", "short"):
                continue
            for step, idx, stop in [(1, j - 1, r[0]), (-1, j + 1, l[0])]:
                if idx < 0 or idx + 1 >= len(seq):
                    continue
                pair = seq[idx : idx + 2]
                path, reason = extend(t, pair, stop, step, env, limit, floor, flow)
                log = {
                    "team": t,
                    "start": l[1]["frame"],
                    "end": r[1]["frame"],
                    "direction": step,
                    "interval_failure": why,
                    "stop": reason,
                    "length": len(path),
                }
                logs.append(log)
                for x, score, counts in path:
                    if (x.frame, t) in prior:
                        continue
                    row = {
                        "team_number": t,
                        "alliance": roster[t],
                        "source": x.source,
                        "state": "visible",
                        "field_pos": list(x.xy),
                        "slot": f"subsequence/{t}/{idx}",
                        "recovery": True,
                        "direct": False,
                        "continuity_reads": [q for _, q in pair],
                        "direction": step,
                        "similarity": score,
                        "corner_counts": counts,
                        "interval": [log["start"], log["end"]],
                    }
                    if x.source == "short-gap/0":
                        row["gap_body"] = details[x.frame]
                    proposals[x.frame, t].append(row)
    return proposals, logs


def trim(proposals, blocked):
    """An ownership or motion veto invalidates the rest of that directional path."""
    cuts = {}
    for f, t in blocked:
        for row in proposals[f, t]:
            k = row["slot"], row["direction"]
            cuts[k] = min(cuts.get(k, float("inf")), f * row["direction"])
    kept = {}
    for (f, t), rows in proposals.items():
        valid = [
            r
            for r in rows
            if f * r["direction"] < cuts.get((r["slot"], r["direction"]), float("inf"))
        ]
        if valid:
            kept[f, t] = max(valid, key=lambda r: r["similarity"])
    return kept


def finalize(base, proposals, fps):
    blocked = {k for k, rs in proposals.items() if len({r["source"] for r in rs}) != 1}
    while True:
        adds = trim(proposals, blocked)
        result = c.reconcile(base, adds, fps)
        lost = adds.keys() - c.table(result).keys()
        if not lost:
            result["projection"]["blocked"] = [list(k) for k in sorted(blocked)]
            return result
        blocked.update(lost)


def replay(root, cfg, e, cache, out):
    start = time.monotonic()
    meta, manifest, v, u, files, p, tr, base, stamp = c.load(root, cfg, e)
    m = e["match"]
    fps = manifest["fps"]
    roster = manifest["roster"]
    path = cache / (m + ".npy")
    info = batch.read(path.with_suffix(".json"))
    if (
        info["stamp"]
        != dict(
            stamp,
            base=h.file_hash(
                Path(batch.read(Path(cfg["previous"]))["reference"]) / m / "paths.json"
            ),
        )
        or info["version"] != 1
        or info["hash"] != h.file_hash(path)
        or info["frames"]
        != sorted({tr[g]["frame"] for i, _, k, _ in gaps(tr) for g in range(i, k + 1)})
    ):
        raise ValueError("Stale images")
    images = dict(zip(info["frames"], np.load(path, mmap_mode="r"), strict=True))
    path = root / "continuity/patches" / (m + ".npy")
    items = batch.read(path.with_suffix(".json"))["items"]
    assert [(f, j, tuple(b)) for f, j, b in items] == c.boxes(tr)
    patches = {
        (f, j): cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        for (f, j, _), im in zip(items, np.load(path, mmap_mode="r"), strict=True)
    }
    cam = c.load_camera(
        m.split("_")[0],
        "main",
        meta["summary"]["calibration_version"],
        p["views"]["main"],
        uploads=u,
    )
    nodes = []
    offsets = [0]
    for s, fr, b in zip(tr, meta["frames"], base["frames"], strict=True):
        assert s["frame"] == fr["frame_num"] == b["frame_num"]
        nodes.extend(c.observations(fr, s, meta["summary"]["output_center_push"], []))
        offsets.append(len(nodes))
    native = c.wm.project(m, meta, batch.read(files["reads"]), roster, v, u, fps)
    conflicts = c.contested(meta, tr, native, roster)
    votes, claims, owners = c.anchors(
        root, m, meta, tr, p, roster, v, u, fps, nodes, offsets
    )
    panel = c.wm.project(m, meta, p, roster, v, u, fps)
    repairs, _ = recover(tr, images, cam, "both")
    context = nodes, offsets, claims, patches, panel
    frames, after, grid, details = graph(tr, meta, base, fps, context, repairs, images)
    env = (
        frames,
        after,
        {v: k for k, v in after.items()},
        grid,
        base,
        claims,
        owners,
        conflicts,
        fps,
        roster,
    )
    prior = c.table(base)
    for arm, limit, floor in [
        ("control", 0, 0.95),
        ("brief", 1.2, 0.95),
        ("strict", 5.0, 0.98),
        ("stable", 5.0, 0.95),
        ("both", 5.0, 0.95),
    ]:
        proposals, logs = (
            propose(votes, env, details, limit, floor, arm == "both")
            if limit
            else ({}, [])
        )
        result = finalize(base, proposals, fps)
        tab = c.table(result)
        assert prior.items() <= tab.items()
        result["subsequences"] = result["projection"]
        result["projection"] = base["projection"]
        changes = [
            dict(tab[f, t], frame=f) for f, t in sorted(tab.keys() - prior.keys())
        ]
        folder = out / arm / m
        h.save(folder / "paths.json", result)
        h.save(folder / "changes.json", changes)
        h.save(folder / "diagnostics.json", logs)
        print(
            m,
            arm,
            len(tab),
            Counter(x["team_number"] for x in changes),
            result["subsequences"]["rejected"],
            round(time.monotonic() - start, 2),
            flush=True,
        )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=h.private)
    parser.add_argument("out", type=h.private)
    a = parser.parse_args()
    root = a.baseline.parent
    cfg = batch.read(a.baseline)
    if cfg["name"] != "short-gap-v1" or any(
        h.file_hash(Path(k)) != v for k, v in cfg["artifacts"].items()
    ):
        raise ValueError("Reference changed")
    cv2.setNumThreads(1)
    a.out.mkdir()
    for e in batch.read(Path(cfg["plan"])):
        replay(root, cfg, e, root / "short-gap/images", a.out)


if __name__ == "__main__":
    main()
