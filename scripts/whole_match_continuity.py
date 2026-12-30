"""Offline, two-sided identity recovery using only continuously measured bodies."""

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
from scripts import whole_match as wm
from scripts import whole_match_batch as batch
from scripts.hindsight_panel_archive import load_camera
from scripts.whole_match_bumpers import associate
from scripts.whole_match_correlation import match as match_template
from scripts.whole_match_digits import permitted
from scripts.whole_match_guided import consensus, localize
from scripts.whole_match_local_bumper import edge_owner, exact, pixel_owner
from scripts.whole_match_projection import reconcile
from scripts.whole_match_rail import iou, load
from scripts.whole_match_reconstruct import table
from scripts.whole_match_six_step import contested
from web.field.hindsight.weighted import links
from web.field.hindsight.whole_match import observations


def boxes(trace):
    return [
        (s["frame"], j, tuple(map(round, d["main_box"])))
        for s in trace
        for j, d in enumerate(s["fused"])
        if d.get("has_main_box")
        and d.get("main_box")
        and d["color"] in ("red", "blue")
        and min(
            d["main_box"][2] - d["main_box"][0], d["main_box"][3] - d["main_box"][1]
        )
        >= 30
    ]


def extract(root, cfg, out):
    out.mkdir()
    for e in batch.read(Path(cfg["plan"])):
        start = time.monotonic()
        _, _, video, _, _, p, trace, _, stamp = load(root, cfg, e)
        m = e["match"]
        u, v, w, ht = p["views"]["main"]
        tasks = defaultdict(list)
        items = boxes(trace)
        for k, (f, j, box) in enumerate(items):
            tasks[f].append((k, box))
        path = out / (m + ".npy")
        patches = np.lib.format.open_memmap(
            path, mode="w+", dtype="uint8", shape=(len(items), 64, 64, 3)
        )
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        try:
            for f in range(max(tasks, default=-1) + 1):
                if not cap.grab():
                    raise ValueError("Short video")
                if f not in tasks:
                    continue
                ok, im = cap.retrieve()
                if not ok or int(cap.get(1)) != f + 1:
                    raise ValueError("Off grid")
                for k, (x, y, r, b) in tasks[f]:
                    if not (0 <= x < r <= w and 0 <= y < b <= ht):
                        raise ValueError("Bad body")
                    patches[k] = cv2.resize(
                        im[v + y : v + b, u + x : u + r],
                        (64, 64),
                        interpolation=cv2.INTER_AREA,
                    )
        finally:
            cap.release()
        patches.flush()
        h.save(
            out / (m + ".json"),
            {
                "stamp": stamp,
                "version": 1,
                "items": items,
                "hash": h.file_hash(path),
                "seconds": time.monotonic() - start,
            },
        )
        print(m, len(items), time.monotonic() - start, flush=True)


def anchors(root, m, meta, trace, p, roster, v, u, fps, nodes, offsets):
    cam = load_camera(
        m.split("_")[0],
        "main",
        meta["summary"]["calibration_version"],
        p["views"]["main"],
        uploads=u,
    )
    reads = [
        x
        for x in p["reads"]
        + batch.read(root / "complementary/verified" / m / "localized.json")
        if x["view"] == "main"
    ]
    for mode in ["scans", "border", "contrast"]:
        for z in batch.read(root / "local-bumper/run" / mode / (m + ".json"))["rows"]:
            q = exact(z, roster)
            if q and q["confidence"] >= 0.50:
                reads.append(q)
    projected = wm.project(m, meta, dict(p, reads=reads), roster, v, u, fps)
    guided = defaultdict(list)
    for folder in ("guided/scans", "barrier/expanded"):
        for z in batch.read(root / folder / (m + ".json"))["rows"]:
            guided[z["frame"]].append(z)
    claims = defaultdict(set)
    owners = defaultdict(set)
    votes = defaultdict(dict)
    for i, step in enumerate(trace):
        f = step["frame"]
        ds = step["fused"]
        ns = nodes[offsets[i] : offsets[i + 1]]

        def record(t, j, prob, ok, i=i, f=f, ds=ds):
            k = offsets[i] + j
            claims[k].add(t)
            owners[i, t].add(k)
            if (
                ok
                and prob >= 0.95
                and ds[j]["color"] == roster[t]
                and prob > votes[t].get(i, {}).get("p", 0)
            ):
                votes[t][i] = {"frame": f, "p": prob, "node": k, "origin": j}

        for r in projected.get(f, []):
            x = reads[r["ref"]]
            if not r["exact"] or x["text"] != r["team"] or x["p"] < 0.80:
                continue
            j = pixel_owner(ds, x["box"], x["color"])
            if j is None:
                continue
            old = associate(r, ns, None, x["box"])
            ok = (
                x["confidence"] >= 0.5
                and x.get("origin", j) == j
                and (old == j or old is None and edge_owner(r, x, ds, ns) == j)
            )
            record(r["team"], j, x["p"], ok)
        for z in guided[f]:
            for q in z["variants"]:
                if q["text"] in roster and q["p"] >= 0.80:
                    record(q["text"], z["origin"], q["p"], False)
            x = consensus(z, roster)
            if (
                x
                and x.get("support", [f]) == [f]
                and localize(x, ds, ns, cam)
                and (
                    "extent" not in x or localize(dict(x, box=x["extent"]), ds, ns, cam)
                )
            ):
                record(x["team"], x["origin"], x["p"], True)
    return votes, claims, owners


def similarity(a, b):
    # Central body only, allowing for detector jitter and hiding the lower rail.
    core = a[10:43, 13:51]
    if core.std() < 10:
        return -1.0
    return float(cv2.minMaxLoc(match_template(b[3:50, 6:58], core))[1])


def assess(path, seconds):
    first = path[0]
    stable = all(
        dist(first.xy, x.xy) <= 0.45 and iou(first.box, x.box) >= 0.55 for x in path
    )
    if seconds > (8 if stable else 1.25):
        return "duration"
    for a, b in itertools.pairwise(path):
        if iou(a.box, b.box) < 0.48 or dist(a.xy, b.xy) > 0.55:
            return "jump"
        if similarity(a.patch, b.patch) < 0.55:
            return "appearance change"
    for x in path:
        if min(similarity(a.patch, x.patch) for a in (first, path[-1])) < 0.42:
            return "anchor mismatch"
    return "stable" if stable else "short"


def check(
    t, left, right, after, frames, grid, base, claims, owners, conflicts, fps, roster
):
    i, a = left
    j, b = right
    k = a["node"]
    path = []
    for g in range(i, j + 1):
        if g > i and grid[g] - grid[g - 1] != 6:
            return "grid break", []
        if k is None:
            return "broken link", []
        if g == j and k != b["node"]:
            return "different body", []
        x = frames.get(k)
        if not x or x.frame != grid[g] or x.color != roster[t]:
            return "missing body or color", []
        if not permitted(base, t, x.frame):
            return "participation", []
        if claims[k] - {t} or owners[g, t] - {k} or g in conflicts.get(t, set()):
            return "contested read", []
        if x.crowded:
            return "crossing", []
        for row in base["frames"][g]["robots"]:
            same = row["source"] == x.source or dist(row["field_pos"], x.xy) <= 0.45
            if (
                row["team_number"] == t
                and (
                    dist(row["field_pos"], x.xy) > 0.45
                    or (row["source"] or "").startswith("fused/")
                    and row["source"] != x.source
                )
            ) or (row["team_number"] != t and same):
                return "ownership", []
        path.append(x)
        k = after.get(k)
    reason = assess(path, (grid[j] - grid[i]) / fps)
    return reason, path[1:-1] if reason in ("stable", "short") else []


def replay(root, cfg, e, patches, out):
    start = time.monotonic()
    meta, manifest, v, u, files, p, trace, base, stamp = load(root, cfg, e)
    m = e["match"]
    fps = manifest["fps"]
    roster = manifest["roster"]
    path = patches / (m + ".npy")
    data = batch.read(path.with_suffix(".json"))
    if (
        data["stamp"] != stamp
        or data["version"] != 1
        or data["hash"] != h.file_hash(path)
        or [(f, j, tuple(b)) for f, j, b in data["items"]] != boxes(trace)
    ):
        raise ValueError("Stale patches")
    pixels = np.load(path, mmap_mode="r", allow_pickle=False)
    patches = {
        (f, j): cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        for (f, j, _), im in zip(data["items"], pixels, strict=True)
    }
    nodes = []
    grid = []
    offsets = [0]
    frames = {}
    for s, fr, b in zip(trace, meta["frames"], base["frames"], strict=True):
        f = s["frame"]
        grid.append(f)
        assert f == fr["frame_num"] == b["frame_num"]
        ns = observations(fr, s, meta["summary"]["output_center_push"], [])
        ds = s["fused"]
        for j, n in enumerate(ns):
            if (f, j) not in patches:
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
            frames[len(nodes) + j] = SimpleNamespace(
                frame=f,
                source=n.source,
                xy=n.xy,
                box=box,
                color=ds[j]["color"],
                patch=patches[f, j],
                crowded=crowded,
            )
        nodes.extend(ns)
        offsets.append(len(nodes))
    native = wm.project(m, meta, batch.read(files["reads"]), roster, v, u, fps)
    conflicts = contested(meta, trace, native, roster)
    votes, claims, owners = anchors(
        root, m, meta, trace, p, roster, v, u, fps, nodes, offsets
    )
    _, after = links(
        nodes,
        offsets,
        np.array(grid) / fps,
        np.searchsorted([b for _, b in base["summary"]["processing_ranges"]], grid),
    )
    prior = table(base)
    logs = []
    groups = []
    for t, points in votes.items():
        seq = sorted(points.items())
        for l, r in itertools.pairwise(seq):
            missing = [f for f in grid[l[0] + 1 : r[0]] if (f, t) not in prior]
            if not missing:
                continue
            reason, body = check(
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
            logs.append(
                {
                    "team": t,
                    "start": l[1]["frame"],
                    "end": r[1]["frame"],
                    "missing": len(missing),
                    "reason": reason,
                }
            )
            if reason not in ("stable", "short"):
                continue
            groups.append(
                {
                    (x.frame, t): {
                        "team_number": t,
                        "alliance": roster[t],
                        "source": x.source,
                        "state": "visible",
                        "field_pos": list(x.xy),
                        "slot": f"continuity/{t}/{l[0]}",
                        "recovery": True,
                        "direct": False,
                        "continuity_reads": [l[1], r[1]],
                        "mode": reason,
                    }
                    for x in body
                    if x.frame in missing
                }
            )

    for arm, modes in [
        ("control", ()),
        ("stable", ("stable",)),
        ("both", ("stable", "short")),
    ]:
        active = [d for d in groups if next(iter(d.values()))["mode"] in modes]
        while True:
            adds = {k: x for d in active for k, x in d.items()}
            result = reconcile(base, adds, fps)
            tab = table(result)
            if adds.keys() <= tab.keys():
                break
            active = [d for d in active if d.keys() <= tab.keys()]
        assert prior.items() <= tab.items()
        if arm == "both":
            for log in logs:
                if log["reason"] in modes and not any(
                    t == log["team"] and log["start"] < f < log["end"] for f, t in adds
                ):
                    log["reason"] = "reconciliation"
            h.save(out / (m + ".json"), logs)
        result["continuity"] = result["projection"]
        result["projection"] = base["projection"]
        changes = [dict(x, frame=f) for (f, t), x in sorted(adds.items())]
        h.save(out / arm / m / "paths.json", result)
        h.save(out / arm / m / "changes.json", changes)
        print(
            m,
            arm,
            len(tab),
            Counter(x["team_number"] for x in changes),
            round(time.monotonic() - start, 2),
            flush=True,
        )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=h.private)
    parser.add_argument("out", type=h.private)
    parser.add_argument("--patches", type=h.private)
    a = parser.parse_args()
    root = a.baseline.parent
    cfg = batch.read(a.baseline)
    if cfg["name"] != "barrier-v1" or any(
        h.file_hash(Path(k)) != v for k, v in cfg["artifacts"].items()
    ):
        raise ValueError("Reference changed")
    cv2.setNumThreads(1)
    a.out.mkdir()
    if not a.patches:
        extract(root, cfg, a.out / "patches")
    for e in batch.read(Path(cfg["plan"])):
        replay(root, cfg, e, a.patches or a.out / "patches", a.out)


if __name__ == "__main__":
    main()
