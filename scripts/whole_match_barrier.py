"""Frozen-frame rail experiment. Independent single-image and registered OCR arms."""

import argparse
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from scripts import hindsight as h
from scripts import whole_match as wm
from scripts import whole_match_batch as batch
from scripts.whole_match_guided import consensus, guided_votes, localize, targets
from scripts.whole_match_rail import load
from scripts.whole_match_reconstruct import table
from web.field import window_student as ws


def extract(root, cfg, out):
    for e in sorted(
        batch.read(Path(cfg["plan"])),
        key=lambda x: (
            -len(batch.read(root / "guided/scans" / (x["match"] + ".json"))["rows"])
        ),
    ):
        start = time.monotonic()
        _meta, _, video, _, _, p, trace, base, stamp = load(root, cfg, e)
        m = e["match"]
        u, v, w, height = p["views"]["main"]
        todo = targets(trace, base, height)
        source = batch.read(root / "guided/scans" / (m + ".json"))
        boxes = {step["frame"]: step["fused"] for step in trace}
        rows = []
        jobs = defaultdict(list)
        folder = out / m
        folder.mkdir(parents=True)
        for q in source["rows"]:
            f = q["frame"]
            j = q["origin"]
            if j not in todo.get(f, []):
                continue
            box = boxes[f][j]["main_box"]
            x, y, r, b = q["box"]
            margin = max(44, b - y + 24)
            bounds = [
                max(0, x - margin),
                max(0, y - margin),
                min(w, r + margin),
                min(height, b + margin),
            ]
            rows.append(dict(q, bounds=bounds, body=box))
            for n in range(f - 2, f + 3):
                jobs[n].append((len(rows) - 1, bounds))
        cache = defaultdict(list)
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        try:
            for n in range(max(jobs, default=-1) + 1):
                if not cap.grab():
                    raise ValueError("Truncated video")
                if n not in jobs:
                    continue
                ok, img = cap.retrieve()
                if not ok or cap.get(1) != n + 1:
                    raise ValueError("Off-grid video")
                for k, (x, y, r, b) in jobs[n]:
                    cache[k].append(img[v + y : v + b, u + x : u + r].copy())
                    if len(cache[k]) == 5:
                        np.save(folder / f"{k}.npy", np.stack(cache.pop(k)))
        finally:
            cap.release()
        assert not cache
        h.save(
            folder / "index.json",
            {"stamp": stamp, "rows": rows, "seconds": time.monotonic() - start},
        )
        print(m, len(rows), time.monotonic() - start, flush=True)


def relative(row):
    l, t, _, _ = row["bounds"]
    a, b, c, d = row["box"]
    return a - l, b - t, c - l, d - t


def align(stack, box):
    """Translate nearby raw frames onto the center and reject weak or ambiguous peaks."""
    x, y, r, b = box
    ref = stack[2]
    gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    patch = gray[y:b, x:r]
    if patch.std() < 12:
        return None, []
    support = [2]
    accepted = [ref]
    for i in (0, 1, 3, 4):
        g = cv2.cvtColor(stack[i], cv2.COLOR_BGR2GRAY)
        l = max(0, x - 19)
        t = max(0, y - 10)
        match = cv2.matchTemplate(
            g[t : b + 10, l : r + 19], patch, cv2.TM_CCOEFF_NORMED
        )
        _, peak, _, (a, c) = cv2.minMaxLoc(match)
        match[max(0, c - 3) : c + 4, max(0, a - 3) : a + 4] = -1
        if peak < 0.76 or peak - match.max() < 0.055:
            continue
        dx = a + l - x
        dy = c + t - y
        if abs(dx) > 16 or abs(dy) > 8:
            continue
        warped = cv2.warpAffine(
            stack[i],
            np.float32([[1, 0, -dx], [0, 1, -dy]]),
            (ref.shape[1], ref.shape[0]),
        )
        if dx > 0:
            warped[:, -dx:] = ref[:, -dx:]
        elif dx < 0:
            warped[:, :-dx] = ref[:, :-dx]
        if dy > 0:
            warped[-dy:] = ref[-dy:]
        elif dy < 0:
            warped[:-dy] = ref[:-dy]
        accepted.append(warped)
        support.append(i)
    if len(accepted) < 3:
        return None, []
    # Center-anchored temporal denoising, downweight moving occluders.
    pix = np.float32(accepted)
    weights = np.exp(-np.mean((pix - pix[0]) ** 2, axis=3, keepdims=True) / (2 * 38**2))
    return np.rint((pix * weights).sum(axis=0) / weights.sum(axis=0)).astype(
        np.uint8
    ), sorted(support)


def crop(im, box, pad, process):
    x, y, r, b = box
    ht = b - y
    k = round(ht * pad)
    if not process:
        return im[max(0, y - k) : b + k, max(0, x - k) : r + k].copy()
    # Look beyond a narrow candidate for digits split by a post.
    half = round(max((r - x) * 0.5, ht * 1.32))
    center = (x + r) // 2
    l = max(0, center - half - k)
    u = min(im.shape[1], center + half + k)
    top = max(0, y - k)
    bottom = min(im.shape[0], b + k)
    # Keep bright continuous horizontal rail outside the digit band.
    light = np.min(im[:, l:u], axis=2)
    rails = np.where((light > 177).mean(axis=1) > 0.65)[0]
    for line in rails:
        if line < y:
            top = max(top, int(line) + 1)
        if line >= b:
            bottom = min(bottom, int(line))
    tile = im[top:bottom, l:u]
    # A single gain preserves channel order. No filling hidden strokes.
    low, high = np.percentile(np.min(tile, axis=2), [8, 96])
    gain = min(2.25, 190 / max(50, high - low))
    return np.clip((tile.astype(np.float32) - low) * gain + 25, 0, 255).astype("uint8")


def infer(folder, cfg, reader):
    index = batch.read(folder / "index.json")
    roster = cfg["roster"]
    result = []
    crops = []
    owners = []

    def flush():
        if not crops:
            return
        for z, q in zip(
            owners,
            reader.read(crops, [roster] * len(crops), [z["color"] for z in owners]),
            strict=True,
        ):
            z["variants"].append({"text": q["read"], "team": q["team"], "p": q["p"]})
        crops.clear()
        owners.clear()

    for i, row in enumerate(index["rows"]):
        stack = np.load(folder / f"{i}.npy", allow_pickle=False)
        box = relative(row)
        fusion, support = align(stack, box)
        for mode, img, idx in [
            ("prep", stack[2], [2]),
            ("fusion", fusion, support),
            ("combined", fusion, support),
        ]:
            if img is None:
                continue
            z = dict(
                row,
                chip=i,
                method=mode,
                support=[row["frame"] + k - 2 for k in idx],
                variants=[],
            )
            result.append(z)
            for pad in (0.22, 0.49, 0.78):
                crops.append(crop(img, box, pad, mode != "fusion"))
                owners.append(z)
            if len(crops) >= 96:
                flush()
    flush()
    return {"stamp": index["stamp"], "version": 1, "rows": result}


def extend(im, box):
    """Find a dark upright immediately at a crop edge, require cloth beyond it."""
    a, b, c, d = box
    ht = d - b
    if ht < 8 or c - a > 3 * ht:
        return
    y = max(0, b - ht // 2)
    end = min(im.shape[0], d + ht // 3)
    l = max(0, a - ht)
    r = min(im.shape[1], c + ht)
    strip = im[y:end, l:r]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    dark = (gray < 56).mean(axis=0)
    cut = np.flatnonzero(dark > 0.64) + l
    if not len(cut):
        return
    candidates = []
    for edge, direction in [(a, -1), (c, 1)]:
        nearby = cut[np.abs(cut - edge) < 0.40 * ht]
        if not len(nearby):
            continue
        other = nearby.min() if direction < 0 else nearby.max()
        start = int(other) + direction * round(ht * 0.18)
        stop = int(other) + direction * round(ht * 0.78)
        x = max(0, min(start, stop))
        z = min(im.shape[1], max(start, stop))
        if z - x < 4:
            continue
        patch = im[b:d, x:z].astype(np.int16)
        cloth = np.abs(patch[:, :, 0] - patch[:, :, 2])
        if (cloth > 23).mean() < 0.15 or patch[:, :, 1].std() < 12:
            continue
        candidates.append((min(a, x), b, max(c, z), d))
    if len(candidates) == 1:
        return candidates[0]


def side_scan(folder, cfg, reader):
    data = batch.read(folder / "index.json")
    rows = []
    crops = []
    owners = []

    def flush():
        if not crops:
            return
        for z, q in zip(
            owners,
            reader.read(
                crops, [cfg["roster"]] * len(crops), [x["color"] for x in owners]
            ),
            strict=True,
        ):
            z["variants"].append({"text": q["read"], "team": q["team"], "p": q["p"]})
        crops.clear()
        owners.clear()

    for i, row in enumerate(data["rows"]):
        stack = np.load(folder / f"{i}.npy", allow_pickle=False)
        box = relative(row)
        expanded = extend(stack[2], box)
        if not expanded:
            continue
        fusion, support = align(stack, expanded)
        l, t, _, _ = row["bounds"]
        for method, img, idx in [
            ("side", stack[2], [2]),
            ("sidefusion", fusion, support),
        ]:
            if img is None:
                continue
            z = dict(
                row,
                chip=i,
                method=method,
                extent=[int(a + b) for a, b in zip(expanded, [l, t, l, t])],
                support=[row["frame"] + k - 2 for k in idx],
                variants=[],
            )
            rows.append(z)
            for pad in (0.22, 0.49, 0.78):
                crops.append(crop(img, expanded, pad, False))
                owners.append(z)
            if len(crops) >= 96:
                flush()
    flush()
    return rows


def prepare(root, cfg, folder, out, device):
    reader = ws.StudentReader(device=device, require_gpu=device != "cpu")
    try:
        for e in sorted(
            batch.read(Path(cfg["plan"])),
            key=lambda e: -len(batch.read(folder / e["match"] / "index.json")["rows"]),
        ):
            start = time.monotonic()
            m = e["match"]
            _, _, _, _, _, packet, _, _, stamp = load(root, cfg, e)
            d = infer(folder / m, packet, reader)
            d["rows"].extend(side_scan(folder / m, packet, reader))
            d["version"] = 2
            if d["stamp"] != stamp:
                raise ValueError("Changed chip inputs")
            h.save(
                out / (m + ".json"),
                dict(d, device=device, seconds=time.monotonic() - start),
            )
            print(
                m,
                Counter(x["method"] for x in d["rows"]),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    finally:
        reader.close()


def validate(data, stamp, previous, tasks):
    if data["stamp"] != stamp or data["version"] != 2:
        raise ValueError("Stale barrier scan")
    original = [x for x in previous if x["origin"] in tasks.get(x["frame"], [])]
    seen = set()
    for x in data["rows"]:
        i = x["chip"]
        mode = x["method"]
        f = x["frame"]
        src = x["support"]
        if not 0 <= i < len(original) or any(
            x[k] != original[i][k] for k in ("frame", "origin", "box", "color")
        ):
            raise ValueError("Mismatched chip")
        if (
            (i, mode) in seen
            or mode not in ("prep", "fusion", "combined", "side", "sidefusion")
            or f not in src
            or len(src) != len(set(src))
            or any(abs(n - f) > 2 for n in src)
            or (src != [f] if mode in ("prep", "side") else len(src) < 3)
        ):
            raise ValueError("Invalid source support")
        seen.add((i, mode))
    if sum(k == "prep" for _, k in seen) != len(original):
        raise ValueError("Incomplete scan")


def replay(root, cfg, e, scans, out):
    from scripts.hindsight_panel_archive import load_camera
    from scripts.whole_match_bumpers import associate, recover
    from scripts.whole_match_local_bumper import edge_owner, exact, pixel_owner
    from scripts.whole_match_projection import reconcile
    from scripts.whole_match_six_step import contested, pairs
    from web.field.hindsight.whole_match import observations

    start = time.monotonic()
    meta, manifest, v, u, files, p, trace, base, stamp = load(root, cfg, e)
    m = e["match"]
    fps = manifest["fps"]
    roster = manifest["roster"]
    path = scans / (m + ".json")
    data = batch.read(path)
    tasks = targets(trace, base, p["views"]["main"][3])
    previous = batch.read(root / "guided/scans" / (m + ".json"))["rows"]
    validate(data, stamp, previous, tasks)
    epoch = meta["summary"]["calibration_version"]
    cam = load_camera(m.split("_")[0], "main", epoch, p["views"]["main"], uploads=u)
    native = wm.project(m, meta, batch.read(files["reads"]), roster, v, u, fps)
    conflicts = contested(meta, trace, native, roster)
    reads = p["reads"]
    reads.extend(batch.read(root / "complementary/verified" / m / "localized.json"))
    reads[:] = [r for r in reads if r["view"] == "main"]
    for mode in ["scans", "border", "contrast"]:
        for x in batch.read(root / "local-bumper/run" / mode / (m + ".json"))["rows"]:
            q = exact(x, roster)
            if q and q["confidence"] >= 0.50:
                reads.append(q)
    projected = wm.project(m, meta, p, roster, v, u, fps)
    boundary = len(reads)
    candidates = defaultdict(list)
    claims = defaultdict(set)
    for z in previous + data["rows"]:
        for q in z["variants"]:
            if q["text"] in roster and q["p"] >= 0.80:
                claims[z["frame"], z["origin"]].add(q["text"])
    for z in previous + data["rows"]:
        x = consensus(z, roster)
        if x and claims[x["frame"], x["origin"]] == {x["team"]}:
            candidates[x["frame"]].append(x)
    panel = defaultdict(list)
    extras = []
    grid = []
    offset = 0
    for step, fr in zip(trace, meta["frames"], strict=True):
        f = step["frame"]
        grid.append(f)
        ds = step["fused"]
        ns = observations(fr, step, meta["summary"]["output_center_push"], [])
        for r in projected.get(f, []):
            x = reads[r["ref"]]
            if x["confidence"] >= 0.5 and r["exact"] and x["p"] >= 0.95:
                j = pixel_owner(ds, x["box"], x["color"])
                if j is None or x.get("origin", j) != j:
                    continue
                old = associate(r, ns, None, x["box"])
                if old is None and edge_owner(r, x, ds, ns) == j:
                    r = dict(r, xy=ns[j].xy)
                elif old != j:
                    continue
            panel[f].append(r)
        for x in sorted(candidates[f], key=lambda q: ("method" in q, -q["p"])):
            if "extent" in x and not localize(dict(x, box=x["extent"]), ds, ns, cam):
                continue
            if not localize(x, ds, ns, cam):
                continue
            j = x["origin"]
            extras.append((offset + j, len(reads)))
            reads.append(dict(x, epoch=epoch))
        offset += len(ns)
    prior = table(base)
    h.save(out / "eligible" / (m + ".json"), reads[boundary:])
    support = {
        k: set(x["support"])
        for k, x in enumerate(reads)
        if k >= boundary and "support" in x
    }
    arms = {
        "control": set(),
        "prep": {"prep"},
        "fusion": {"fusion"},
        "combined": {"combined"},
        "side": {"side"},
        "sidefusion": {"sidefusion"},
        "single": {"prep", "side"},
        "stacked": {"combined", "sidefusion"},
        "both": {"prep", "fusion", "combined", "side", "sidefusion"},
    }
    for mode, methods in arms.items():
        active = [
            (j, k)
            for j, k in extras
            if "method" not in reads[k] or reads[k]["method"] in methods
        ]

        def pairer(votes, after, clear, ix, clock, mode=mode, active=active):
            if mode == "control":
                return
            selected, unique = guided_votes(votes, active, reads, mode)

            def allowed(node, t):
                return unique(node, grid[ix[node]], t) and clear(node, t)

            for t, path, a, b in pairs(
                selected,
                after,
                allowed,
                ix,
                clock,
                support=support,
                conflicts=conflicts,
                extend=True,
            ):
                if a["ref"] in support or b["ref"] in support:
                    yield t, path, a, b

        trial, details = recover(
            base,
            meta,
            trace,
            roster,
            fps,
            panel,
            reads,
            boundary,
            lambda _: None,
            set(grid),
            pairer=pairer,
            native_floor=0.95,
        )
        adds = {}
        for (f, t), r in table(trial).items():
            if (f, t) in prior:
                continue
            proof = []
            for z in r["rescan_evidence"]:
                ref = z["ref"]
                x = reads[ref]
                assert x["text"] == t and x["p"] >= 0.95
                proof.append(
                    dict(
                        z,
                        box=x["box"],
                        p=x["p"],
                        owner=f"fused/{x['origin']}"
                        if ref >= boundary
                        else details[ref],
                        extent=x.get("extent"),
                        method=x.get("method", "prior"),
                        support=x.get("support", [x["frame"]]),
                        chip=x.get("chip"),
                        agreement=x.get("agreement"),
                    )
                )
            assert set(proof[0]["support"]).isdisjoint(proof[1]["support"])
            assert any(z["method"] != "prior" for z in proof)
            adds[f, t] = dict(
                r, barrier_reads=proof, slot=f"barrier/{t}/{proof[0]['frame']}"
            )
        result = reconcile(base, adds, fps)
        result["barrier"] = dict(
            result["projection"],
            mode=mode,
            scan=h.file_hash(path),
            eligible=len(active),
        )
        result["projection"] = base["projection"]
        after = table(result)
        assert prior.items() <= after.items()
        changes = [
            dict(r, frame=f)
            for (f, t), r in sorted(after.items())
            if (f, t) not in prior
        ]
        h.save(out / mode / m / "paths.json", result)
        h.save(out / mode / m / "changes.json", changes)
        print(
            m,
            mode,
            len(after),
            len(active),
            Counter(r["team_number"] for r in changes),
            sum(r["direct"] for r in changes),
            round(time.monotonic() - start, 2),
            flush=True,
        )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=h.private)
    parser.add_argument("out", type=h.private)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scans", type=h.private)
    a = parser.parse_args()
    root = a.baseline.parent
    cfg = batch.read(a.baseline)
    if cfg["name"] != "guided-v1" or any(
        h.file_hash(Path(k)) != v for k, v in cfg["artifacts"].items()
    ):
        raise ValueError("Reference changed")
    cv2.setNumThreads(1)
    a.out.mkdir()
    if not a.scans:
        extract(root, cfg, a.out / "chips")
        prepare(root, cfg, a.out / "chips", a.out / "scans", a.device)
    for e in batch.read(Path(cfg["plan"])):
        replay(root, cfg, e, a.scans or a.out / "scans", a.out)


if __name__ == "__main__":
    main()
