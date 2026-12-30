"""Detached body-guided number localization on anonymous main-view bodies."""

import argparse
import os
import time
from collections import Counter, defaultdict
from math import dist
from pathlib import Path

import cv2
import numpy as np

from scripts import hindsight as h
from scripts import whole_match as wm
from scripts import whole_match_batch as batch
from scripts.whole_match_rail import iou, load
from scripts.whole_match_reconstruct import table
from web.field import window_student as ws


def regions(im, body, color):
    """Group locally bright strokes adjacent to alliance cloth below the chassis."""
    a, b, c, d = body
    w = c - a
    ht = d - b
    if w < 44 or ht < 36 or color not in ("red", "blue"):
        return []
    x = max(0, round(a - 0.08 * w))
    y = max(0, round(b + 0.51 * ht))
    tile = im[y : round(d + 0.26 * ht), x : round(c + 0.08 * w)]
    if not tile.size:
        return []
    blue, green, red = cv2.split(tile.astype(np.int16))
    own, other = (blue, red) if color == "blue" else (red, blue)
    fabric = ((own - other > 27) & (own - green > 9)).astype("uint8")
    if fabric.mean() < 0.04:
        return []
    lum = np.minimum(green, other).astype("uint8")
    bright = cv2.subtract(lum, cv2.GaussianBlur(lum, (0, 0), max(2, w * 0.04)))
    near = cv2.dilate(fabric, np.ones((11, 11), np.uint8))
    found = []
    for cutoff in (24, 12):
        pixels = (
            (bright >= cutoff) & (lum > 76) & (near > 0) & (own - other < 100)
        ).astype("uint8")
        n = max(3, round(w * 0.043))
        mask = cv2.dilate(pixels, np.ones((3, n), np.uint8))
        for l, t, r, s, _ in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if not (
                0.16 * w <= r <= 0.92 * w
                and 7 <= s <= 0.42 * w
                and 1.35 <= r / s <= 6.6
            ):
                continue
            ink = pixels[t : t + s, l : l + r]
            if (
                ink.mean() < 0.085
                or np.count_nonzero(ink.sum(axis=0) > s * 0.25) < 0.25 * r
            ):
                continue
            cloth = fabric[max(0, t - 4) : t + s + 3, max(0, l - 4) : l + r + 4].mean()
            if cloth < 0.16:
                continue
            box = [int(x + l), int(y + t), int(x + l + r), int(y + t + s)]
            if (
                not a <= (box[0] + box[2]) / 2 <= c
                or (box[1] + box[3]) / 2 > d + 0.17 * ht
            ):
                continue
            if any(iou(box, z["box"]) > 0.82 for z in found):
                continue
            found.append({"box": box, "cloth": float(cloth), "ink": float(ink.mean())})
    return sorted(found, key=lambda z: -z["cloth"] * z["ink"])[:4]


def targets(trace, base, ht):
    tasks = {}
    for u, fr in zip(trace, base["frames"], strict=True):
        f = u["frame"]
        if f != fr["frame_num"]:
            raise ValueError("Grid mismatch")
        owned = {r["source"] for r in fr["robots"]}
        tasks[f] = [
            j
            for j, d in enumerate(u["fused"])
            if d.get("has_main_box")
            and d["color"] in ("blue", "red")
            and d["main_box"][3] >= ht - 100
            and f"fused/{j}" not in owned
        ]
    return {f: js for f, js in tasks.items() if js}


def scan(video, p, trace, base, reader):
    u, v, w, ht = p["views"]["main"]
    tasks = targets(trace, base, ht)
    det = {s["frame"]: s["fused"] for s in trace}
    rows = []
    crops = []
    proposals = []

    def flush():
        if not crops:
            return
        for z, q in zip(
            proposals,
            reader.read(
                crops, [p["roster"]] * len(crops), [x["color"] for x in proposals]
            ),
            strict=True,
        ):
            z["variants"].append({"text": q["read"], "team": q["team"], "p": q["p"]})
        proposals.clear()
        crops.clear()

    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        for f in range(max(tasks, default=-1) + 1):
            if not cap.grab():
                raise ValueError("Short video")
            if f not in tasks:
                continue
            ok, img = cap.retrieve()
            if not ok or cap.get(1) != f + 1:
                raise ValueError("Misaligned video")
            im = img[v : v + ht, u : u + w]
            for j in tasks[f]:
                d = det[f][j]
                for z in regions(im, d["main_box"], d["color"]):
                    z.update(frame=f, origin=j, color=d["color"], variants=[])
                    rows.append(z)
                    a, b, c, e = z["box"]
                    for pad in (0.22, 0.49, 0.78):
                        k = round((e - b) * pad)
                        crop = im[max(0, b - k) : e + k, max(0, a - k) : c + k]
                        crops.append(crop.copy())
                        proposals.append(z)
                    if len(crops) >= 96:
                        flush()
        flush()
    finally:
        cap.release()
    return rows, sum(map(len, tasks.values()))


def prepare(root, cfg, out, device):
    reader = ws.StudentReader(device=device, require_gpu=device != "cpu")
    try:
        for e in batch.read(Path(cfg["plan"])):
            start = time.monotonic()
            _, _, v, _, _, p, trace, base, stamp = load(root, cfg, e)
            rows, count = scan(v, p, trace, base, reader)
            h.save(
                out / (e["match"] + ".json"),
                {
                    "version": 1,
                    "stamp": stamp,
                    "device": device,
                    "seconds": time.monotonic() - start,
                    "count": count,
                    "rows": rows,
                },
            )
            print(
                e["match"],
                count,
                len(rows),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    finally:
        reader.close()


def consensus(z, roster):
    """Padding agreement is a quality filter, never extra time support."""
    votes = [
        q
        for q in z["variants"]
        if q["text"] in roster and q["text"] == q["team"] and q["p"] >= 0.95
    ]
    teams = {q["text"] for q in z["variants"] if q["text"] in roster}
    if len(votes) < 2 or len(teams) != 1:
        return
    best = max(votes, key=lambda x: x["p"])
    if roster[best["team"]] != z["color"]:
        return
    return dict(z, **best, agreement=len(votes), view="main")


def containment(box, other):
    a, b, c, d = box
    x, y, r, s = other
    return (
        max(0, min(c, r) - max(a, x))
        * max(0, min(d, s) - max(b, y))
        / max(1, (c - a) * (d - b))
    )


def localize(z, dets, nodes, cam):
    """The digit center is an identity cue. Only the frozen body supplies location."""
    from scripts.whole_match_local_bumper import pixel_owner

    j = z["origin"]
    box = z["box"]
    if pixel_owner(dets, box, z["color"]) != j:
        return False
    x, y, r, s = box
    xy = cam.image_to_field(((x + r) / 2, (y + s) / 2), z=0.10)
    if xy is None or not 0 <= xy[0] <= 16.55 or not 0 <= xy[1] <= 8.22:
        return False
    offset = dist(nodes[j].xy, xy)
    if offset > 0.8:
        return False
    for k, n in enumerate(nodes):
        if k == j:
            continue
        if dist(n.xy, xy) < offset + 0.30 or (
            offset > 0.45 and dist(n.xy, nodes[j].xy) < 1.15
        ):
            return False
    return True


def guided_votes(votes, extras, reads, mode):
    counts = defaultdict(set)
    teams = defaultdict(set)
    for j, group in votes.items():
        for (team, _, _), x in group.items():
            counts[x["frame"], team].add(j)
            teams[j].add(team)
    for j, ref in extras:
        x = reads[ref]
        counts[x["frame"], x["team"]].add(j)
        teams[j].add(x["team"])
    selected = {j: dict(g) for j, g in votes.items()}
    for j, ref in extras:
        x = reads[ref]
        if mode == "overlap" and not x["overlap"]:
            continue
        selected.setdefault(j, {}).setdefault(
            (x["team"], "main", x["epoch"]),
            {"ref": ref, "frame": x["frame"], "new": True},
        )

    def unique(j, f, t):
        return not teams[j] - {t} and not counts[f, t] - {j}

    return selected, unique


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
    if (
        data["stamp"] != stamp
        or data["version"] != 1
        or data["count"] != sum(map(len, tasks.values()))
        or any(x["origin"] not in tasks.get(x["frame"], []) for x in data["rows"])
    ):
        raise ValueError("Stale body scan")
    epoch = meta["summary"]["calibration_version"]
    cam = load_camera(m.split("_")[0], "main", epoch, p["views"]["main"], uploads=u)
    native = wm.project(m, meta, batch.read(files["reads"]), roster, v, u, fps)
    conflicts = contested(meta, trace, native, roster)
    reads = p["reads"]
    reads.extend(batch.read(root / "complementary/verified" / m / "localized.json"))
    reads[:] = [r for r in reads if r["view"] == "main"]
    weak = defaultdict(list)
    for mode in ["scans", "border", "contrast"]:
        for x in batch.read(root / "local-bumper/run" / mode / (m + ".json"))["rows"]:
            weak[x["frame"], x["origin"], x["color"]].append(x["box"])
            q = exact(x, roster)
            if q and q["confidence"] >= 0.50:
                reads.append(q)
    projected = wm.project(m, meta, p, roster, v, u, fps)
    boundary = len(reads)
    candidates = defaultdict(list)
    claims = defaultdict(set)
    for z in data["rows"]:
        for q in z["variants"]:
            if q["text"] in roster and q["p"] >= 0.80:
                claims[z["frame"], z["origin"]].add(q["text"])
    for z in data["rows"]:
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
        for x in sorted(candidates[f], key=lambda q: -q["p"]):
            if not localize(x, ds, ns, cam):
                continue
            j = x["origin"]
            overlap = any(
                containment(x["box"], box) >= 0.75 for box in weak[f, j, x["color"]]
            )
            extras.append((offset + j, len(reads)))
            reads.append(dict(x, epoch=epoch, overlap=overlap))
        offset += len(ns)
    prior = table(base)
    h.save(out / "eligible" / (m + ".json"), reads[boundary:])
    for mode in ["control", "mixed", "overlap", "both"]:

        def pairer(votes, after, clear, ix, clock, mode=mode):
            if mode == "control":
                return
            selected, unique = guided_votes(votes, extras, reads, mode)

            def allowed(j, t):
                return unique(j, grid[ix[j]], t) and clear(j, t)

            for t, path, a, b in pairs(
                selected,
                after,
                allowed,
                ix,
                clock,
                support={},
                conflicts=conflicts,
                extend=True,
            ):
                if mode == "mixed" and a["new"] and b["new"]:
                    continue
                if a["new"] or b["new"]:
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
                        overlap=x.get("overlap"),
                        agreement=x.get("agreement"),
                    )
                )
            adds[f, t] = dict(
                r, guided_reads=proof, slot=f"guided/{t}/{proof[0]['frame']}"
            )
        result = reconcile(base, adds, fps)
        result["guided"] = dict(
            result["projection"],
            mode=mode,
            scan=h.file_hash(path),
            eligible=len(extras),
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
            len(extras),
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
    if cfg["name"] != "rail-v1" or any(
        h.file_hash(Path(k)) != v for k, v in cfg["artifacts"].items()
    ):
        raise ValueError("Reference changed")
    cv2.setNumThreads(1)
    a.out.mkdir()
    if not a.scans:
        prepare(root, cfg, a.out / "scans", a.device)
    for e in batch.read(Path(cfg["plan"])):
        replay(root, cfg, e, a.scans or a.out / "scans", a.out)


if __name__ == "__main__":
    main()
