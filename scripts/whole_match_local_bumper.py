"""Offline bumper redetection on anonymous main-camera observations."""

import argparse
import os
import time
from collections import Counter, defaultdict
from math import dist
from pathlib import Path

import cv2

from scripts import hindsight as h
from scripts import whole_match as wm
from scripts import whole_match_batch as batch
from scripts.hindsight_panel_archive import load_camera
from scripts.whole_match_bumpers import associate, recover
from scripts.whole_match_faces import inputs
from scripts.whole_match_geometry import with_epochs
from scripts.whole_match_projection import reconcile
from scripts.whole_match_reconstruct import table
from scripts.whole_match_six_step import contested, pairs
from scripts.whole_match_tiles import tile
from web.field import window_student as ws
from web.field.hindsight import capture
from web.field.hindsight.whole_match import observations

SIZE = 288


def within(body, box):
    """Allow a clipped body bottom, but require overlap and horizontal containment."""
    l, t, r, b = body
    x, y, z, d = box
    w = r - l
    ht = b - t
    if w <= 0 or ht <= 0 or z <= x or d <= y:
        return False
    return (
        l <= (x + z) / 2 <= r
        and t + 0.22 * ht <= (y + d) / 2 <= b + min(14, 0.18 * ht)
        and min(z, r) - max(x, l) >= 0.55 * (z - x)
        and y < b
        and z - x <= 1.45 * w
        and d - y <= 0.86 * ht
    )


def scan(reader, video, packet, trace, base, *, border=False, contrast=False):
    u, v, w, ht = packet["views"]["main"]
    tasks = {}
    for step, frame in zip(trace, base["frames"], strict=True):
        f = step["frame"]
        if f != frame["frame_num"]:
            raise ValueError("Off grid")
        taken = {q["source"] for q in frame["robots"]}
        boxes = [
            (j, x["main_box"])
            for j, x in enumerate(step["fused"])
            if x.get("has_main_box")
            and x.get("main_box")
            and x["color"] in packet["roster"]
            and f"fused/{j}" not in taken
            and (not (border or contrast) or ht - x["main_box"][3] <= 72)
        ]
        if boxes:
            tasks[f] = boxes
    print("anonymous crops", sum(map(len, tasks.values())), flush=True)
    rows = []
    pending = []

    def flush():
        if not pending:
            return
        raw = []
        crops = []
        images = [item[-1] for item in pending]
        if contrast:
            images = [cv2.convertScaleAbs(im, alpha=1.32, beta=-22) for im in images]
        dets = reader.detect(
            images, conf=0.10, imgsz=448 if border else 256 if contrast else 320
        )
        for (f, j, body, x, y, img), ds in zip(pending, dets, strict=True):
            for (a, b, c, d), conf, color in ds:
                d = min(d, ht - y)
                box = [a + x, b + y, c + x, d + y]
                if (
                    color not in packet["roster"]
                    or min(c - a, d - b) < 9
                    or not within(body, box)
                ):
                    continue
                raw.append(
                    {
                        "frame": f,
                        "view": "main",
                        "box": box,
                        "confidence": conf,
                        "color": color,
                        "origin": j,
                    }
                )
                for pad in [0.15, 0.035]:
                    l, t, r, bt = ws.pad_box((a, b, c, d), pad, SIZE, SIZE)
                    crops.append(img[t : min(bt, ht - y), l:r].copy())
        if raw:
            pred = reader.read(
                crops,
                [packet["roster"]] * len(crops),
                [r["color"] for r in raw for _ in range(2)],
            )
            assert len(pred) == 2 * len(raw)
            for i, r in enumerate(raw):
                rows.append(
                    dict(
                        r,
                        variants=[
                            {"text": q["read"], "team": q["team"], "p": q["p"]}
                            for q in pred[2 * i : 2 * i + 2]
                        ],
                    )
                )
        pending.clear()

    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        for f in range(max(tasks, default=-1) + 1):
            if not cap.grab():
                raise ValueError("Short video")
            if f not in tasks:
                continue
            ok, im = cap.retrieve()
            if not ok or cap.get(1) != f + 1:
                raise ValueError("Wrong frame")
            for j, body in tasks[f]:
                x, y = tile(body, w, ht, SIZE)
                if border:
                    y = max(0, min(ht - 100, round(body[3] - SIZE * 0.65)))
                img = im[v + y : v + min(ht, y + SIZE), u + x : u + x + SIZE].copy()
                if border:
                    img = cv2.copyMakeBorder(
                        img,
                        0,
                        SIZE - len(img),
                        0,
                        0,
                        cv2.BORDER_CONSTANT,
                        value=(114, 114, 114),
                    )
                pending.append((f, j, body, x, y, img))
                if len(pending) == 24:
                    flush()
        flush()
    finally:
        cap.release()
    return rows


def prepare(root, cfg, out, device, *, border=False, contrast=False):
    from web.students.paths import BUMPER_WEIGHTS, MODELS

    dest = out / ("border" if border else "contrast" if contrast else "scans")
    dest.mkdir(parents=True)
    reader = ws.StudentReader(device=device, require_gpu=device != "cpu")
    try:
        for e in batch.read(Path(cfg["plan"])):
            start = time.monotonic()
            m = e["match"]
            meta, manifest, v, _u, files, p, key = inputs(
                e, root / "target-bumpers/scans"
            )
            if [h.file_hash(x) for x in [BUMPER_WEIGHTS, MODELS / "s1_digits.pt"]] != p[
                "weights"
            ] or h.file_hash(v) != p["video"]:
                raise ValueError("Inputs changed")
            _, bundle = capture.load_bundle(files["capture"].parent)
            trace = wm.captured_trace(
                manifest, bundle, batch.read(files["job"]), meta, v
            )
            base = Path(cfg["reference"]) / m / "paths.json"
            rows = scan(
                reader, v, p, trace, batch.read(base), border=border, contrast=contrast
            )
            obj = {
                "match": m,
                "device": device,
                "key": key,
                "base": h.file_hash(base),
                "rows": rows,
                "seconds": time.monotonic() - start,
            }
            h.save(dest / (m + ".json"), obj)
            print(m, len(rows), obj["seconds"], flush=True)
    finally:
        reader.close()


def exact(x, roster):
    """Collapse two margins to one raw OCR vote. Never complete a roster prefix."""
    teams = {q["team"] for q in x["variants"] if q["team"]}
    eligible = [
        q
        for q in x["variants"]
        if q["text"] == q["team"]
        and q["team"] in roster
        and q["p"] >= 0.95
        and roster[q["team"]] == x["color"]
    ]
    if len(teams) != 1 or not eligible:
        return None
    return dict(x, **max(eligible, key=lambda q: q["p"]))


def pixel_owner(dets, box, color):
    """Reject overlapping bodies even when the other alliance appears nearer."""
    x, y, r, b = box
    cx = (x + r) / 2
    cy = (y + b) / 2
    hits = []
    for j, d in enumerate(dets):
        body = d.get("main_box")
        if not body or not d.get("has_main_box"):
            continue
        l, t, u, v = body
        if l - 4 <= cx <= u + 4 and t <= cy <= v + 14:
            hits.append(j)
    if len(hits) != 1:
        return None
    j = hits[0]
    d = dets[j]
    return j if d["color"] == color and within(d["main_box"], box) else None


def edge_owner(r, x, dets, nodes):
    """Only repair vertically truncated main bodies with strong unique 2D support."""
    j = pixel_owner(dets, x["box"], x["color"])
    if j is None or x.get("origin", j) != j:
        return None
    l, t, u, v = dets[j]["main_box"]
    a, b, c, d = x["box"]
    if not (v - 0.15 * (v - t) <= (b + d) / 2 and d > v and c - a >= 0.34 * (u - l)):
        return None
    if min(u, c) - max(l, a) < 0.78 * (c - a):
        return None
    if dist(nodes[j].xy, r["xy"]) > 0.80:
        return None
    if any(
        k != j and min(dist(n.xy, nodes[j].xy), dist(n.xy, r["xy"])) < 1.15
        for k, n in enumerate(nodes)
    ):
        return None
    return j


def replay(root, pinned, entry, out, scans):
    cfg = batch.read(Path(pinned["previous"]))
    start = time.monotonic()
    m = entry["match"]
    meta, manifest, video, uploads, files, packet, key = inputs(
        entry, root / "target-bumpers/scans"
    )
    if key != batch.read(root / "complementary/ocr3" / (m + ".json"))["key"]:
        raise ValueError("Scan mismatch")
    roster = manifest["roster"]
    fps = manifest["fps"]
    folder = Path(cfg["reference"]) / m
    base_path = Path(pinned["reference"]) / m / "paths.json"
    base = batch.read(base_path)
    prior = table(base)
    _, bundle = capture.load_bundle(files["capture"].parent)
    trace = wm.captured_trace(manifest, bundle, batch.read(files["job"]), meta, video)
    grid = [x["frame"] for x in trace]
    if grid != [x["frame_num"] for x in base["frames"]]:
        raise ValueError("Grid mismatch")
    native = batch.read(files["reads"])
    conflicts = contested(
        meta, trace, wm.project(m, meta, native, roster, video, uploads, fps), roster
    )
    if entry.get("panel_epochs"):
        meta = with_epochs(
            meta, batch.read(Path(entry["panel_epochs"])), m, manifest["video_sha256"]
        )
    reads = packet["reads"]
    reads.extend(batch.read(root / "complementary/verified" / m / "localized.json"))
    previous = batch.read(Path(cfg["previous"]))
    localized = batch.read(Path(previous["previous"]))
    reads.extend(batch.read(Path(localized["reference"]) / m / "extra.json"))
    for stage, ref in [("reconstruction", previous), ("perspective", cfg)]:
        if len(reads) != base[stage]["boundary"]:
            raise ValueError("Read ordering changed")
        reads.extend(batch.read(Path(ref["reference"]) / m / "extra.json"))
    support = {int(k): set(v) for k, v in batch.read(folder / "support.json").items()}
    if set(support) != set(
        range(base["reconstruction"]["boundary"], len(reads))
    ) or any(reads[k]["frame"] not in v for k, v in support.items()):
        raise ValueError("Bad support")
    if scans.name != "scans":
        raise ValueError("Expected scans and sibling border and contrast directories")
    boundary = len(reads)
    hashes = {}
    for mode in ("scans", "border", "contrast"):
        path = scans.parent / mode / (m + ".json")
        data = batch.read(path)
        if (
            data["match"] != m
            or data["base"] != h.file_hash(base_path)
            or data["key"] != key
        ):
            raise ValueError("Stale local scans")
        hashes[mode] = h.file_hash(path)
        if len(set(hashes.values())) != len(hashes):
            raise ValueError("Duplicate scan file")
        for x in data["rows"]:
            q = exact(x, roster)
            if q and x["confidence"] >= 0.50:
                reads.append(dict(q, mode=mode))
    projected = wm.project(m, meta, packet, roster, video, uploads, fps)
    cameras = {}

    def camera(r):
        k = r["view"], r["epoch"]
        if k not in cameras:
            cameras[k] = load_camera(
                m.split("_")[0], *k, packet["views"][k[0]], uploads=uploads
            )
        return cameras[k]

    evidence = []
    adjusted = set()
    rejected = set()
    for update, frame in zip(trace, meta["frames"], strict=True):
        f = update["frame"]
        dets = update["fused"]
        nodes = observations(frame, update, meta["summary"]["output_center_push"], [])
        for r in projected.get(f, []):
            ref = r["ref"]
            x = reads[ref]
            if (
                x["view"] != "main"
                or not r["exact"]
                or x["p"] < 0.95
                or x["confidence"] < 0.50
            ):
                continue
            old = associate(r, nodes, None, x["box"])
            j = old
            if ref >= boundary and (
                pixel_owner(dets, x["box"], x["color"]) != x["origin"]
                or old not in (None, x["origin"])
            ):
                rejected.add(ref)
                continue
            if old is None:
                j = edge_owner(r, x, dets, nodes)
                if j is not None:
                    adjusted.add(ref)
                    r["association_xy"] = list(nodes[j].xy)
            if ref >= boundary or j != old:
                evidence.append(
                    {
                        "frame": f,
                        "ref": ref,
                        "local": ref >= boundary,
                        "team": x["text"],
                        "p": x["p"],
                        "confidence": x["confidence"],
                        "box": x["box"],
                        "owner": j,
                        "edge": ref in adjusted,
                        "xy": r["xy"],
                    }
                )
    h.save(out / "evidence" / (m + ".json"), evidence)
    for arm, detect, edge in [
        ("control", False, False),
        ("association", False, True),
        ("detect", True, False),
        ("both", True, True),
    ]:
        used = set()
        panel = defaultdict(list)
        for f, group in projected.items():
            for r in group:
                ref = r["ref"]
                if ref in rejected or ref >= boundary and not detect:
                    continue
                if ref in adjusted and edge:
                    r = dict(r, xy=r["association_xy"])
                    used.add(ref)
                if ref >= boundary:
                    used.add(ref)
                panel[f].append(r)

        def pairer(*args, used=used):
            for t, path, a, b in pairs(
                *args, support=support, conflicts=conflicts, extend=True
            ):
                if a["ref"] in used or b["ref"] in used:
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
            camera,
            set(grid),
            pairer=pairer,
            native_floor=0.95,
        )
        adds = {k: r for k, r in table(trial).items() if k not in prior}
        result = reconcile(base, adds, fps)
        result["local_bumper"] = dict(
            trial["rescan"],
            arm=arm,
            boundary=boundary,
            scans=hashes,
        )
        result["projection"] = base["projection"]
        after = table(result)
        assert (
            prior.items() <= after.items()
            and after.keys() - prior.keys() == adds.keys()
        )
        changes = []
        for (f, t), r in sorted(adds.items()):
            a, b = r["rescan_evidence"]
            assert all(
                reads[z["ref"]]["text"] == t and reads[z["ref"]]["p"] >= 0.95
                for z in (a, b)
            )
            assert not any(
                g == f and u != t and q["source"] == r["source"]
                for (g, u), q in after.items()
            )
            changes.append(
                {
                    "frame": f,
                    "team": t,
                    "source": r["source"],
                    "direct": r["direct"],
                    "anchors": [
                        dict(
                            z,
                            box=reads[z["ref"]]["box"],
                            p=reads[z["ref"]]["p"],
                            local=z["ref"] >= boundary,
                            mode=reads[z["ref"]].get("mode", "preexisting"),
                            edge=z["ref"] in adjusted and edge,
                            owner=details[z["ref"]],
                        )
                        for z in (a, b)
                    ],
                }
            )
        h.save(out / arm / m / "paths.json", result)
        h.save(out / arm / m / "changes.json", changes)
        print(
            m,
            arm,
            len(after),
            Counter(t for _, t in adds),
            len(used),
            time.monotonic() - start,
            flush=True,
        )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=h.private)
    parser.add_argument("out", type=h.private)
    parser.add_argument("--scans", type=h.private)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    root = args.reference.parent
    cfg = batch.read(args.reference)
    if cfg["name"] != "six-step-v1" or any(
        h.file_hash(Path(k)) != v for k, v in cfg["artifacts"].items()
    ):
        raise ValueError("Reference changed")
    cv2.setNumThreads(1)
    args.out.mkdir()
    if not args.scans:
        prepare(root, cfg, args.out, args.device)
        prepare(root, cfg, args.out, args.device, border=True)
        prepare(root, cfg, args.out, args.device, contrast=True)
    for e in batch.read(Path(cfg["plan"])):
        replay(root, cfg, e, args.out, args.scans or args.out / "scans")


if __name__ == "__main__":
    main()
