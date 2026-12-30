"""Offline body and bumper redetection at the lower rail on saved match grids."""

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
from scripts.l1_delivery_tracks import WEIGHTS
from scripts.whole_match_correlation import match as match_template
from scripts.whole_match_faces import inputs
from scripts.whole_match_local_bumper import exact
from scripts.whole_match_reconstruct import table
from web.field import window_student as ws
from web.field.hindsight import capture
from web.students.paths import MODELS


def targets(trace, base, width, height):
    tasks = {}
    for i, (u, f) in enumerate(zip(trace, base["frames"], strict=True)):
        assert f["frame_num"] == u["frame"]
        owned = {r["source"] for r in f["robots"]}
        centers = []
        for k in (i, i - 1, i + 1):
            if not 0 <= k < len(trace) or abs(trace[k]["frame"] - u["frame"]) > 6:
                continue
            for j, d in enumerate(trace[k]["fused"]):
                if not d.get("has_main_box"):
                    continue
                a, _b, c, e = d["main_box"]
                x = (a + c) / 2
                if e < height - 85 or any(abs(x - z) < 68 for z in centers):
                    continue
                if any(
                    f"fused/{idx}" in owned
                    and q.get("has_main_box")
                    and abs(sum(q["main_box"][::2]) / 2 - x) < 65
                    for idx, q in enumerate(u["fused"])
                ):
                    continue
                centers.append(x)
        if centers:
            tasks[u["frame"]] = sorted(
                {max(0, min(width - 384, round(x) - 192)) for x in centers}
            )
    return tasks


def scan(model, reader, video, packet, tasks, device):
    u, v, _w, ht = packet["views"]["main"]
    y = ht - 320
    pending = []
    rows = []

    def flush():
        if not pending:
            return
        pred = model.predict(
            [x[2] for x in pending],
            device=device,
            conf=0.14,
            imgsz=384,
            classes=[1, 3, 4],
            rect=True,
            verbose=False,
        )
        crops = []
        bumps = []
        for (f, x, im), res in zip(pending, pred, strict=True):
            row = {"frame": f, "x": x, "bodies": [], "bumpers": []}
            for a, b, c, d, p, cls in res.boxes.data.cpu().tolist():
                box = [a + x, b + y, c + x, d + y]
                if cls == 1:
                    if a > 2 and c < 382 and b > 2 and d >= 215:
                        row["bodies"].append({"box": box, "p": p})
                elif min(c - a, d - b) >= 9:
                    z = {
                        "box": box,
                        "confidence": p,
                        "color": "blue" if cls == 3 else "red",
                        "variants": [],
                    }
                    row["bumpers"].append(z)
                    for margin in (0.035, 0.15):
                        l, t, r, s = ws.pad_box((a, b, c, d), margin, 384, 320)
                        crops.append(im[t:s, l:r].copy())
                        bumps.append(z)
            rows.append(row)
        if crops:
            for z, q in zip(
                bumps,
                reader.read(
                    crops, [packet["roster"]] * len(crops), [z["color"] for z in bumps]
                ),
                strict=True,
            ):
                z["variants"].append(
                    {"text": q["read"], "team": q["team"], "p": q["p"]}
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
            assert ok and cap.get(1) == f + 1
            for x in tasks[f]:
                pending.append((f, x, im[v + y : v + ht, u + x : u + x + 384].copy()))
                if len(pending) == 16:
                    flush()
        flush()
    finally:
        cap.release()
    return rows


def load(root, cfg, e):
    meta, manifest, v, u, files, p, key = inputs(e, root / "target-bumpers/scans")
    _, bundle = capture.load_bundle(files["capture"].parent)
    trace = wm.captured_trace(manifest, bundle, batch.read(files["job"]), meta, v)
    path = Path(cfg["reference"]) / e["match"] / "paths.json"
    base = batch.read(path)
    assert h.file_hash(v) == p["video"]
    stamp = {
        "match": e["match"],
        "key": key,
        "base": h.file_hash(path),
        "weights": [h.file_hash(k) for k in (WEIGHTS, MODELS / "s1_digits.pt")],
        "version": 1,
    }
    return meta, manifest, v, u, files, p, trace, base, stamp


def prepare(root, cfg, out, device):
    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS))
    print(model.names, flush=True)
    assert (
        model.names[1] == "robot"
        and model.names[3] == "blue_bumper"
        and model.names[4] == "red_bumper"
    )
    reader = ws.StudentReader(device=device, require_gpu=device != "cpu")
    try:
        for e in sorted(
            batch.read(Path(cfg["plan"])), key=lambda x: x["match"].split("_")[0][-2:]
        ):
            start = time.monotonic()
            _, _, v, _, _, p, trace, base, stamp = load(root, cfg, e)
            tasks = targets(trace, base, *p["views"]["main"][2:])
            print(e["match"], len(tasks), sum(map(len, tasks.values())), flush=True)
            rows = scan(model, reader, v, p, tasks, device)
            h.save(
                out / (e["match"] + ".json"),
                {
                    "stamp": stamp,
                    "rows": rows,
                    "seconds": time.monotonic() - start,
                    "device": device,
                },
            )
            print(time.monotonic() - start, flush=True)
    finally:
        reader.close()


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    hgt = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda z: (z[2] - z[0]) * (z[3] - z[1])
    return w * hgt / max(1, area(a) + area(b) - w * hgt)


def isolated(box, dets):
    x = (box[0] + box[2]) / 2
    return not any(
        d.get("has_main_box")
        and (
            iou(box, d["main_box"]) > 0.10 or abs(sum(d["main_box"][::2]) / 2 - x) < 80
        )
        for d in dets
    )


def flank(box, dets):
    nearby = [
        (j, d)
        for j, d in enumerate(dets)
        if d.get("has_main_box") and iou(box, d["main_box"]) > 0.12
    ]
    if len(nearby) != 1:
        return None
    j, d = nearby[0]
    if d["color"] in ("blue", "red") and iou(box, d["main_box"]) >= 0.53:
        return j


def missing(i, trace, body, cam, height):
    if not 0 < i < len(trace) - 1 or ("correlations" not in body and body["p"] < 0.55):
        return
    a, _b, c, d = box = body["box"]
    if d > height - 2 or d < height - 85 or not isolated(box, trace[i]["fused"]):
        return
    flanks = []
    for k in (i - 1, i + 1):
        if abs(trace[k]["frame"] - trace[i]["frame"]) != 6:
            return
        j = flank(box, trace[k]["fused"])
        if j is None:
            return
        flanks.append(trace[k]["fused"][j])
    if flanks[0]["color"] != flanks[1]["color"]:
        return
    xy = cam.image_to_field(((a + c) / 2, d), z=0)
    if xy is None or not (0 < xy[0] < 16.54 and 0 < xy[1] < 8.21):
        return
    if any(dist(xy, q["pos"]) > 0.45 for q in flanks) or any(
        dist(xy, q["pos"]) < 1.15 for q in trace[i]["fused"]
    ):
        return
    return {
        "main_box": box,
        "has_main_box": True,
        "color": flanks[0]["color"],
        "pos": list(xy),
        "body_p": body.get("p"),
        "correlations": body.get("correlations"),
    }


def gaps(trace, w, ht):
    tasks = defaultdict(set)
    for i in range(1, len(trace) - 1):
        s = trace[i]
        if any(abs(trace[k]["frame"] - s["frame"]) != 6 for k in [i - 1, i + 1]):
            continue
        for q in trace[i - 1]["fused"]:
            if not q["has_main_box"] or q["color"] not in ("red", "blue"):
                continue
            box = q["main_box"]
            if box[3] < ht - 85 or not isolated(box, s["fused"]):
                continue
            j = flank(box, trace[i + 1]["fused"])
            if j is None or trace[i + 1]["fused"][j]["color"] != q["color"]:
                continue
            tasks[s["frame"]].add(max(0, min(w - 768, round(sum(box[::2]) / 2) - 384)))
    return {f: sorted(xs) for f, xs in tasks.items()}


def wider(root, cfg, out, device):
    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS))
    for e in batch.read(Path(cfg["plan"])):
        start = time.monotonic()
        _, _, v, _, _, p, trace, _base, stamp = load(root, cfg, e)
        u, y, w, ht = p["views"]["main"]
        tasks = gaps(trace, w, ht)
        crops = []
        keys = []
        cap = cv2.VideoCapture(str(v), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        try:
            for f, xs in tasks.items():
                cap.set(1, f)
                ok, im = cap.read()
                assert ok and cap.get(1) == f + 1
                for x in xs:
                    crops.append(im[y + ht - 512 : y + ht, u + x : u + x + 768].copy())
                    keys.append((f, x))
        finally:
            cap.release()
        rows = []
        for size in (512, 768):
            for i in range(0, len(keys), 8):
                preds = model.predict(
                    crops[i : i + 8],
                    device=device,
                    conf=0.14,
                    imgsz=size,
                    classes=[1],
                    rect=True,
                    verbose=False,
                )
                for (f, x), pred in zip(keys[i : i + 8], preds, strict=True):
                    bodies = [
                        {"box": [a + x, b + ht - 512, c + x, d + ht - 512], "p": p}
                        for a, b, c, d, p, _ in pred.boxes.data.cpu().tolist()
                        if d >= 427 and a > 2 and c < 766
                    ]
                    rows.append({"frame": f, "x": x, "size": size, "bodies": bodies})
        h.save(
            out / (e["match"] + ".json"),
            {
                "stamp": stamp,
                "rows": rows,
                "seconds": time.monotonic() - start,
                "device": device,
            },
        )
        print(e["match"], len(keys), time.monotonic() - start, flush=True)


def locate(source, target, box):
    """Match textured upper and middle robot regions separately, away from the rail."""
    a, b, c, d = map(round, box)
    w = c - a
    ht = d - b
    if (
        w < 70
        or ht < 65
        or a < 0
        or b < 0
        or c > source.shape[1]
        or d > source.shape[0]
    ):
        return
    scores = []
    shifts = []
    for top, bottom in ((0.05, 0.37), (0.38, 0.66)):
        x = a + round(0.18 * w)
        y = b + round(top * ht)
        chip = source[y : b + round(bottom * ht), x : c - round(0.18 * w)]
        if chip.std() < 24:
            return
        l = max(0, x - 40)
        t = max(0, y - 40)
        window = target[t : y + chip.shape[0] + 40, l : x + chip.shape[1] + 40]
        sim = match_template(window, chip)
        _, score, _, (u, v) = cv2.minMaxLoc(sim)
        sim[max(0, v - 6) : v + 7, max(0, u - 6) : u + 7] = -1
        if score < 0.80 or score - sim.max() < (0.25 if score < 0.90 else 0.10):
            return
        scores.append(score)
        shifts.append((u + l - x, v + t - y))
    if dist(*shifts) > 3 or min(scores) < 0.9 and max(scores) < 0.97:
        return
    dx, dy = shifts[0]
    return [a + dx, b + dy, c + dx, d + dy], min(scores)


def templates(trace, video, view):
    u, v, w, ht = view
    tasks = gaps(trace, w, ht)
    frames = {}
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        for n in sorted({f + k for f in tasks for k in (-6, 0, 6)}):
            cap.set(1, n)
            ok, img = cap.read()
            assert ok and cap.get(1) == n + 1
            frames[n] = cv2.cvtColor(img[v : v + ht, u : u + w], cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()
    out = defaultdict(list)
    for i, s in enumerate(trace):
        f = s["frame"]
        if f not in tasks:
            continue
        for q in trace[i - 1]["fused"]:
            if not q.get("has_main_box") or q["main_box"][3] < ht - 85:
                continue
            box = q["main_box"]
            j = flank(box, trace[i + 1]["fused"])
            if j is None:
                continue
            other = trace[i + 1]["fused"][j]["main_box"]
            left = locate(frames[f - 6], frames[f], box)
            right = locate(frames[f + 6], frames[f], other)
            if (
                left
                and right
                and max(abs(a - b) for a, b in zip(left[0], right[0])) <= 6
            ):
                best = max((left, right), key=lambda x: x[1])
                out[f].append({"box": best[0], "correlations": [left[1], right[1]]})
    return out


def middle_vote(path, repair, votes, team, epoch):
    """A new body needs its own exact number between two original bodies."""
    if len(path) != 3 or [j in repair for j in path] != [False, True, False]:
        return None
    return votes.get(path[1], {}).get((team, "main", epoch))


def replay(root, cfg, e, scans, out):
    from scripts.hindsight_panel_archive import load_camera
    from scripts.whole_match_bumpers import associate, recover
    from scripts.whole_match_local_bumper import edge_owner, pixel_owner
    from scripts.whole_match_projection import reconcile
    from scripts.whole_match_six_step import contested, pairs
    from web.field.hindsight.whole_match import observations

    start = time.monotonic()
    meta, manifest, v, u, files, p, trace, base, stamp = load(root, cfg, e)
    m = e["match"]
    fps = manifest["fps"]
    roster = manifest["roster"]
    scanfile = scans / (m + ".json")
    data = batch.read(scanfile)
    tasks = targets(trace, base, *p["views"]["main"][2:])
    if data["stamp"] != stamp or [(r["frame"], r["x"]) for r in data["rows"]] != [
        (f, x) for f, xs in tasks.items() for x in xs
    ]:
        raise ValueError("Stale rail scan")
    cam = load_camera(
        m.split("_")[0],
        "main",
        meta["summary"]["calibration_version"],
        p["views"]["main"],
        uploads=u,
    )
    native = wm.project(m, meta, batch.read(files["reads"]), roster, v, u, fps)
    conflicts = contested(meta, trace, native, roster)
    reads = p["reads"]
    # Single-frame rectified reads, before any multi-frame reconstruction.
    reads.extend(batch.read(root / "complementary/verified" / m / "localized.json"))
    reads[:] = [r for r in reads if r["view"] == "main"]
    for mode in ["scans", "border", "contrast"]:
        rows = batch.read(root / "local-bumper/run" / mode / (m + ".json"))["rows"]
        for x in rows:
            q = exact(x, roster)
            if q and q["confidence"] >= 0.5:
                reads.append(q)
    boundary = len(reads)
    bodies = defaultdict(list)
    for r in data["rows"]:
        f = r["frame"]
        bodies[f].extend(r["bodies"])
        for x in r["bumpers"]:
            q = exact(x, roster)
            if q and q["confidence"] >= 0.50:
                reads.append(dict(q, frame=f, view="main"))
    widefile = scans.parent / "wide" / (m + ".json")
    wide = batch.read(widefile)
    if wide["stamp"] != stamp or [
        (r["size"], r["frame"], r["x"]) for r in wide["rows"]
    ] != [
        (size, f, x)
        for size in (512, 768)
        for f, xs in gaps(trace, *p["views"]["main"][2:]).items()
        for x in xs
    ]:
        raise ValueError("Stale wide scan")
    for r in wide["rows"]:
        bodies[r["frame"]].extend(r["bodies"])
    matches = templates(trace, v, p["views"]["main"])
    h.save(out / "templates" / (m + ".json"), matches)
    projected = wm.project(m, meta, p, roster, v, u, fps)
    prior = table(base)
    extra = {}
    for i, step in enumerate(trace):
        f = step["frame"]
        for body in sorted(bodies[f], key=lambda z: -z["p"]) + matches.get(f, []):
            candidate = missing(i, trace, body, cam, p["views"]["main"][3])
            if candidate:
                if (
                    f in extra
                    and iou(extra[f]["main_box"], candidate["main_box"]) < 0.65
                ):
                    del extra[f]
                    break
                extra.setdefault(f, candidate)
    h.save(out / "bodies" / (m + ".json"), extra)
    for arm, new_body, new_reads in [
        ("detector", True, False),
        ("body", True, False),
        ("reads", False, True),
        ("both", True, True),
    ]:
        updates = []
        panel = defaultdict(list)
        repair = set()
        used = set()
        grid = []
        for step, fr in zip(trace, meta["frames"], strict=True):
            f = step["frame"]
            grid.append(f)
            ds = list(step["fused"])
            if (
                new_body
                and f in extra
                and (arm != "detector" or extra[f]["body_p"] is not None)
            ):
                ds.append(extra[f])
            update = dict(step, fused=ds)
            updates.append(update)
            ns = observations(fr, update, meta["summary"]["output_center_push"], [])
            for r in projected.get(f, []):
                ref = r["ref"]
                x = reads[ref]
                if ref >= boundary and not new_reads:
                    continue
                if x["confidence"] >= 0.5 and r["exact"] and x["p"] >= 0.95:
                    j = pixel_owner(ds, x["box"], x["color"])
                    if j is None or x.get("origin", j) != j:
                        continue
                    old = associate(r, ns, None, x["box"])
                    if old is None and edge_owner(r, x, ds, ns) == j:
                        r = dict(r, xy=ns[j].xy)
                    elif old != j:
                        continue
                    if ref >= boundary:
                        if not any(
                            b["p"] >= 0.5 and iou(b["box"], ds[j]["main_box"]) >= 0.50
                            for b in bodies[f]
                        ):
                            continue
                        used.add(ref)
                panel[f].append(r)
        offsets = 0
        for update in updates:
            offsets += len(update["fused"])
            if update["fused"] and "body_p" in update["fused"][-1]:
                repair.add(offsets - 1)

        centers = {}

        def pairer(*args, repair=repair, used=used, centers=centers):
            for t, path, a, b in pairs(
                *args, support={}, conflicts=conflicts, extend=True
            ):
                if any(j in repair for j in path):
                    center = middle_vote(path, repair, args[0], t, a["epoch"])
                    if center and a["frame"] < center["frame"] < b["frame"]:
                        centers[center["frame"], t] = dict(
                            center, view="main", epoch=a["epoch"]
                        )
                        yield t, path, a, b
                elif a["ref"] in used or b["ref"] in used:
                    yield t, path, a, b

        trial, details = recover(
            base,
            meta,
            updates,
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
        original = {s["frame"]: len(s["fused"]) for s in trace}
        for (f, t), r in table(trial).items():
            if (f, t) in prior:
                continue
            a, b = r["rescan_evidence"]
            assert all(
                reads[z["ref"]]["text"] == t and reads[z["ref"]]["p"] >= 0.95
                for z in (a, b)
            )
            body = new_body and f in extra and r["source"] == f"fused/{original[f]}"
            if body:
                r = dict(r, source="rail/0", rail_body=extra[f], direct=True)
                assert reads[centers[f, t]["ref"]]["text"] == t
            adds[f, t] = dict(
                r,
                slot=f"rail/{t}/{a['frame']}",
                rail_reads=[
                    dict(
                        z,
                        box=reads[z["ref"]]["box"],
                        p=reads[z["ref"]]["p"],
                        owner="rail/0"
                        if body and z["frame"] == f
                        else details[z["ref"]],
                    )
                    for z in ((a, centers[f, t], b) if body else (a, b))
                ],
            )
        result = reconcile(base, adds, fps)
        result["rail"] = dict(
            result["projection"],
            arm=arm,
            scan=h.file_hash(scanfile),
            wide=h.file_hash(widefile),
            bodies=len(repair),
            reads=len(used),
        )
        result["projection"] = base["projection"]
        after = table(result)
        assert prior.items() <= after.items()
        changes = [
            dict(r, frame=f)
            for (f, t), r in sorted(after.items())
            if (f, t) not in prior
        ]
        h.save(out / arm / m / "paths.json", result)
        h.save(out / arm / m / "changes.json", changes)
        print(
            m,
            arm,
            len(after),
            result["rail"]["bodies"],
            len(used),
            Counter(r["team_number"] for r in changes),
            sum("rail_body" in r for r in changes),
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
    if cfg["name"] != "local-bumper-v1" or any(
        h.file_hash(Path(k)) != v for k, v in cfg["artifacts"].items()
    ):
        raise ValueError("Reference changed")
    cv2.setNumThreads(1)
    a.out.mkdir()
    if not a.scans:
        prepare(root, cfg, a.out / "scans", a.device)
        wider(root, cfg, a.out / "wide", a.device)
    for e in batch.read(Path(cfg["plan"])):
        replay(root, cfg, e, a.scans or a.out / "scans", a.out)


if __name__ == "__main__":
    main()
