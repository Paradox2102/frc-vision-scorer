"""Offline short-dropout experiment. Match original bodies from both sides."""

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
from scripts.whole_match_correlation import match as match_template
from scripts.whole_match_rail import flank, iou, locate


def gaps(trace, limit=3):
    """First reappearance only. Do not span camera cuts or overlapping boxes."""
    for i, s in enumerate(trace):
        for j, d in enumerate(s["fused"]):
            if not d.get("has_main_box") or d["color"] not in ("red", "blue"):
                continue
            a = d["main_box"]
            if flank(a, s["fused"]) != j:
                continue
            for k in range(i + 1, min(len(trace), i + limit + 2)):
                if trace[k]["frame"] - s["frame"] != 6 * (k - i):
                    break
                ds = trace[k]["fused"]
                if not any(
                    q.get("has_main_box") and iou(a, q["main_box"]) > 0.10 for q in ds
                ):
                    continue
                z = flank(a, ds)
                if (
                    k > i + 1
                    and z is not None
                    and ds[z]["color"] == d["color"]
                    and flank(ds[z]["main_box"], s["fused"]) == j
                    and dist(d["pos"], ds[z]["pos"]) <= 0.50
                ):
                    yield i, j, k, z
                break


def extract(root, cfg, out):
    out.mkdir()
    for e in batch.read(Path(cfg["plan"])):
        start = time.monotonic()
        _, _, v, _, _, p, tr, _, stamp = c.load(root, cfg, e)
        m = e["match"]
        x, y, w, ht = p["views"]["main"]
        tasks = sorted(
            {tr[g]["frame"] for i, _, k, _ in gaps(tr) for g in range(i, k + 1)}
        )
        path = out / (m + ".npy")
        pix = np.lib.format.open_memmap(
            path, mode="w+", dtype="uint8", shape=(len(tasks), ht, w)
        )
        cap = cv2.VideoCapture(str(v), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        try:
            for n, f in enumerate(tasks):
                if f - cap.get(1) > 120:
                    cap.set(1, f)
                while cap.get(1) < f:
                    if not cap.grab():
                        raise ValueError("Short video")
                ok, img = cap.read()
                if not ok or cap.get(1) != f + 1:
                    raise ValueError("Misaligned frame")
                pix[n] = cv2.cvtColor(img[y : y + ht, x : x + w], cv2.COLOR_BGR2GRAY)
        finally:
            cap.release()
        pix.flush()
        h.save(
            path.with_suffix(".json"),
            {"stamp": stamp, "frames": tasks, "hash": h.file_hash(path), "version": 1},
        )
        print(m, len(tasks), time.monotonic() - start, flush=True)


def tiles(source, target, box):
    """Allow one obscured quadrant. Require spatially distributed independent texture."""
    a, b, r, d = map(round, box)
    w = r - a
    ht = d - b
    if w < 70 or ht < 65 or a < 0 or b < 0 or d > len(source) or r > source.shape[1]:
        return
    hits = []
    for x in (a + int(0.12 * w), a + int(0.53 * w)):
        for y in (b + int(0.09 * ht), b + int(0.42 * ht)):
            chip = source[y : y + int(0.29 * ht), x : x + int(0.35 * w)]
            if chip.std() < 18:
                continue
            l = max(x - 30, 0)
            t = max(y - 30, 0)
            scores = match_template(
                target[t : y + len(chip) + 30, l : x + chip.shape[1] + 30],
                chip,
            )
            _, score, _, (u, v) = cv2.minMaxLoc(scores)
            scores[max(0, v - 5) : v + 6, max(0, u - 5) : u + 6] = -1
            if score >= 0.88 and score - scores.max() >= 0.10:
                hits.append((l + u - x, t + v - y, score))
    if len(hits) < 3 or max(dist(p[:2], q[:2]) for p in hits for q in hits) > 3:
        return
    dx, dy, _ = max(hits, key=lambda p: p[2])
    return [a + dx, b + dy, r + dx, d + dy], min(p[2] for p in hits)


def track(images, boxes):
    """Follow distributed corners through every frame and back, rejecting drift."""
    a, b, r, d = map(round, boxes[0])
    if r - a < 70 or d - b < 65:
        return
    x = max(0, min(round(box[0]) for box in boxes) - 28)
    y = max(0, min(round(box[1]) for box in boxes) - 28)
    w = max(round(box[2]) for box in boxes) + 28
    hgt = max(round(box[3]) for box in boxes) + 28
    crops = [im[y:hgt, x:w] for im in images]
    mask = np.zeros_like(crops[0])
    mask[b - y + 5 : d - y - 6, a - x + 7 : r - x - 7] = 255
    points = cv2.goodFeaturesToTrack(crops[0], 100, 0.015, 6, mask=mask)
    if points is None:
        return
    initial = points.copy()
    params = {"winSize": (13, 13), "maxLevel": 1}
    for (src, dst), box in zip(itertools.pairwise(crops), boxes[1:], strict=True):
        q, ok, err = cv2.calcOpticalFlowPyrLK(src, dst, points, None, **params)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(dst, src, q, None, **params)
        left, top, right, bottom = box
        u, v = q[:, 0, 0] + x, q[:, 0, 1] + y
        good = (
            (ok[:, 0] > 0)
            & (valid[:, 0] > 0)
            & (err[:, 0] < 12)
            & (np.linalg.norm((back - points)[:, 0], axis=1) < 0.75)
            & (u >= left)
            & (v >= top)
            & (u < right)
            & (v < bottom)
        )
        if good.sum() < 10:
            return
        points = q[good]
        initial = initial[good]
    shift = (points - initial)[:, 0]
    center = np.median(shift, axis=0)
    keep = np.linalg.norm(shift - center, axis=1) < 3
    pts = initial[keep, 0] + [x, y]
    if len(pts) < 10 or np.linalg.norm(center) > 25:
        return
    # Avoid support from only a post, a horizontal rail or a background corner.
    if cv2.contourArea(cv2.convexHull(pts.astype("float32"))) < 0.19 * (r - a) * (
        d - b
    ):
        return
    if any(np.sum((pts[:, 0] < (a + r) / 2) == side) < 3 for side in (True, False)):
        return
    if np.sum(pts[:, 1] < b + 0.45 * (d - b)) < 4:
        return
    dx, dy = map(round, center)
    return [a + dx, b + dy, r + dx, d + dy], len(pts)


def _bt709_gray(frame, view):
    """Limited-range 4:2:0 to the reference BGR8 grid, then OpenCV gray.

    Use BT.709 limited-range coefficients scaled by 8192. Shifting by
    12 leaves one fractional bit, as in the archived camera conversion.
    Truncate each signed chroma contribution before adding it, round once
    and saturate each channel before computing intensity. SIMD swscale
    backends differ here enough to invalidate forward/backward tracks.
    """
    x, y, w, hgt = view
    if (
        x < 0
        or y < 0
        or w <= 0
        or hgt <= 0
        or x + w > frame.width
        or y + hgt > frame.height
    ):
        raise ValueError("Camera crop outside recording")

    def crop(plane, step):
        pixels = np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)
        roi = pixels[
            y // step : (y + hgt + step - 1) // step,
            x // step : (x + w + step - 1) // step,
        ]
        if step == 2:
            roi = roi.repeat(2, 0).repeat(2, 1)[y % 2 : y % 2 + hgt, x % 2 : x % 2 + w]
        return roi.astype(np.int32)

    luma, cb, cr = frame.planes
    base = (((crop(luma, 1) - 16) * 9539) >> 12) + 1
    u, v = crop(cb, 2) - 128, crop(cr, 2) - 128
    bgr = np.empty((hgt, w, 3), dtype=np.uint8)
    bgr[..., 0] = np.clip((base + ((17305 * u) >> 12)) >> 1, 0, 255)
    bgr[..., 1] = np.clip(
        (base + ((-1747 * u) >> 12) + ((-4366 * v) >> 12)) >> 1, 0, 255
    )
    bgr[..., 2] = np.clip((base + ((14686 * v) >> 12)) >> 1, 0, 255)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _reference_frames(video, view, numbers):
    """Read only an exact CFR grid. Other recordings use the original reader."""
    import av

    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        if not stream.average_rate or stream.average_rate != stream.base_rate:
            return None
        step = 1 / (stream.average_rate * stream.time_base)
        if stream.start_time is None or step.denominator != 1:
            return None
        targets = [stream.start_time + n * int(step) for n in numbers]
        container.seek(targets[0], stream=stream)
        images = []
        for frame in container.decode(stream):
            target = targets[len(images)]
            if frame.pts is None or frame.pts > target:
                return None
            if frame.pts != target:
                continue
            # FFmpeg AVCOL_SPC_BT709 and AVCOL_RANGE_MPEG both have value 1.
            if (
                frame.format.name != "yuv420p"
                or frame.colorspace != 1
                or frame.color_range != 1
            ):
                return None
            images.append(_bt709_gray(frame, view))
            if len(images) == len(targets):
                return images
        return None


def _opencv_frames(path, video, view):
    u, v, w, ht = view
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    images = []
    try:
        cap.set(1, path[0].frame)
        for ob in path:
            while cap.get(1) < ob.frame:
                if not cap.grab():
                    raise ValueError("Short video")
            ok, img = cap.read()
            if not ok or cap.get(1) != ob.frame + 1:
                raise ValueError("Wrong frame")
            images.append(cv2.cvtColor(img[v : v + ht, u : u + w], cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    return images


def verify_path(path, video, view):
    """Independent pixel tracks across a short stable interval with changing box sizes."""
    if len(path) < 3 or len(path) > 15:
        return
    if any(
        dist(path[0].xy, x.xy) > 0.45 or iou(path[0].box, x.box) < 0.55 for x in path
    ):
        return
    if any(
        dist(a.xy, b.xy) > 0.55 or iou(a.box, b.box) < 0.48
        for a, b in itertools.pairwise(path)
    ):
        return
    images = _reference_frames(video, view, [ob.frame for ob in path])
    if images is None:
        images = _opencv_frames(path, video, view)
    boxes = [x.box for x in path]
    # Overlapping windows let texture change as the robot turns. Require
    # bidirectional support across every boundary, including the missing body.
    counts = []
    width = min(4, len(path))
    for i in range(len(path) - width + 1):
        seq = images[i : i + width]
        bb = boxes[i : i + width]
        a = track(seq, bb)
        b = track(seq[::-1], bb[::-1])
        if not a or not b or iou(a[0], bb[-1]) < 0.55 or iou(b[0], bb[0]) < 0.55:
            return
        counts.append([a[1], b[1]])
    return counts


def recover(tr, images, cam, arm):
    repairs = defaultdict(list)
    logs = []
    for i, j, k, z in gaps(tr):
        ends = [(tr[g]["frame"], tr[g]["fused"][q]) for g, q in ((i, j), (k, z))]
        row = {
            "start": ends[0][0],
            "end": ends[1][0],
            "origin": j,
            "reason": "accepted",
        }
        logs.append(row)
        group = []
        for g in range(i + 1, k):
            f = tr[g]["frame"]
            target = images[f]
            matches = []
            for n, d in ends:
                hit = locate(images[n], target, d["main_box"])
                method = "bands"
                if not hit and arm in ("tiles", "corners", "both"):
                    hit = tiles(images[n], target, d["main_box"])
                    method = "tiles"
                if not hit and arm in ("corners", "both"):
                    hit = track([images[n], target], [d["main_box"]] * 2)
                    method = "corners"
                if hit:
                    matches.append((hit[0], hit[1], method))
            if (
                len(matches) != 2
                or max(abs(a - b) for a, b in zip(matches[0][0], matches[1][0])) > 6
            ):
                row["reason"] = "image disagreement"
                break
            a, b, r, d = box = max(matches, key=lambda x: (x[2] != "corners", x[1]))[0]
            xy = cam.image_to_field(((a + r) / 2, d), z=0)
            if (
                a < 0
                or b < 0
                or r > target.shape[1]
                or d > len(target) - 2
                or xy is None
                or not (0 < xy[0] < 16.54 and 0 < xy[1] < 8.21)
                or any(dist(xy, q["pos"]) > 0.45 for _, q in ends)
            ):
                row["reason"] = "geometry"
                break
            if any(
                dist(xy, q["pos"]) < 1.15
                or q.get("has_main_box")
                and iou(box, q["main_box"]) > 0.08
                for q in tr[g]["fused"]
            ):
                row["reason"] = "competitor"
                break
            group.append(
                (
                    g,
                    {
                        "main_box": box,
                        "has_main_box": True,
                        "color": ends[0][1]["color"],
                        "pos": list(xy),
                        "matches": matches,
                        "flanks": [x for x, _ in ends],
                    },
                )
            )
        else:
            for g, d in group:
                repairs[g].append(d)
    return {g: ds[0] for g, ds in repairs.items() if len(ds) == 1}, logs


def solve(tr, meta, base, fps, roster, context, repairs, images, video, view, flow):
    nodes, offsets, votes, claims, owners, conflicts, patches, panel = context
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
    prior = c.table(base)
    groups = []
    logs = []
    for t, points in votes.items():
        for l, r in itertools.pairwise(sorted(points.items())):
            if not any(l[0] < g < r[0] for g in repairs):
                continue
            reason, path = c.check(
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
            evidence = None
            # Only reconsider an appearance veto after the identity, occupancy,
            # chain and competition checks passed. Recheck every physical bound.
            if (
                flow
                and reason in ("appearance change", "anchor mismatch")
                and r[0] - l[0] <= 14
            ):
                seq = [frames[l[1]["node"]]]
                key = l[1]["node"]
                for _ in range(l[0], r[0]):
                    key = after[key]
                    seq.append(frames[key])
                if any(x.source == "short-gap/0" for x in seq):
                    evidence = verify_path(seq, video, view)
                    if evidence:
                        reason = "pixel tracks"
                        path = seq[1:-1]
            log = {
                "team": t,
                "start": l[1]["frame"],
                "end": r[1]["frame"],
                "reason": reason,
            }
            logs.append(log)
            if not path:
                continue
            repaired = [x.frame for x in path if x.source == "short-gap/0"]
            if not repaired:
                log["reason"] = "unrelated"
                continue
            if not any((f, t) not in prior for f in repaired):
                log["reason"] = "already assigned"
                continue
            group = {}
            for x in path:
                if (x.frame, t) in prior:
                    continue
                row = {
                    "team_number": t,
                    "alliance": roster[t],
                    "source": x.source,
                    "state": "visible",
                    "field_pos": list(x.xy),
                    "slot": f"gap/{t}/{l[0]}",
                    "recovery": True,
                    "direct": False,
                    "continuity_reads": [l[1], r[1]],
                    "mode": reason,
                    "gap_frames": repaired,
                }
                if evidence:
                    row["corner_counts"] = evidence
                if x.frame in repaired:
                    row["gap_body"] = details[x.frame]
                group[x.frame, t] = row
            if group:
                groups.append((group, log))
    while True:
        adds = {k: r for group, _ in groups for k, r in group.items()}
        result = c.reconcile(base, adds, fps)
        tab = c.table(result)
        if adds.keys() <= tab.keys():
            break
        for group, log in groups:
            if not group.keys() <= tab.keys():
                log["reason"] = "reconciliation"
        groups = [(group, log) for group, log in groups if group.keys() <= tab.keys()]
    assert prior.items() <= tab.items()
    result["short_gap"] = result["projection"]
    result["projection"] = base["projection"]
    return result, [dict(x, frame=f) for (f, t), x in sorted(adds.items())], logs


def replay(root, cfg, e, cache, out):
    start = time.monotonic()
    meta, manifest, v, u, files, p, tr, base, stamp = c.load(root, cfg, e)
    m = e["match"]
    fps = manifest["fps"]
    roster = manifest["roster"]
    path = cache / (m + ".npy")
    info = batch.read(path.with_suffix(".json"))
    if (
        info["stamp"] != stamp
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
    for arm in ("control", "bands", "tiles", "corners", "both"):
        repairs, logs = recover(tr, images, cam, arm) if arm != "control" else ({}, [])
        context = (
            nodes,
            offsets,
            votes,
            claims.copy(),
            owners,
            conflicts,
            patches,
            panel,
        )
        result, changes, intervals = solve(
            tr,
            meta,
            base,
            fps,
            roster,
            context,
            repairs,
            images,
            v,
            p["views"]["main"],
            arm == "both",
        )
        folder = out / arm / m
        h.save(folder / "paths.json", result)
        h.save(folder / "changes.json", changes)
        h.save(
            folder / "diagnostics.json",
            {
                "proposals": logs,
                "intervals": intervals,
                "repairs": {tr[i]["frame"]: d for i, d in repairs.items()},
            },
        )
        print(
            m,
            arm,
            len(c.table(result)),
            len(repairs),
            Counter(x["team_number"] for x in changes),
            sum("gap_body" in x for x in changes),
            round(time.monotonic() - start, 2),
            flush=True,
        )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=h.private)
    parser.add_argument("out", type=h.private)
    parser.add_argument("--images", type=h.private)
    a = parser.parse_args()
    root = a.baseline.parent
    cfg = batch.read(a.baseline)
    if cfg["name"] != "continuity-v1" or any(
        h.file_hash(Path(k)) != v for k, v in cfg["artifacts"].items()
    ):
        raise ValueError("Reference changed")
    cv2.setNumThreads(1)
    a.out.mkdir()
    if not a.images:
        extract(root, cfg, a.out / "images")
    for e in batch.read(Path(cfg["plan"])):
        replay(root, cfg, e, a.images or a.out / "images", a.out)


if __name__ == "__main__":
    main()
