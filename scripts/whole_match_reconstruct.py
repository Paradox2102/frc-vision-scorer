"""Offline pixel fusion on short, disjoint windows around detector ticks."""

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
from scripts.hindsight_panel_archive import load_camera
from scripts.whole_match_bumpers import recover
from scripts.whole_match_faces import accepted, inputs, supported
from scripts.whole_match_geometry import with_epochs
from scripts.whole_match_projection import reconcile
from web.field.hindsight import capture

RADIUS = 2


def register(template, search, radius):
    """Reject weak or ambiguous translations, refine a unique peak to subpixel."""
    if template.std() < 10:
        return None
    score = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(score)
    if peak < 0.76 or min(x, y, 2 * radius - x, 2 * radius - y) < 1:
        return None
    yy, xx = np.ogrid[: score.shape[0], : score.shape[1]]
    far = (xx - x) ** 2 + (yy - y) ** 2 > max(4, template.shape[0] * 0.24) ** 2
    if far.any() and score[far].max() > peak - 0.055:
        return None

    def shift(a, b):
        return 0.5 * (b - a) / max(1e-6, 2 * peak - a - b)

    return (
        float(x - radius + shift(score[y, x - 1], score[y, x + 1])),
        float(y - radius + shift(score[y - 1, x], score[y + 1, x])),
        peak,
    )


def fuse(anchor, neighbors):
    """Only the center and distinct registered samples can contribute pixels."""
    keep = [anchor]
    ids = []
    for f, img in neighbors.items():
        if any(np.array_equal(img, prior) for prior in keep):
            continue
        keep.append(img)
        ids.append(f)
    if len(keep) < 3:
        return None
    a = np.stack(keep).astype(np.float32)
    median = np.median(a, axis=0)
    diff = np.abs(a - median).max(axis=3)
    mask = diff < 36
    valid = mask.sum(axis=0) >= 3
    if valid.mean() < 0.7:
        return None
    # A robust mean suppresses isolated occluders. Never fill unsupported pixels.
    avg = (a * mask[..., None]).sum(axis=0) / np.maximum(1, mask.sum(axis=0))[..., None]
    return (
        np.where(valid[..., None], avg, anchor).round().astype(np.uint8),
        ids,
        float(valid.mean()),
    )


def patches(images, center, view, box, rect):
    u, v, w, t = view
    a, b, _c, _d = map(round, box)
    cx, cy, _, ht, angle, W, T = rect
    if min(W, T) < 8:
        return None
    # Rotate every frame into the same local search coordinates before refinement.
    radius = max(6, min(22, round(ht * 0.65)))
    x, y = a + cx, b + cy
    mat = cv2.getRotationMatrix2D((x, y), angle, 1)
    mat[:, 2] += np.array([W / 2 + radius, T / 2 + radius]) - [x, y]
    inv = cv2.invertAffineTransform(mat)
    corners = (
        np.array(
            [
                [0, 0, 1],
                [W + 2 * radius, 0, 1],
                [0, T + 2 * radius, 1],
                [W + 2 * radius, T + 2 * radius, 1],
            ]
        )
        @ inv.T
    )
    if (corners < 1).any() or (corners >= [w - 1, t - 1]).any():
        return None

    def tile(im):
        return cv2.warpAffine(
            im[v : v + t, u : u + w],
            mat,
            (W + 2 * radius, T + 2 * radius),
            flags=cv2.INTER_CUBIC,
        )

    def gray(im):
        return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    r = radius
    mid = tile(images[center])
    anchor = mid[r : r + T, r : r + W]
    target = gray(anchor)
    neighbors = {}
    offsets = {}
    for f, im in images.items():
        if f == center:
            continue
        other = tile(im)
        fit = register(target, gray(other), r)
        if not fit:
            continue
        dx, dy, _peak = fit
        crop = cv2.getRectSubPix(
            other, (W, T), (r + (W - 1) * 0.5 + dx, r + (T - 1) * 0.5 + dy)
        )
        back = register(gray(crop), gray(mid), r)
        if not back or np.hypot(*back[:2]) > 1.2:
            continue
        neighbors[f] = crop
        offsets[f] = [round(z, 4) for z in fit]
    result = fuse(anchor, neighbors)
    if not result:
        return None
    fused, ids, frac = result
    if not min(ids) < center < max(ids):
        return None
    return anchor, fused, {str(i): offsets[i] for i in ids}, round(frac, 4)


def jobs(cfg, e, root):
    m = e["match"]
    base = batch.read(Path(cfg["reference"]) / m / "paths.json")
    _, _, video, _, _, packet, key = inputs(e, root / "target-bumpers/scans")
    c = root / "complementary"
    cache = batch.read(c / "ocr3" / (m + ".json"))
    assert cache["key"] == key and h.file_hash(video) == packet["video"]
    sources = batch.read(c / "verified" / m / "sources.json")
    owned = {(x["frame_num"], r["source"]) for x in base["frames"] for r in x["robots"]}
    skip = {
        r["parent"]
        for r in batch.read(c / "verified" / m / "localized.json")
        + batch.read(Path(cfg["reference"]) / m / "extra.json")
    }
    grid = [x["frame_num"] for x in base["frames"]]
    if min(np.diff(grid)) <= 2 * RADIUS:
        raise ValueError("Overlapping support")
    segments = (
        batch.read(Path(e["panel_epochs"]))["cameras"] if e.get("panel_epochs") else {}
    )
    todo = defaultdict(list)
    for i, z in enumerate(cache["rows"]):
        ref = z["ref"]
        x = packet["reads"][ref]
        f = x["frame"]
        view = x["view"]
        src = sources.get(str(ref))
        if not src or (f, src) in owned or ref in skip:
            continue
        if not any(
            a <= f - RADIUS and f + RADIUS <= b
            for a, b in base["summary"]["processing_ranges"]
        ):
            continue
        if view in segments and not any(
            q["from_frame"] <= f - RADIUS and f + RADIUS < q["until_frame"]
            for q in segments[view]["segments"]
        ):
            continue
        todo[f].append((i, z))
    return video, packet, todo, key


def extract(cfg, e, root, out):
    start = time.monotonic()
    m = e["match"]
    video, p, todo, key = jobs(cfg, e, root)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    rows = []
    images = {}
    chips = {}
    wanted = {n for f in todo for n in range(f - RADIUS, f + RADIUS + 1)}
    try:
        for n in range(max(wanted, default=-1) + 1):
            if not cap.grab():
                raise ValueError("Short recording")
            if n not in wanted:
                continue
            ok, im = cap.retrieve()
            if not ok or cap.get(1) != n + 1:
                raise ValueError("Wrong source frame")
            images[n] = im
            f = n - RADIUS
            if f not in todo:
                continue
            if set(images) != set(range(f - RADIUS, f + RADIUS + 1)):
                raise ValueError("Off grid")
            for i, z in todo[f]:
                x = p["reads"][z["ref"]]
                res = patches(images, f, p["views"][x["view"]], x["box"], z["rect"])
                if not res:
                    continue
                a, b, offsets, valid = res
                if np.array_equal(a, b):
                    continue
                chips[str(len(rows))] = np.stack([a, b])
                rows.append(
                    {
                        "ref": z["ref"],
                        "index": i,
                        "frame": f,
                        "color": x["color"],
                        "offsets": offsets,
                        "valid": valid,
                    }
                )
            images.clear()
    finally:
        cap.release()
    path = out / (m + ".npz")
    np.savez(path, **chips)
    info = {
        "rows": rows,
        "requested": sum(map(len, todo.values())),
        "key": key,
        "roster": p["roster"],
        "digest": h.file_hash(path),
        "seconds": time.monotonic() - start,
    }
    h.save(out / (m + ".json"), info)
    print(m, info["requested"], len(rows), info["seconds"], flush=True)


def main():
    os.umask(0o077)
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("reference", type=h.private)
    a.add_argument("out", type=h.private)
    a.add_argument("--device", default="cpu")
    args = a.parse_args()
    cfg = batch.read(args.reference)
    if cfg["name"] != "localized-ft-v1" or any(
        h.file_hash(Path(k)) != v for k, v in cfg["artifacts"].items()
    ):
        raise ValueError("Wrong reference")
    args.out.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    root = args.reference.parent
    entries = batch.read(Path(cfg["plan"]))
    chips = args.out / "chips"
    chips.mkdir()
    for e in entries:
        extract(cfg, e, root, chips)
    recognize(args.out, args.device)
    for arm in ("center", "fused"):
        for e in entries:
            replay(e, cfg, root, args.out, arm)


def candidates(reads, rows, control, roster):
    """Abstain on conflicting high-confidence raw identities across arms."""

    strong = defaultdict(set)
    for a, b in zip(rows, control, strict=True):
        if (
            any(a[k] != b[k] for k in ("ref", "index", "frame", "offsets"))
            or reads[a["ref"]]["frame"] != a["frame"]
        ):
            raise ValueError("Mismatched crops")
        for x in (a, b):
            if x["text"] in roster and x["p"] >= 0.95:
                strong[x["ref"]].add(x["text"])
    return {
        x["parent"]: x
        for x in accepted(reads, rows, roster)
        if len(strong[x["parent"]]) == 1
    }


def recognize(R, device):
    from web.students.digit_reader import DigitReader
    from web.students.paths import MODELS

    ck = MODELS / "s1_digits.pt"
    reader = DigitReader(ck, device, batch=48)
    for file in sorted((R / "chips").glob("*.json")):
        info = batch.read(file)
        path = file.with_suffix(".npz")
        assert info["digest"] == h.file_hash(path)
        for arm, k in enumerate(["center", "fused"]):
            t = time.monotonic()
            pred = []
            rows = info["rows"]
            with np.load(path) as chips:
                for j in range(0, len(rows), 192):
                    group = rows[j : j + 192]
                    ans = reader.read(
                        [chips[str(j + i)][arm] for i in range(len(group))],
                        [info["roster"]] * len(group),
                        [x["color"] for x in group],
                    )
                    pred.extend(
                        dict(r, text=a["read"], p=a["p"], team=a["team"])
                        for r, a in zip(group, ans, strict=True)
                    )
            h.save(
                R / k / file.name,
                {
                    "rows": pred,
                    "reader": h.file_hash(ck),
                    "key": info["key"],
                    "digest": info["digest"],
                    "seconds": time.monotonic() - t,
                },
            )
            print(file, k, len(pred), time.monotonic() - t, flush=True)


def table(o):
    return {
        (f["frame_num"], r["team_number"]): r for f in o["frames"] for r in f["robots"]
    }


def replay(e, pinned, H, R, arm):
    C = H / "complementary"
    D = R / arm
    out = D / "final"
    start = time.monotonic()
    m = e["match"]
    meta, manifest, v, u, files, p, key = inputs(e, H / "target-bumpers/scans")
    roster = manifest["roster"]
    fps = manifest["fps"]
    cache = C / "ocr3" / (m + ".json")
    data = batch.read(cache)
    ft = batch.read(D / (m + ".json"))
    other = batch.read(R / ("center" if D.name == "fused" else "fused") / (m + ".json"))
    assert (
        data["key"] == ft["key"] == other["key"] == key
        and p["weights"][1] == ft["reader"] == other["reader"]
    )
    assert ft["digest"] == other["digest"] == h.file_hash(R / "chips" / (m + ".npz"))
    rows = data["rows"]
    orig = {x["parent"]: x for x in accepted(p["reads"], rows, roster)}
    assert list(orig.values()) == batch.read(C / "verified" / m / "localized.json")

    changed = candidates(p["reads"], ft["rows"], other["rows"], roster)
    base = batch.read(Path(pinned["reference"]) / m / "paths.json")
    old = table(base)
    prev = batch.read(Path(pinned["reference"]) / m / "extra.json")
    assert all(x["text"] == x["team"] and x["p"] >= 0.95 for x in prev)

    no_repeat = {
        r["ref"]
        for r in rows
        if r["team"] and r["team"] == r["text"] and r["p"] >= 0.95
    }
    no_repeat.update(r["parent"] for r in prev)
    extra = [r for j, r in changed.items() if j not in no_repeat]
    p["reads"].extend(orig.values())
    p["reads"].extend(prev)
    bound = len(p["reads"])
    p["reads"].extend(extra)
    _, bundle = capture.load_bundle(files["capture"].parent)
    trace = wm.captured_trace(manifest, bundle, batch.read(files["job"]), meta, v)
    if e.get("panel_epochs"):
        meta = with_epochs(
            meta, batch.read(Path(e["panel_epochs"])), m, manifest["video_sha256"]
        )
    projected = wm.project(m, meta, p, roster, v, u, fps)
    cameras = {}

    def camera(r):
        k = r["view"], r["epoch"]
        if k not in cameras:
            cameras[k] = load_camera(m.split("_")[0], *k, p["views"][k[0]], uploads=u)
        return cameras[k]

    def paired(*args):
        for t, path, a, b in supported(*args, cross=True, localized=True):
            if a["new"] or b["new"]:
                yield t, path, a, b

    candidate, details = recover(
        base,
        meta,
        trace,
        roster,
        fps,
        projected,
        p["reads"],
        bound,
        camera,
        {x["frame"] for x in trace},
        pairer=paired,
        native_floor=0.95,
    )
    cand = table(candidate)
    additions = {k: row for k, row in cand.items() if k not in old}
    result = reconcile(base, additions, fps)
    result["reconstruction"] = dict(
        candidate["rescan"], arm=D.name, boundary=bound, reader=ft["reader"]
    )
    result["projection"] = base["projection"]
    tab = table(result)
    assert old.items() <= tab.items() and tab.keys() - old.keys() == additions.keys()
    for (f, t), r in additions.items():
        a, b = r["rescan_evidence"]
        assert a["frame"] + 2 * RADIUS < b["frame"] and max(a["ref"], b["ref"]) >= bound
        assert all(p["reads"][q["ref"]]["text"] == t for q in (a, b))
    print(
        "guarded",
        m,
        len(tab),
        sum(r["state"] == "visible" for r in tab.values()),
        Counter(t for f, t in additions),
        len(extra),
        candidate["rescan"].get("pairs"),
        "seconds",
        time.monotonic() - start,
        flush=True,
    )
    h.save(out / m / "paths.json", result)
    h.save(
        out / m / "extra.json",
        [dict(r, source=details.get(bound + i)) for i, r in enumerate(extra)],
    )


if __name__ == "__main__":
    main()
