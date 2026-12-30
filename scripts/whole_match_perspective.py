"""Offline long-window projective registration for localized bumper digits."""

import argparse
import os
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from scripts import hindsight as h
from scripts import whole_match as wm
from scripts import whole_match_batch as batch
from scripts import whole_match_reconstruct as short
from scripts.hindsight_panel_archive import load_camera
from scripts.whole_match_bumpers import recover
from scripts.whole_match_faces import accepted, inputs, supported
from scripts.whole_match_geometry import with_epochs
from scripts.whole_match_projection import reconcile
from web.field.hindsight import capture

SPAN = 10


def geometry(H, w, t):
    if H is None or not np.isfinite(H).all():
        return False
    corners = np.float32([[0, 0], [w, 0], [w, t], [0, t]])
    q = cv2.perspectiveTransform(corners[None], H)[0]
    delta = q - corners
    return (
        np.max(np.linalg.norm(delta - delta.mean(0), axis=1)) <= max(2.5, 0.24 * t)
        and 0.72 < cv2.contourArea(q, oriented=True) / (w * t) < 1.35
        and cv2.isContourConvex(q)
    )


def transform(target, search, r, points):
    fit = short.register(target, search, r)
    if not fit:
        return None
    dx, dy, peak = fit
    t, w = target.shape
    # Track local texture about the coarse translation. Fit a single plane.
    offs = np.float32([dx + r, dy + r])
    x, y = map(round, offs)
    b = search[y : y + t, x : x + w]
    opts = {"winSize": (9, 9), "maxLevel": 0, "criteria": (3, 10, 0.02)}
    dst, ok, _ = cv2.calcOpticalFlowPyrLK(target, b, points, None, **opts)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, target, dst, None, **opts)
    good = (
        (ok.ravel() > 0)
        & (ok2.ravel() > 0)
        & (np.linalg.norm(back - points, axis=1) < 0.75)
    )
    if good.sum() < 7:
        return None
    src = points[good]
    mat, mask = cv2.findHomography(
        src, dst[good] + np.float32([x, y]), cv2.RANSAC, 1.0, maxIters=40
    )
    if not geometry(mat, w, t) or mask.mean() < 0.75:
        return None
    hull = cv2.convexHull(src[mask.ravel() > 0])
    if cv2.contourArea(hull) < 0.17 * t * w:
        return None
    mid = np.float32([[[w / 2, t / 2]]])
    if np.linalg.norm(cv2.perspectiveTransform(mid, mat) - mid - offs) > 1.25:
        return None
    return mat, peak


def select(scores, center):
    ranked = sorted(scores, key=lambda n: (-scores[n], abs(n - center), n))
    first = [
        next((n for n in ranked if (n - center) * sign > 0), None) for sign in [-1, 1]
    ]
    if None in first:
        return []
    return (first + [n for n in ranked if n not in first])[:6]


def patches(images, center, view, box, rect):
    u, v, w, t = view
    a, b = map(round, box[:2])
    cx, cy, _, ht, angle, W, T = rect
    if min(W, T) < 10:
        return None
    r = max(10, min(32, round(ht * 1.1)))
    x, y = a + cx, b + cy
    mat = cv2.getRotationMatrix2D((x, y), angle, 1)
    mat[:, 2] += np.array([W / 2 + r, T / 2 + r]) - [x, y]
    inv = cv2.invertAffineTransform(mat)
    corners = (
        np.array(
            [[0, 0, 1], [W + 2 * r, 0, 1], [0, T + 2 * r, 1], [W + 2 * r, T + 2 * r, 1]]
        )
        @ inv.T
    )
    if (corners < 2).any() or (corners >= [w - 2, t - 2]).any():
        return None

    def tile(im):
        return cv2.warpAffine(
            im[v : v + t, u : u + w], mat, (W + 2 * r, T + 2 * r), flags=cv2.INTER_CUBIC
        )

    def gray(im):
        return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    anchor = tile(images[center])[r : r + T, r : r + W]
    target = gray(anchor)
    pts = cv2.goodFeaturesToTrack(target, 36, 0.015, 2)
    if pts is None or len(pts) < 7:
        return None
    pts = pts.reshape(-1, 2)

    def sharp(z):
        return cv2.Laplacian(z, cv2.CV_32F).var()

    sharp0 = max(1, sharp(target))
    crops = {}
    scores = {}
    audit = {}
    for n, img in images.items():
        if (n - center) % 6 == 0:
            continue
        other = tile(img)
        fit = transform(target, gray(other), r, pts)
        if not fit:
            continue
        H, peak = fit
        crop = cv2.warpPerspective(
            other, H, (W, T), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
        )
        z = gray(crop)
        corr = float(cv2.matchTemplate(z, target, cv2.TM_CCOEFF_NORMED)[0, 0])
        quality = float(sharp(z) / sharp0)
        if (
            corr < max(0.8, peak - 0.025)
            or quality < 0.50
            or np.array_equal(crop, anchor)
        ):
            continue
        scores[n] = corr + 0.12 * min(quality, 1.6) - 0.003 * abs(n - center)
        crops[n] = crop
        audit[n] = {
            "score": round(scores[n], 4),
            "corr": round(corr, 4),
            "H": H.round(6).tolist(),
        }
    ids = select(scores, center)
    if not any(abs(n - center) > 2 for n in ids):
        return None
    res = short.fuse(anchor, {n: crops[n] for n in ids})
    if not res:
        return None
    fused, kept, valid = res
    if not min(kept) < center < max(kept) or not any(abs(n - center) > 2 for n in kept):
        return None
    return anchor, fused, {str(n): audit[n] for n in kept}, round(valid, 4)


def extract(cfg, e, root, out):
    start = time.monotonic()
    m = e["match"]
    video, p, todo, key = short.jobs(cfg, e, root)
    base = batch.read(Path(cfg["reference"]) / m / "paths.json")
    skip = {
        x["parent"]
        for x in batch.read(
            Path(batch.read(Path(cfg["previous"]))["reference"]) / m / "extra.json"
        )
    }
    seg = (
        batch.read(Path(e["panel_epochs"]))["cameras"] if e.get("panel_epochs") else {}
    )

    def eligible(f, z):
        view = p["reads"][z["ref"]]["view"]
        return (
            z["ref"] not in skip
            and any(
                a <= f - SPAN and f + SPAN <= b
                for a, b in base["summary"]["processing_ranges"]
            )
            and (
                view not in seg
                or any(
                    q["from_frame"] <= f - SPAN and f + SPAN < q["until_frame"]
                    for q in seg[view]["segments"]
                )
            )
        )

    todo = {
        f: [(i, z) for i, z in group if eligible(f, z)] for f, group in todo.items()
    }
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    rows = []
    images = {}
    chips = {}
    wanted = {n for f in todo for n in range(f - SPAN, f + SPAN + 1)}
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
            f = n - SPAN
            if f not in todo:
                continue
            images = {g: a for g, a in images.items() if g >= f - SPAN}
            assert len(images) == 2 * SPAN + 1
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


def prepare(root, out, device):
    cfg = batch.read(root / "experimental-baseline.json")
    if cfg["name"] != "reconstruction-v1" or any(
        h.file_hash(Path(k)) != v for k, v in cfg["artifacts"].items()
    ):
        raise ValueError("Reference changed")
    (out / "chips").mkdir(parents=True)
    cv2.setNumThreads(1)
    for e in batch.read(Path(cfg["plan"])):
        extract(cfg, e, root, out / "chips")
    short.recognize(out, device)


def independent(a, b, support):
    left = support.get(a["ref"], {a["frame"]})
    right = support.get(b["ref"], {b["frame"]})
    return a["frame"] < b["frame"] and left.isdisjoint(right)


def support_sets(records, rows, boundary):
    result = {}
    for j, x in enumerate(records):
        chip = rows[x["face"]]
        if chip["ref"] != x["parent"] or chip["frame"] != x["frame"]:
            raise ValueError("Stale reconstruction evidence")
        result[boundary + j] = {x["frame"], *map(int, chip["offsets"])}
    return result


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

    changed = short.candidates(p["reads"], ft["rows"], other["rows"], roster)
    base = batch.read(Path(pinned["reference"]) / m / "paths.json")
    old = short.table(base)
    earlier = batch.read(Path(pinned["previous"]))
    localized = batch.read(Path(earlier["reference"]) / m / "extra.json")
    frozen = Path(pinned["reference"])
    prior = batch.read(frozen / m / "extra.json")
    prior_predictions = batch.read(frozen.parent / (m + ".json"))["rows"]
    prev = localized + prior
    assert all(x["text"] == x["team"] and x["p"] >= 0.95 for x in prev)

    no_repeat = {
        r["ref"]
        for r in rows
        if r["team"] and r["team"] == r["text"] and r["p"] >= 0.95
    }
    no_repeat.update(r["parent"] for r in prev)
    extra = [r for j, r in changed.items() if j not in no_repeat]
    p["reads"].extend(orig.values())
    p["reads"].extend(localized)
    assert len(p["reads"]) == base["reconstruction"]["boundary"]
    support = support_sets(prior, prior_predictions, len(p["reads"]))
    p["reads"].extend(prior)
    bound = len(p["reads"])
    if arm == "fused":
        support.update(support_sets(extra, ft["rows"], bound))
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
            if (a["new"] or b["new"]) and independent(a, b, support):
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
    cand = short.table(candidate)
    additions = {k: row for k, row in cand.items() if k not in old}
    result = reconcile(base, additions, fps)
    result["perspective"] = dict(
        candidate["rescan"], arm=D.name, boundary=bound, reader=ft["reader"]
    )
    result["projection"] = base["projection"]
    tab = short.table(result)
    assert old.items() <= tab.items() and tab.keys() - old.keys() == additions.keys()
    for (f, t), r in additions.items():
        a, b = r["rescan_evidence"]
        assert independent(a, b, support) and max(a["ref"], b["ref"]) >= bound
        assert all(p["reads"][q["ref"]]["text"] == t for q in (a, b))
    h.save(out / m / "support.json", {str(k): sorted(v) for k, v in support.items()})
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


def solve(root, out):
    cfg = batch.read(root / "experimental-baseline.json")
    if cfg["name"] != "reconstruction-v1" or any(
        h.file_hash(Path(k)) != v for k, v in cfg["artifacts"].items()
    ):
        raise ValueError("Reference changed")
    for arm in ("center", "fused"):
        if (out / arm / "final").exists():
            raise FileExistsError(arm)
        for e in batch.read(Path(cfg["plan"])):
            replay(e, cfg, root, out, arm)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=h.private)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--from-reads", action="store_true")
    args = parser.parse_args()
    if not args.from_reads:
        prepare(args.root, args.out, args.device)
    solve(args.root, args.out)


if __name__ == "__main__":
    main()
