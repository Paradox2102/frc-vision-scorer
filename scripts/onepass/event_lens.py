"""One lens for an event, many camera positions: fit the warp of a broadcast camera from all its matches together.

    python -m scripts.onepass.event_lens gather VIDEOS OUT.pkl VIEW X,Y,W,H MATCH ...
    python -m scripts.onepass.event_lens fit OUT.pkl LENS.json

A single match cannot tell warp from camera position, and a too simple lens hides its error in both. Cameras get nudged
between matches, so together the matches show the tags on many parts of the same lens. Each tag corner is kept out of one
of five fits, and those corners give the honest error.
"""

import json
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

cv2.setNumThreads(1)


def gather(videos, out, view, crop, keys):
    from scripts.onepass import few_tags as ft
    from web.field import auto_calibrate as ac
    from web.field import season
    from web.field.field_model import FieldModel

    out = Path(out)
    store = pickle.loads(out.read_bytes()) if out.exists() else {}
    crop = tuple(int(v) for v in crop.split(","))
    for key in keys:
        if (key, view) in store:
            continue
        fm = FieldModel.load(season.season_for_event(key.split("_")[0]).tag_layout)
        image = ac.median_frame(Path(videos) / f"{key}.mp4", crop, 18.0, 150.0, n=25)
        tags, mirrored = located(ft, image, fm), False
        if len(tags) < 4:  # hardly anything found: perhaps the feed is mirrored
            other = located(ft, image[:, ::-1].copy(), fm)
            if len(other) > len(tags):
                tags, mirrored = other, True
        store[key, view] = {"mirrored": mirrored, "size": image.shape[1::-1], "crop": crop, "season": fm.season, "tags": tags}
        print(key, view, len(tags), "tags", "mirrored" if mirrored else "", flush=True)
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        latest = pickle.loads(out.read_bytes()) if out.exists() else {}
        tmp.write_bytes(pickle.dumps({**latest, **{(key, view): store[key, view]}}))
        tmp.replace(out)


def located(ft, image, fm):
    """{tag: corners} read or matched in one clean picture."""
    tags = ft.readable(image, set(fm.tags))
    rough = ft.landmark_start(image, fm.season) if len(tags) < 5 else None
    calibration, report = ft.solve(image, fm, starts=[rough] if rough is not None else [])
    if calibration is None:
        return tags
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    p = ft.packed(calibration, image.shape[1::-1])
    for i, (c, area) in ft.expected(p, fm, image.shape[1::-1]).items():
        if i in report.get("found", {}):
            likeness, corners = ft.seek(i, c, grey)
            if likeness > ft.FOUND and ft.is_tag(i, corners, grey, fm.tags):
                tags[i] = corners
    return tags


def unpack(q, terms):
    """focal, centre x and y as offsets, then up to five warp terms k1 k2 p1 p2 k3."""
    d = np.zeros(5)
    d[list(terms)] = q[3:3 + len(terms)]
    return q[0], q[1], q[2], d


def fit(rows, size, terms=(0, 1, 4), keep=None):
    """Returns (shared lens, poses, cost function). ``rows`` = [(world [4n,3], image [4n,2])]. ``keep`` masks corners."""
    n, k = len(rows), 3 + len(terms)
    first = [900.0 * size[0] / 1300, 0, 0, *([0.0] * len(terms))]
    starts = []
    for world, image in rows:
        best = None
        for f in (0.5, 0.65, 0.85, 1.1):
            K = np.array([[size[0] * f, 0, size[0] / 2], [0, size[0] * f, size[1] / 2], [0, 0, 1.0]])
            ok, r, t = cv2.solvePnP(world, image, K, None, flags=cv2.SOLVEPNP_SQPNP)
            if ok:
                e = np.abs(cv2.projectPoints(world, r, t, K, None)[0][:, 0] - image).mean()
                if best is None or e < best[0]:
                    best = e, f, np.r_[r.ravel(), t.ravel()]
        starts.append(best)
    first[0] = size[0] * float(np.median([s[1] for s in starts]))
    x0 = np.concatenate([first, *(s[2] for s in starts)])
    keep = keep or [np.ones(len(w), bool) for w, _ in rows]

    def miss(x, j):
        f, cx, cy, d = unpack(x[:k], terms)
        K = np.array([[f, 0, size[0] / 2 + cx], [0, f, size[1] / 2 + cy], [0, 0, 1.0]])
        pose = x[k + 6 * j:k + 6 * j + 6]
        return cv2.projectPoints(rows[j][0], pose[:3], pose[3:], K, d)[0][:, 0] - rows[j][1]

    def cost(x):
        out = [(miss(x, j) * keep[j][:, None]).ravel() for j in range(n)]
        weak = np.r_[x[1] / 150, x[2] / 150, x[3:k] / 1.5]  # only stops a runaway
        return np.concatenate([*out, weak])

    m = sum(2 * len(w) for w, _ in rows)
    spots = lil_matrix((m + 2 + len(terms), len(x0)), dtype=int)
    row = 0
    for j, (w, _) in enumerate(rows):
        spots[row:row + 2 * len(w), :k] = 1
        spots[row:row + 2 * len(w), k + 6 * j:k + 6 * j + 6] = 1
        row += 2 * len(w)
    for i in range(2 + len(terms)):
        spots[m + i, 1 + i] = 1
    r = least_squares(cost, x0, jac_sparsity=spots, loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=200)
    return r.x[:k], r.x[k:].reshape(n, 6), lambda j: miss(r.x, j)


def main():
    if sys.argv[1] == "gather":
        gather(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6:])
        sys.stdout.flush()
        os._exit(0)
    from web.field.field_model import FieldModel

    store = pickle.loads(Path(sys.argv[2]).read_bytes())
    result = {}
    for view in sorted({v for _, v in store}):
        items = [(key, d) for (key, v), d in sorted(store.items()) if v == view and len(d["tags"]) >= 4]
        fm, size = FieldModel.load(items[0][1]["season"]), items[0][1]["size"]
        rows = [(np.concatenate([fm.tag_corners_3d(i) for i in sorted(d["tags"])]), np.concatenate([d["tags"][i] for i in sorted(d["tags"])])) for _, d in items]
        print(view, len(rows), "matches,", sum(len(w) // 4 for w, _ in rows), "tags")
        rng, scores = np.random.default_rng(2102), {}
        fold = [rng.integers(0, 5, len(w) // 4) for w, _ in rows]
        for name, terms in (("k1", (0,)), ("k1 k2", (0, 1)), ("k1 k2 k3", (0, 1, 4)), ("k1 k2 k3 and tilt", (0, 1, 2, 3, 4))):
            out = []
            for part in range(5):
                keep = [np.repeat(f != part, 4) for f in fold]
                if min(k.sum() for k in keep) < 12:
                    keep = [k if k.sum() >= 12 else np.ones(len(k), bool) for k in keep]
                _, _, miss = fit(rows, size, terms, keep)
                out += [np.linalg.norm(miss(j)[~keep[j]], axis=1) for j in range(len(rows)) if (~keep[j]).any()]
            e = np.concatenate(out)
            scores[name] = float(np.median(e)), float(np.percentile(e, 90))
            print(f"   {name:20} corners not used in the fit: median {scores[name][0]:.2f} px, 90% {scores[name][1]:.2f} px")
        best = min(scores, key=lambda n: scores[n][1])
        terms = {"k1": (0,), "k1 k2": (0, 1), "k1 k2 k3": (0, 1, 4), "k1 k2 k3 and tilt": (0, 1, 2, 3, 4)}[best]
        q, poses, miss = fit(rows, size, terms)
        f, cx, cy, d = unpack(q, terms)
        result[view] = {"model": best, "size": list(size), "K": [[f, 0, size[0] / 2 + cx], [0, f, size[1] / 2 + cy], [0, 0, 1]], "D": d.tolist(), "score": scores[best],
                        "poses": {key: p.tolist() for (key, _), p in zip(items, poses, strict=True)}}
        print("   chosen", best, "focal", round(f), "centre", [round(size[0] / 2 + cx), round(size[1] / 2 + cy)], "warp", np.round(d, 3).tolist())
    Path(sys.argv[3]).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
