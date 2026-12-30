"""Opt-in stationary recovery on measured detections in a fixed main camera."""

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
from scripts.whole_match_bumpers import associate
from scripts.whole_match_digits import permitted
from scripts.whole_match_projection import reconcile
from scripts.whole_match_rescan import SEARCH, window
from web.field.hindsight import capture
from web.field.hindsight.participation import POSITION_TOLERANCE
from web.field.hindsight.weighted import MAX_AGE, PAIR_WINDOW_S, links
from web.field.hindsight.whole_match import observations


def overlap(a, b):
    x, y, r, d = a
    u, v, w, z = b
    inter = max(0, min(r, w) - max(x, u)) * max(0, min(d, z) - max(y, v))
    return inter / max(1, (r - x) * (d - y) + (w - u) * (z - v) - inter)


def appearance(ref, background, img, side):
    """Only pixels unlike the nominally unoccupied field vote, in both body and bumper."""
    ref = ref.astype(np.float32)
    img = img.astype(np.float32)
    mask = np.max(abs(ref - background), axis=2) >= 32
    y = int(0.60 * len(mask))
    ch = 0 if side == "blue" else 2

    def color(a):
        return (a[:, :, ch] - a[:, :, 2 - ch] > 20) & (a[:, :, ch] - a[:, :, 1] > 7)

    band = mask[y:] & color(ref)[y:]
    if band.mean() < 0.06 or mask[:y].mean() < 0.20:
        return None
    if color(img)[y:][band].mean() < 0.70:
        return None
    scores = []
    for region in (slice(0, y), slice(y, None)):
        m = mask[region]
        a = ref[region][m]
        b = img[region][m]
        if abs(a - b).mean() > 23:
            return None
        a = a - a.mean(0)
        b = b - b.mean(0)
        scores.append(
            float((a * b).sum() / max(1.0, np.sqrt((a * a).sum() * (b * b).sum())))
        )
    return min(scores)


def read_images(video, requests, origin):
    """Decode each requested frame once, retaining only requested patches."""
    out = {}
    if not requests:
        return out
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        prev = -1
        for f in sorted(requests):
            if f - prev > 180:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, f):
                    raise ValueError("Failed seek")
                prev = f - 1
            for _ in range(f - prev):
                if not cap.grab():
                    raise ValueError("Short recording")
            ok, image = cap.retrieve()
            if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != f + 1:
                raise ValueError("Bad frame alignment")
            prev = f
            u, v = origin
            for box in requests[f]:
                x, y, r, b = box
                patch = image[v + y : v + b, u + x : u + r]
                if patch.shape[:2] != (b - y, r - x):
                    raise ValueError("Out of bounds")
                out[f, box] = cv2.GaussianBlur(
                    cv2.resize(patch, (80, 80), interpolation=cv2.INTER_AREA), (3, 3), 0
                )
    finally:
        cap.release()
    return out


def recover(base, meta, trace, roster, fps, projected, packet, video, age=MAX_AGE):
    if not 0 <= age <= MAX_AGE:
        raise ValueError("Invalid support lifetime")
    frames = base["frames"]
    grid = [x["frame_num"] for x in frames]
    clock = np.asarray(grid) / fps
    periods = np.searchsorted(
        [b for _, b in base["summary"]["processing_ranges"]], grid
    )
    nodes = []
    offsets = [0]
    boxes = {}
    locked = {}
    votes = defaultdict(dict)
    claims = defaultdict(set)
    sightings = defaultdict(set)
    blocked = set()
    stats = Counter()
    for i, (frame, update, f) in enumerate(
        zip(meta["frames"], trace, grid, strict=True)
    ):
        if frame["frame_num"] != f or update["frame"] != f:
            raise ValueError("Grid mismatch")
        ns = observations(frame, update, meta["summary"]["output_center_push"], [])
        start = len(nodes)
        nodes.extend(ns)
        offsets.append(len(nodes))
        for q in frames[i]["robots"]:
            locked[i, q["team_number"]] = q
        for j, d in enumerate(update["fused"]):
            if d["has_main_box"] and d["color"] in ("red", "blue"):
                boxes[start + j] = tuple(map(int, d["main_box"]))
        for r in projected.get(f, []):
            raw = packet["reads"][r["ref"]]
            if raw["confidence"] < 0.5:
                continue
            t = r["team"]
            j = associate(r, ns, None, raw["box"]) if r["view"] == "main" else None
            key = None if j is None else start + j
            if raw["text"] in roster and raw["text"] != t:
                blocked.add((i, raw["text"]))
                if t:
                    blocked.add((i, t))
            if t and key is not None:
                claims[key].add(t)
            if not t or not r["exact"] or raw["text"] != t or raw["p"] < 0.95:
                continue
            if r["view"] != "main":
                candidates = [
                    start + k
                    for k, n in enumerate(ns)
                    if dist(r["xy"], n.xy) <= POSITION_TOLERANCE
                    and n.color == roster[t]
                ]
                if len(candidates) == 1:
                    claims[candidates[0]].add(t)
                    sightings[i, t].add(candidates[0])
                else:
                    blocked.add((i, t))
                continue
            if key not in boxes or nodes[key].color != roster[t]:
                blocked.add((i, t))
                continue
            x, y, u, v = raw["box"]
            l, b, w, d = boxes[key]
            if not (l <= (x + u) / 2 <= w and b <= (y + v) / 2 <= d):
                blocked.add((i, t))
                continue
            votes[i, t].setdefault(key, r["ref"])
    ix = np.repeat(np.arange(len(grid)), np.diff(offsets))
    before, after = links(nodes, offsets, clock, periods)

    def clear(j, t, anchor):
        i = ix[j]
        n = nodes[j]
        old = locked.get((i, t))
        if j not in boxes or n.color != roster[t] or not permitted(base, t, grid[i]):
            return False
        if (
            (i, t) in blocked
            or sightings.get((i, t), set()) - {j}
            or set(votes.get((i, t), {})) - {j}
            or claims[j] - {t}
        ):
            return False
        if old and old["source"] != n.source:
            return False
        if any(
            r["team_number"] != t
            and (
                r["source"] == n.source
                or dist(r["field_pos"], n.xy) <= POSITION_TOLERANCE
            )
            for r in frames[i]["robots"]
        ):
            return False
        if (
            dist(n.xy, nodes[anchor].xy) > 0.18
            or overlap(boxes[anchor], boxes[j]) < 0.80
        ):
            return False
        return not any(
            k != j
            and (
                dist(nodes[k].xy, n.xy) < 0.85
                or (k in boxes and overlap(boxes[k], boxes[j]) > 0.15)
            )
            for k in range(offsets[i], offsets[i + 1])
        )

    requests = defaultdict(set)
    groups = []
    for (i, t), v in votes.items():
        if len(v) != 1:
            continue
        j = next(iter(v))
        if not clear(j, t, j):
            continue
        chain = [j]
        k = after.get(j)
        while (
            k is not None
            and clock[ix[k]] - clock[i] <= PAIR_WINDOW_S + 1e-8
            and clear(k, t, j)
        ):
            chain.append(k)
            if clock[ix[k]] - clock[i] >= 0.5 - 1e-8 and k in votes.get((ix[k], t), {}):
                break
            k = after.get(k)
        else:
            continue
        stats["pairs"] += 1
        sides = []
        for edges, a in ((before, j), (after, k)):
            side = []
            q = edges.get(a)
            while (
                q is not None
                and abs(clock[ix[q]] - clock[ix[a]]) <= age + 1e-8
                and clear(q, t, j)
            ):
                side.append(q)
                q = edges.get(q)
            sides.append(side)
        seq = chain + sides[0] + sides[1]
        if all((ix[q], t) in locked for q in seq):
            continue
        box = boxes[j]
        bg = []
        for z in range(0, len(grid), max(1, round(fps / 3))):
            if periods[z] != periods[i] or abs(clock[z] - clock[i]) < 6:
                continue
            if not any(
                d["has_main_box"] and overlap(box, d["main_box"]) > 0.02
                for d in trace[z]["fused"]
            ):
                bg.append(grid[z])
        if len(bg) < 5:
            stats["no_background"] += 1
            continue
        bg = [bg[z] for z in np.linspace(0, len(bg) - 1, 5, dtype=int)]
        for f in bg + [grid[ix[q]] for q in seq]:
            requests[f].add(box)
        groups.append((t, chain, sides, box, bg))
    images = read_images(video, requests, packet["views"]["main"][:2])
    offers = defaultdict(dict)
    for t, chain, sides, box, bg in groups:
        a, b = chain[0], chain[-1]
        background = np.median([images[f, box] for f in bg], axis=0)
        left, right = grid[ix[a]], grid[ix[b]]
        refs = {left: images[left, box], right: images[right, box]}
        scores = {}

        def matches(j, refs=refs, background=background, box=box, t=t, scores=scores):
            # Do not compare a reference to itself. Never replace a reference
            # with a propagated frame. A background or bumper failure is final.
            f = grid[ix[j]]
            values = [
                appearance(ref, background, images[f, box], roster[t])
                for g, ref in refs.items()
                if f != g
            ]
            if None in values or min(values) < 0.65:
                return False
            scores[j] = sum(values) / len(values)
            return scores[j] >= 0.75

        if not all(matches(j) for j in chain):
            stats["rejected_visual_pair"] += 1
            continue
        accepted = list(chain)
        for side in sides:
            for j in side:
                if not matches(j):
                    stats["visual_stop"] += 1
                    break
                accepted.append(j)
        for j in accepted:
            i = ix[j]
            f = grid[i]
            if (i, t) in locked:
                continue
            delta = max(left - f, f - right, 0) / fps
            ev = {
                "frames": [left, right],
                "refs": [votes[ix[q], t][q] for q in (a, b)],
                "age_s": round(delta, 4),
                "similarity": round(scores[j], 4),
                "offset_m": round(dist(nodes[j].xy, nodes[a].xy), 4),
                "background": bg,
            }
            g = offers[f, t]
            if j not in g or g[j]["age_s"] > ev["age_s"]:
                g[j] = ev
    proposals = {}
    for (f, t), g in offers.items():
        if len(g) != 1:
            stats["ambiguous"] += 1
            continue
        j, ev = next(iter(g.items()))
        proposals[f, t] = {
            "team_number": t,
            "alliance": roster[t],
            "source": nodes[j].source,
            "field_pos": list(nodes[j].xy),
            "state": "visible",
            "recovery": True,
            "direct": False,
            "slot": f"stationary/{t}/{f}",
            "stationary_evidence": ev,
        }
    result = reconcile(base, proposals, fps)
    result["stationary"] = dict(
        result["projection"],
        **stats,
        decoded_frames=len(requests),
        pairs_with_gaps=len(groups),
    )
    result["projection"] = base["projection"]
    return result


def run(entry, base, scans, age, tokens=None, partial_only=False):
    from scripts.whole_match_geometry import with_epochs

    meta, manifest, video, _, uploads, files, pr = batch.inputs(
        entry, batch.source_revision()
    )
    _, bundle = capture.load_bundle(files["capture"].parent)
    trace = wm.captured_trace(manifest, bundle, batch.read(files["job"]), meta, video)
    m = entry["match"]
    packet = batch.read(files["reads"])
    grid = [x["frame"] for x in trace]
    wm.validate_native_grid(packet, grid)
    if entry.get("panel_epochs"):
        meta = with_epochs(
            meta, batch.read(Path(entry["panel_epochs"])), m, manifest["video_sha256"]
        )
    if tokens:
        from scripts import whole_match_digits as digits
        from scripts import whole_match_partial as partial
        from scripts.whole_match_geometry import adjust

        raw, _ = digits.load_tokens(
            tokens / (m + ".npz"), pr["hashes"]["reads"], packet
        )
        if len(raw) != sum(
            x["confidence"] >= 0.5 and x["color"] in ("red", "blue")
            for x in packet["reads"]
        ):
            raise ValueError("Unreproduced scan")
        projected = wm.project(
            m, meta, packet, manifest["roster"], video, uploads, manifest["fps"]
        )
        projected, _, _ = adjust(meta, trace, projected, packet, uploads, m)
        base = partial.run(
            base,
            meta,
            trace,
            manifest["roster"],
            manifest["fps"],
            projected,
            packet,
            raw,
        )
        if partial_only:
            return base
    extras = []
    if scans and (scans / (m + ".json")).is_file():
        scan = batch.read(scans / (m + ".json"))
        expected = window(
            grid, set(scan["targets"]), meta["summary"]["processing_ranges"]
        )
        if (
            scan["scan"] != pr["hashes"]["reads"]
            or scan["match"] != m
            or scan["grid"] != expected
            or scan["search"] != SEARCH
            or not {x["frame"] for x in scan["reads"]} <= set(expected)
        ):
            raise ValueError("Mismatched scan")
        extras = scan["reads"]
    packet = dict(packet, reads=packet["reads"] + extras)
    proj = wm.project(
        m, meta, packet, manifest["roster"], video, uploads, manifest["fps"]
    )
    return recover(
        base, meta, trace, manifest["roster"], manifest["fps"], proj, packet, video, age
    )


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=h.private)
    p.add_argument("--out", type=h.private, required=True)
    p.add_argument("--scans", type=h.private)
    p.add_argument("--age", type=float, default=MAX_AGE)
    p.add_argument(
        "--tokens",
        type=h.private,
        help="Include variable-length alignment from matching native PARSeq probabilities",
    )
    p.add_argument("--partial-only", action="store_true")
    args = p.parse_args()
    if args.partial_only and not args.tokens:
        p.error("--partial-only needs --tokens")
    cfg = batch.read(args.reference)
    if any(h.file_hash(Path(k)) != v for k, v in cfg["artifacts"].items()):
        raise ValueError("Reference changed")
    args.out.mkdir(parents=True, exist_ok=False)
    for e in batch.read(Path(cfg["plan"])):
        start = time.monotonic()
        m = e["match"]
        path = Path(cfg["reference"]) / m / "paths.json"
        result = run(
            e, batch.read(path), args.scans, args.age, args.tokens, args.partial_only
        )
        h.save(args.out / m / "paths.json", result)
        scan = args.scans / (m + ".json") if args.scans else None
        receipt = {
            "seconds": time.monotonic() - start,
            "base": h.file_hash(path),
            "module": h.file_hash(Path(__file__)),
            "partial_module": h.file_hash(
                Path(__file__).with_name("whole_match_partial.py")
            )
            if args.tokens
            else None,
            "digits_module": h.file_hash(
                Path(__file__).with_name("whole_match_digits.py")
            )
            if args.tokens
            else None,
            "age": args.age,
            "scan": h.file_hash(scan) if scan and scan.is_file() else None,
            "stats": result.get("stationary"),
            "partial": result.get("partial"),
            "token_hash": h.file_hash(args.tokens / (m + ".npz"))
            if args.tokens
            else None,
        }
        h.save(args.out / m / "receipt.json", receipt)
        print(m, receipt, flush=True)


if __name__ == "__main__":
    main()
