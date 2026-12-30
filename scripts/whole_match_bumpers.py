"""Targeted high-resolution bumper evidence against a frozen projection reference."""

from collections import Counter, defaultdict
from math import dist

import numpy as np

from scripts.whole_match_digits import permitted
from scripts.whole_match_projection import envelope, reconcile, unique
from web.field.hindsight.participation import POSITION_TOLERANCE
from web.field.hindsight.weighted import links
from web.field.hindsight.whole_match import observations


def associate(r, nodes, camera, box):
    if r["view"] != "main":
        seg = envelope(camera, box)
        if seg is not None:
            return unique(seg, nodes)
    rank = sorted((dist(n.xy, r["xy"]), j) for j, n in enumerate(nodes))
    if (
        rank
        and rank[0][0] <= POSITION_TOLERANCE
        and (len(rank) == 1 or rank[1][0] - rank[0][0] >= 0.30)
    ):
        return rank[0][1]
    return None


def pairs(votes, after, clear, ix, clock):
    """Pair raw reads on distinct frames in the same camera epoch. No daisy chaining."""
    for j, group in votes.items():
        for (team, view, epoch), first in group.items():
            if not clear(j, team):
                continue
            k = after.get(j)
            path = [j]
            while (
                k is not None
                and clock[ix[k]] - clock[ix[j]] <= 0.6 + 1e-8
                and clear(k, team)
            ):
                path.append(k)
                last = votes.get(k, {}).get((team, view, epoch))
                if last and (first["new"] or last["new"]):
                    yield team, path.copy(), first, last
                k = after.get(k)


def recover(
    base,
    meta,
    trace,
    roster,
    fps,
    projected,
    reads,
    boundary,
    camera,
    targets,
    *,
    pairer=pairs,
    native_floor=0.8,
):
    frames = base["frames"]
    grid = np.asarray([f["frame_num"] for f in frames])
    periods = np.searchsorted(
        [b for a, b in base["summary"]["processing_ranges"]], grid
    )
    clock = grid / fps
    nodes = []
    offsets = [0]
    claims = defaultdict(set)
    votes = defaultdict(dict)
    owned = defaultdict(set)
    blocked = set()
    invalid = set()
    details = {}
    locked = {}
    for i, (f, update, frame) in enumerate(
        zip(frames, trace, meta["frames"], strict=True)
    ):
        g = f["frame_num"]
        if g != update["frame"] or g != frame["frame_num"]:
            raise ValueError("Grid mismatch")
        ns = observations(frame, update, meta["summary"]["output_center_push"], [])
        start = len(nodes)
        nodes.extend(ns)
        offsets.append(len(nodes))
        for q in f["robots"]:
            locked[i, q["team_number"]] = q
        for j, d in enumerate(update["fused"]):
            if not d.get("has_main_box") or d["color"] not in ("red", "blue"):
                invalid.add(start + j)
        for r in projected.get(g, []):
            ref = r["ref"]
            x = reads[ref]
            j = associate(r, ns, camera(r) if r["view"] != "main" else None, x["box"])
            details[ref] = None if j is None else ns[j].source
            if x["confidence"] < 0.5:
                continue
            t = r["team"]
            if x["text"] in roster and x["text"] != t:
                blocked.add((i, x["text"]))
                if t:
                    blocked.add((i, t))
            if not t:
                continue
            strong = (
                r["exact"]
                and x["text"] == t
                and x["p"] >= (0.95 if ref >= boundary else native_floor)
            )
            if j is None or start + j in invalid or ns[j].color != roster[t]:
                if strong:
                    blocked.add((i, t))
                continue
            h = start + j
            claims[h].add(t)
            if not strong:
                continue
            owned[i, t].add(h)
            # Native reads have priority when the same observation is re-detected.
            votes[h].setdefault(
                (t, r["view"], r["epoch"]),
                {"ref": ref, "frame": g, "new": ref >= boundary},
            )
    ix = np.repeat(np.arange(len(grid)), np.diff(offsets))
    before, after = links(nodes, offsets, clock, periods)

    def clear(j, t):
        i = ix[j]
        n = nodes[j]
        old = locked.get((i, t))
        return (
            j not in invalid
            and (i, t) not in blocked
            and not owned[i, t] - {j}
            and permitted(base, t, grid[i])
            and n.color == roster[t]
            and not claims[j] - {t}
            and (not old or old["source"] == n.source)
            and not any(
                q["team_number"] != t
                and (
                    q["source"] == n.source
                    or dist(q["field_pos"], n.xy) <= POSITION_TOLERANCE
                )
                for q in frames[i]["robots"]
            )
        )

    offers = defaultdict(dict)
    stats = Counter()
    for t, path, left, right in pairer(votes, after, clear, ix, clock):
        stats["pairs"] += 1
        for j in path:
            i = ix[j]
            f = int(grid[i])
            if f not in targets or (i, t) in locked:
                continue
            if min(f - left["frame"], right["frame"] - f) > 0.21 * fps:
                continue
            k = f, t
            direct = f in (left["frame"], right["frame"])
            score = (direct, -len(path))
            if j in offers[k] and offers[k][j][0] >= score:
                continue
            offers[k][j] = (
                score,
                {
                    "team_number": t,
                    "alliance": roster[t],
                    "source": nodes[j].source,
                    "state": "visible",
                    "slot": f"rescan/{t}/{f}",
                    "field_pos": list(nodes[j].xy),
                    "direct": direct,
                    "recovery": True,
                    "rescan_evidence": [left, right],
                },
            )
    proposals = {k: next(iter(v.values()))[1] for k, v in offers.items() if len(v) == 1}
    result = reconcile(base, proposals, fps)
    previous = {}
    for i, frame in enumerate(result["frames"]):
        for r in frame["robots"]:
            if "rescan_evidence" not in r:
                continue
            t = r["team_number"]
            j = offsets[i] + int(r["source"].split("/")[1])
            if t in previous and before.get(j) == previous[t][0]:
                r["slot"] = previous[t][1]
            previous[t] = j, r["slot"]
    result["rescan"] = dict(
        result["projection"],
        **stats,
        ambiguous=len(offers) - len(proposals),
        proposed=len(proposals),
        native_count=boundary,
    )
    result["projection"] = base["projection"]
    return result, details


def run(entry, base, scan, targets):
    from pathlib import Path

    from scripts import whole_match as wm
    from scripts import whole_match_batch as batch
    from scripts import whole_match_geometry as geo
    from scripts.hindsight_panel_archive import load_camera
    from scripts.whole_match_rescan import SEARCH, window
    from web.field.hindsight import capture

    meta, manifest, video, _, uploads, files, pr = batch.inputs(
        entry, batch.source_revision()
    )
    _, bundle = capture.load_bundle(files["capture"].parent)
    trace = wm.captured_trace(manifest, bundle, batch.read(files["job"]), meta, video)
    m = entry["match"]
    fps = manifest["fps"]
    packet = batch.read(files["reads"])
    frames = [u["frame"] for u in trace]
    wm.validate_native_grid(packet, frames)
    if [x["frame_num"] for x in base["frames"]] != frames:
        raise ValueError("Baseline grid mismatch")
    grid = window(frames, set(targets), meta["summary"]["processing_ranges"])
    allowed = set(grid)
    if (
        scan["scan"] != pr["hashes"]["reads"]
        or scan["match"] != m
        or scan["targets"] != targets
        or scan["grid"] != grid
        or scan["search"] != SEARCH
        or any(x["frame"] not in allowed for x in scan["reads"])
    ):
        raise ValueError("Mismatched supplemental scan")
    if entry.get("panel_epochs"):
        meta = geo.with_epochs(
            meta, batch.read(Path(entry["panel_epochs"])), m, manifest["video_sha256"]
        )
    boundary = len(packet["reads"])
    enriched = dict(packet, reads=packet["reads"] + scan["reads"])
    projected = wm.project(m, meta, enriched, manifest["roster"], video, uploads, fps)
    cameras = {}

    def camera(r):
        k = r["view"], r["epoch"]
        if k not in cameras:
            cameras[k] = load_camera(
                m.split("_")[0], *k, packet["views"][k[0]], uploads=uploads
            )
        return cameras[k]

    paths, details = recover(
        base,
        meta,
        trace,
        manifest["roster"],
        fps,
        projected,
        enriched["reads"],
        boundary,
        camera,
        set(targets),
    )
    return paths, details, trace, packet


def main():
    import argparse
    import os
    import time
    from pathlib import Path

    from scripts import hindsight as h
    from scripts import whole_match_batch as batch

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=h.private)
    for arg in ("targets", "scans", "out"):
        parser.add_argument("--" + arg, type=h.private, required=True)
    args = parser.parse_args()
    config = batch.read(args.reference)
    if h.file_hash(Path(config["plan"])) != config["artifacts"][config["plan"]]:
        raise ValueError("Changed plan")
    entries = batch.read(Path(config["plan"]))
    targets = batch.read(args.targets)
    if not set(targets) <= {e["match"] for e in entries}:
        raise ValueError("Unrecognized target recording")
    args.out.mkdir(parents=True, exist_ok=False)
    for e in entries:
        start = time.monotonic()
        m = e["match"]
        path = Path(config["reference"]) / m / "paths.json"
        digest = h.file_hash(path)
        if digest != config["artifacts"][str(path)]:
            raise ValueError("Changed reference")
        base = batch.read(path)
        result = base
        receipt = {"base": digest, "module": h.file_hash(Path(__file__))}
        if targets.get(m):
            path = args.scans / (m + ".json")
            result, details, _, _ = run(e, base, batch.read(path), targets[m])
            receipt.update(scan=h.file_hash(path), stats=result["rescan"])
            h.save(args.out / m / "attachments.json", details)
        receipt["seconds"] = time.monotonic() - start
        h.save(args.out / m / "paths.json", result)
        h.save(args.out / m / "receipt.json", receipt)
        print(m, receipt, flush=True)


if __name__ == "__main__":
    main()
