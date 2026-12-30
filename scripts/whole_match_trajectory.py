"""Shared evidence and graph for the three adopted temporal recovery rules."""

import itertools
from pathlib import Path

import cv2
import numpy as np

from scripts import hindsight as h
from scripts import whole_match_batch as batch
from scripts import whole_match_continuity as c
from scripts import whole_match_short_gap as gap
from scripts import whole_match_subsequences as segments
from scripts.whole_match_regression import index, require


def intervals(base, env, votes, details, video, view, repair):
    frames, after, _, grid, _, claims, owners, conflicts, fps, roster = env
    prior = index(base)
    groups = []
    for t, points in votes.items():
        for left, right in itertools.pairwise(sorted(points.items())):
            a, b = left[0], right[0]
            if not any((f, t) not in prior for f in grid[a + 1 : b]):
                continue
            if repair and not any(f in details for f in grid[a + 1 : b]):
                continue
            reason, path = c.check(
                t,
                left,
                right,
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
            if (
                repair
                and reason in ("appearance change", "anchor mismatch")
                and b - a <= 14
            ):
                key = left[1]["node"]
                seq = [frames[key]]
                for _ in range(a, b):
                    key = after[key]
                    seq.append(frames[key])
                if any(x.source == "short-gap/0" for x in seq):
                    evidence = gap.verify_path(seq, video, view)
                    if evidence:
                        reason, path = "pixel tracks", seq[1:-1]
            if not path:
                continue
            repaired = [x.frame for x in path if x.source == "short-gap/0"]
            if repair and not any((f, t) not in prior for f in repaired):
                continue
            group = {}
            for x in path:
                if (x.frame, t) in prior:
                    continue
                prefix = "gap" if repair else "continuity"
                row = {
                    "team_number": t,
                    "alliance": roster[t],
                    "source": x.source,
                    "state": "visible",
                    "field_pos": list(x.xy),
                    "slot": f"{prefix}/{t}/{a}",
                    "recovery": True,
                    "direct": False,
                    "continuity_reads": [left[1], right[1]],
                    "mode": reason,
                }
                if repair:
                    row["gap_frames"] = repaired
                if evidence:
                    row["corner_counts"] = evidence
                if x.frame in repaired:
                    row["gap_body"] = details[x.frame]
                group[x.frame, t] = row
            if group:
                groups.append(group)
    # Keep an interval only if all of its new observations survive reconciliation.
    while True:
        adds = {k: r for g in groups for k, r in g.items()}
        result = c.reconcile(base, adds, fps)
        kept = index(result)
        if adds.keys() <= kept.keys():
            return result
        groups = [g for g in groups if g.keys() <= kept.keys()]


def pixels(path, stamp):
    info = batch.read(path.with_suffix(".json"))
    require(
        info["version"] == 1
        and info["stamp"] == stamp
        and info["hash"] == h.file_hash(path),
        "Stale pixel evidence",
    )
    return info, np.load(path, mmap_mode="r", allow_pickle=False)


def finish(root, cfg, e, cache, out, *, archived=False):
    meta, manifest, v, u, files, p, tr, base, stamp = c.load(root, cfg, e)
    m = e["match"]
    fps = manifest["fps"]
    roster = manifest["roster"]
    data, raw = pixels(cache / "patches" / (m + ".npy"), stamp)
    require(
        [(f, j, tuple(b)) for f, j, b in data["items"]] == c.boxes(tr), "Stale boxes"
    )
    patches = {
        (f, j): cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        for (f, j, _), im in zip(data["items"], raw, strict=True)
    }
    if archived:
        ref = Path(batch.read(root / "continuity-v1.json")["reference"])
        stamp = dict(stamp, base=h.file_hash(ref / m / "paths.json"))
    info, raw = pixels(
        (root / "short-gap" if archived else cache) / "images" / (m + ".npy"), stamp
    )
    require(
        info["frames"]
        == sorted(
            {tr[g]["frame"] for i, _, k, _ in gap.gaps(tr) for g in range(i, k + 1)}
        ),
        "Changed gap frames",
    )
    images = dict(zip(info["frames"], raw, strict=True))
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
        require(s["frame"] == fr["frame_num"] == b["frame_num"], "Misaligned evidence")
        nodes.extend(c.observations(fr, s, meta["summary"]["output_center_push"], []))
        offsets.append(len(nodes))
    native = c.wm.project(m, meta, batch.read(files["reads"]), roster, v, u, fps)
    conflicts = c.contested(meta, tr, native, roster)
    votes, claims, owners = c.anchors(
        root, m, meta, tr, p, roster, v, u, fps, nodes, offsets
    )
    panel = c.wm.project(m, meta, p, roster, v, u, fps)
    h.save(out / m / "anchors.json", votes)
    context = nodes, offsets, claims, patches, panel

    def accept(result, name):
        nonlocal base
        require(
            index(base).items() <= index(result).items(), "Displaced locked assignment"
        )
        result[name] = result["projection"]
        result["projection"] = base["projection"]
        base = result
        h.save(out / m / (name + ".json"), base)

    for repair, name in [(False, "continuity"), (True, "short_gap")]:
        repairs = gap.recover(tr, images, cam, "both")[0] if repair else {}
        frames, after, grid, details = segments.graph(
            tr, meta, base, fps, context, repairs, images
        )
        env = (
            frames,
            after,
            {v: k for k, v in after.items()},
            grid,
            base,
            claims,
            owners,
            conflicts,
            fps,
            roster,
        )
        accept(
            intervals(base, env, votes, details, v, p["views"]["main"], repair), name
        )
    env = (*env[:4], base, *env[5:])
    proposals, logs = segments.propose(votes, env, details, 5.0, 0.95, True)
    accept(segments.finalize(base, proposals, fps), "subsequences")
    h.save(out / m / "diagnostics.json", logs)
    h.save(out / m / "paths.json", base)
