"""Offline six-step supplemental number pairing on the reviewed perspective reference."""

import argparse
import os
import time
from functools import partial
from pathlib import Path

from scripts import hindsight as h
from scripts import whole_match as wm
from scripts import whole_match_batch as batch
from scripts.hindsight_panel_archive import load_camera
from scripts.whole_match_bumpers import recover
from scripts.whole_match_faces import inputs
from scripts.whole_match_geometry import with_epochs
from scripts.whole_match_perspective import independent
from scripts.whole_match_projection import reconcile
from scripts.whole_match_reconstruct import table
from web.field.hindsight import capture
from web.field.hindsight.participation import anchors
from web.field.hindsight.whole_match import observations

STEPS = 6
LIMIT = 0.620
NORMAL = 0.600
EPS = 1e-8


def in_window(ticks, elapsed, extend=True):
    """Only a complete six-step span may exceed the original time limit."""
    return 0 < elapsed <= NORMAL + EPS or (
        extend and ticks == STEPS and NORMAL < elapsed <= LIMIT + EPS
    )


def pairs(votes, after, clear, ix, clock, *, support, conflicts, extend):
    for j, group in votes.items():
        for (team, view, epoch), first in group.items():
            start = ix[j]
            if start in conflicts[team] or not clear(j, team):
                continue
            path = [j]
            k = after.get(j)
            while k is not None:
                i = ix[k]
                dt = clock[i] - clock[start]
                if (
                    i != start + len(path)
                    or dt > LIMIT + EPS
                    or i in conflicts[team]
                    or not clear(k, team)
                ):
                    break
                path.append(k)
                if in_window(i - start, dt, extend):
                    for (t, v, e), last in votes.get(k, {}).items():
                        if (
                            t != team
                            or (view == v and epoch != e)
                            or not independent(first, last, support)
                        ):
                            continue
                        yield (
                            team,
                            path.copy(),
                            dict(first, view=view, epoch=epoch),
                            dict(last, view=v, epoch=e),
                        )
                k = after.get(k)


def contested(meta, trace, projected, roster):
    nodes = []
    offsets = [0]
    for frame, update in zip(meta["frames"], trace, strict=True):
        nodes.extend(
            observations(
                frame,
                update,
                meta["summary"]["output_center_push"],
                projected.get(update["frame"], []),
            )
        )
        offsets.append(len(nodes))
    return anchors(nodes, offsets, roster)[2]


def replay(root, cfg, entry, out):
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
    base = batch.read(folder / "paths.json")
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
    projected = wm.project(m, meta, packet, roster, video, uploads, fps)
    cameras = {}

    def camera(r):
        k = r["view"], r["epoch"]
        if k not in cameras:
            cameras[k] = load_camera(
                m.split("_")[0], *k, packet["views"][k[0]], uploads=uploads
            )
        return cameras[k]

    for extend, arm in [(False, "control"), (True, "candidate")]:
        pairer = partial(pairs, support=support, conflicts=conflicts, extend=extend)
        # All reads are prior evidence. Set both confidence floors to 0.95.
        trial, _ = recover(
            base,
            meta,
            trace,
            roster,
            fps,
            projected,
            reads,
            len(reads),
            camera,
            set(grid),
            pairer=pairer,
            native_floor=0.95,
        )
        adds = {k: r for k, r in table(trial).items() if k not in prior}
        result = reconcile(base, adds, fps)
        result["six_step"] = dict(
            trial["rescan"],
            extended=extend,
            max_seconds=LIMIT if extend else NORMAL,
            steps=STEPS,
            fps=fps,
        )
        result["projection"] = base["projection"]
        after = table(result)
        assert (
            prior.items() <= after.items()
            and after.keys() - prior.keys() == adds.keys()
        )
        receipt = []
        for (f, t), r in sorted(adds.items()):
            a, b = r["rescan_evidence"]
            assert independent(a, b, support) and all(
                reads[x["ref"]]["text"] == t and reads[x["ref"]]["p"] >= 0.95
                for x in [a, b]
            )
            assert not any(
                g == f and u != t and q["source"] == r["source"]
                for (g, u), q in after.items()
            )
            i, j = grid.index(a["frame"]), grid.index(b["frame"])
            assert not conflicts[t].intersection(range(i, j + 1))
            receipt.append(
                {
                    "frame": f,
                    "team": t,
                    "source": r["source"],
                    "direct": r["direct"],
                    "steps": j - i,
                    "seconds": (b["frame"] - a["frame"]) / fps,
                    "anchors": [
                        dict(
                            x,
                            p=reads[x["ref"]]["p"],
                            frames=sorted(support.get(x["ref"], [x["frame"]])),
                        )
                        for x in (a, b)
                    ],
                }
            )
        h.save(out / arm / m / "paths.json", result)
        h.save(out / arm / m / "changes.json", receipt)
        print(m, arm, len(after), len(adds), time.monotonic() - start, flush=True)
    h.save(
        out / "conflicts" / (m + ".json"),
        {k: [grid[i] for i in sorted(v)] for k, v in conflicts.items()},
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=h.private)
    parser.add_argument("out", type=h.private)
    args = parser.parse_args()
    cfg = batch.read(args.reference)
    if cfg["name"] != "perspective-v1" or any(
        h.file_hash(Path(k)) != v for k, v in cfg["artifacts"].items()
    ):
        raise ValueError("Wrong baseline")
    args.out.mkdir()
    for e in batch.read(Path(cfg["plan"])):
        replay(args.reference.parent, cfg, e, args.out)


if __name__ == "__main__":
    main()
