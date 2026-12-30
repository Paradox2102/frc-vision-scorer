"""Run optional geometry/crop recovery on a weighted whole-match validation plan."""

import argparse
import os
import re
import time
from pathlib import Path

from scripts import hindsight as h
from scripts import whole_match as wm
from scripts import whole_match_batch as batch
from scripts import whole_match_crops as crops
from scripts import whole_match_geometry as geometry
from web.field.hindsight import capture


def run(entry, folder, device, modes):
    entry = entry.copy()
    overlay = entry.pop("panel_epochs", None)
    if (
        entry.get("participation") != "weighted"
        or entry.get("extra")
        or not entry.get("reads")
    ):
        raise ValueError("Recovery requires weighted mode with native scans only")
    start = time.monotonic()
    meta, manifest, video, _, uploads, files, provenance = batch.inputs(
        entry, batch.source_revision()
    )
    _, bundle = capture.load_bundle(files["capture"].parent)
    trace = wm.captured_trace(manifest, bundle, batch.read(files["job"]), meta, video)
    fps = manifest["fps"]
    roster = manifest["roster"]
    match = entry["match"]
    packet = batch.read(files["reads"])
    frames = [x["frame"] for x in trace]
    wm.validate_native_grid(packet, frames)
    restored = {}
    revised = meta
    if overlay:
        overlay = Path(overlay)
        document = batch.read(overlay)
        revised = geometry.with_epochs(meta, document, match, manifest["video_sha256"])
        restored = document["cameras"]
        provenance["panel_epochs"] = h.file_hash(overlay)
    provenance.update(
        retry_device=device,
        modules={
            p.name: h.file_hash(p)
            for p in map(Path, [__file__, geometry.__file__, crops.__file__])
        },
    )
    packed = wm.extract(
        trace, video, by_detection=True, main_crop=packet["views"]["main"]
    )
    timings = {"prepare": time.monotonic() - start}

    def solve(data, fit, correct):
        projected = wm.project(
            match, revised if fit else meta, data, roster, video, uploads, fps
        )
        events = []
        if correct:
            projected, _, events = geometry.adjust(
                meta, trace, projected, data, uploads, match
            )
        result = wm.solve(meta, trace, roster, fps, packed, projected, mode="weighted")
        return result, events

    start = time.monotonic()
    base, _ = solve(packet, False, False)
    timings["base"] = time.monotonic() - start
    h.save(folder / "base.json", base)
    if {"combined", "adaptive"}.intersection(modes):
        start = time.monotonic()
        trials = crops.alternatives(video, packet, frames, device)
        alt = crops.adapted(packet, trials)
        timings["crops"] = time.monotonic() - start
        h.save(folder / "crops.json", trials)
    for mode in modes:
        start = time.monotonic()
        data = alt if mode in ("combined", "adaptive") else packet
        fit = mode != "adaptive"
        candidate, events = solve(data, fit, mode in ("combined", "geometry"))
        safe = geometry.guarded(base, candidate, fps, restored if fit else (), data)
        timings[mode] = time.monotonic() - start
        h.save(folder / mode / "trial.json", candidate)
        h.save(folder / mode / "paths.json", safe)
        h.save(folder / mode / "corrections.json", events)
    h.save(
        folder / "receipt.json",
        {
            "inputs": provenance,
            "seconds": timings,
            "outputs": {
                str(f.relative_to(folder)): h.file_hash(f)
                for f in folder.rglob("*.json")
            },
        },
    )
    print(match, timings, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--out", type=h.private, required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument(
        "--mode",
        choices=["camera", "geometry", "adaptive", "combined", "all"],
        default="combined",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    modes = (
        ["camera", "geometry", "adaptive", "combined"]
        if args.mode == "all"
        else [args.mode]
    )
    for entry in batch.read(args.plan):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", entry["match"]):
            raise ValueError("Invalid match key")
        run(entry, args.out / entry["match"], args.device, modes)


if __name__ == "__main__":
    main()
