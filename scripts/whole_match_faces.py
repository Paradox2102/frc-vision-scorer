"""Offline digit-row localization and independent cross-view confirmation."""

import time
from collections import defaultdict
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from scripts import hindsight as h
from scripts import whole_match as wm
from scripts import whole_match_batch as batch
from scripts.whole_match_rescan import SEARCH, window


def faces(image, color):
    for adaptive in (False, True):
        yield from regions(image, color, adaptive)


def regions(image, color, adaptive):
    """Find separate slanted groups of pale strokes adjacent to bumper fabric."""
    H, W = image.shape[:2]
    if H < 10 or W < 15 or color not in ("red", "blue"):
        return
    b, g, r = cv2.split(image.astype(np.int16))
    own, other = (r, b) if color == "red" else (b, r)
    cloth = (own - np.maximum(other, g) > 23).astype("uint8")
    radius = max(2, int(H * 0.10))
    near = cv2.dilate(cloth, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
    ink = ((np.minimum(g, other) > 90) & (own - other < 100) & (near > 0)).astype(
        "uint8"
    )
    if adaptive:
        # Chroma bleed on small white numerals. Ignore the chassis above the strip.
        ink = ((np.minimum(g, other) > 70) & (own - other < 128) & (near > 0)).astype(
            "uint8"
        )
        ink[: round(H * 0.26)] = 0
    groups = cv2.dilate(ink, np.ones((3, max(3, round(H * 0.14))), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(groups)
    for i, (a, b, w, t, area) in enumerate(stats[1:], 1):
        if w < max(10, H * 0.32) or t < H * 0.18 or area < 25:
            continue
        y, x = np.where((labels == i) & (ink > 0))
        if len(x) < 14:
            continue
        pts = np.column_stack([x, y]).astype(np.float32)
        (cx, cy), (width, height), angle = cv2.minAreaRect(pts)
        if abs(angle) > 45:
            angle += 90 if angle < 0 else -90
            width, height = height, width
        if abs(angle) > 31 or height < 5 or not 1.1 <= width / height <= 6.5:
            continue
        if adaptive:
            angle = 0.0
        mat = cv2.getRotationMatrix2D((cx, cy), angle, 1)
        size = (round(width + height * 0.86), round(height * 1.85))
        if adaptive:
            size = (round(width + height * 1.35), round(height * 2.15))
        mat[:, 2] += np.array(size) / 2 - [cx, cy]
        crop = cv2.warpAffine(
            image, mat, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        yield [round(v, 2) for v in (cx, cy, width, height, angle, *size)], crop


def inputs(e, scans):
    meta, manifest, video, _, uploads, files, pr = batch.inputs(
        e, batch.source_revision()
    )
    packet = batch.read(files["reads"])
    frames = [x["frame_num"] for x in meta["frames"]]
    wm.validate_native_grid(packet, frames)
    if packet["video"] != manifest["video_sha256"]:
        raise ValueError("Video mismatch")
    path = scans / (e["match"] + ".json")
    if path.exists():
        s = batch.read(path)
        if (
            s["scan"] != pr["hashes"]["reads"]
            or s["match"] != e["match"]
            or s["search"] != SEARCH
            or s["grid"]
            != window(frames, set(s["targets"]), meta["summary"]["processing_ranges"])
            or not {r["frame"] for r in s["reads"]} <= set(s["grid"])
        ):
            raise ValueError("Scan mismatch")
        packet["reads"].extend(s["reads"])
    return (
        meta,
        manifest,
        video,
        uploads,
        files,
        packet,
        {
            "native": pr["hashes"]["reads"],
            "localizer": 3,
            "scan": h.file_hash(path) if path.exists() else None,
        },
    )


def scan(video, p, reader):
    pending = []
    rows = []
    wanted = defaultdict(list)
    for ref, x in enumerate(p["reads"]):
        if (
            x["confidence"] >= 0.5
            and x["color"] in ("red", "blue")
            and not (x["team"] and x["team"] == x["text"] and x["p"] >= 0.95)
        ):
            wanted[x["frame"]].append(ref)

    def flush():
        if not pending:
            return
        preds = reader.read(
            [x[2] for x in pending],
            [p["roster"]] * len(pending),
            [p["reads"][x[0]]["color"] for x in pending],
        )
        for (ref, rect, _), pred in zip(pending, preds, strict=True):
            rows.append(
                {
                    "ref": ref,
                    "rect": rect,
                    "text": pred["read"],
                    "team": pred["team"],
                    "p": pred["p"],
                }
            )
        pending.clear()

    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        for f in range(max(wanted, default=-1) + 1):
            if not cap.grab():
                raise ValueError("Short video")
            if f not in wanted:
                continue
            ok, img = cap.retrieve()
            if not ok:
                raise ValueError("Frame missing")
            for ref in wanted[f]:
                x = p["reads"][ref]
                u, v, w, t = p["views"][x["view"]]
                a, b, c, d = map(round, x["box"])
                tile = img[v + max(0, b) : v + min(t, d), u + max(0, a) : u + min(w, c)]
                for rect, crop in faces(tile, x["color"]):
                    pending.append((ref, rect, crop))
                    if len(pending) >= 192:
                        flush()
        flush()
    finally:
        cap.release()
    return rows


def extract(cfg, scans, out, device):
    from web.students.digit_reader import DigitReader
    from web.students.paths import MODELS

    ckpt = MODELS / "s1_digits.pt"
    reader = DigitReader(ckpt, device=device, batch=48)
    for e in batch.read(Path(cfg["plan"])):
        start = time.monotonic()
        _, _, video, _, _, p, key = inputs(e, scans)
        if h.file_hash(ckpt) != p["weights"][1] or h.file_hash(video) != p["video"]:
            raise ValueError("Changed weights or video")
        rows = scan(video, p, reader)
        obj = {
            "key": key,
            "device": device,
            "seconds": time.monotonic() - start,
            "rows": rows,
        }
        h.save(out / (e["match"] + ".json"), obj)
        print(e["match"], len(rows), obj["seconds"], flush=True)


def accepted(reads, rows, roster):
    """Keep raw exact strings only. A crop cannot overrule an existing team."""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        t = r["text"]
        if t and t == r["team"] and r["p"] >= 0.95 and t in roster:
            groups[r["ref"]].append((i, r))
    for ref, group in groups.items():
        x = reads[ref]
        i, r = max(group, key=lambda z: z[1]["p"])
        t = r["text"]
        if (
            len({q["text"] for _, q in group}) > 1
            or roster[t] != x["color"]
            or x["confidence"] < 0.5
            or x["team"]
            and x["team"] != t
            or x["text"] in roster
            and x["text"] != t
        ):
            continue
        # The field projection still uses the complete bumper, never the digit centroid.
        yield dict(x, text=t, team=t, p=r["p"], parent=ref, face=i)


def supported(votes, after, clear, ix, clock, *, cross, localized):
    """Only paired observations at distinct ticks. Views cannot double-vote."""
    for j, group in votes.items():
        for (team, view, epoch), first in group.items():
            if not clear(j, team):
                continue
            path = [j]
            k = after.get(j)
            while (
                k is not None
                and clock[ix[k]] - clock[ix[j]] <= 0.6 + 1e-8
                and clear(k, team)
            ):
                path.append(k)
                for (t, v, e), last in votes.get(k, {}).items():
                    if team != t or last["frame"] <= first["frame"]:
                        continue
                    if v == view:
                        if (
                            e != epoch
                            or not localized
                            or not (first["new"] or last["new"])
                        ):
                            continue
                    elif not cross:
                        continue
                    yield (
                        team,
                        path.copy(),
                        dict(first, view=view, epoch=epoch),
                        dict(last, view=v, epoch=e),
                    )
                k = after.get(k)


def replay(e, cfg, scans, cache, out):
    from scripts.hindsight_panel_archive import load_camera
    from scripts.whole_match_bumpers import recover
    from scripts.whole_match_geometry import with_epochs
    from web.field.hindsight import capture

    start = time.monotonic()
    m = e["match"]
    base = batch.read(Path(cfg["reference"]) / m / "paths.json")
    meta, manifest, video, uploads, files, p, key = inputs(e, scans)
    if cfg["name"] == "stationary-v1":
        receipt = batch.read(Path(cfg["reference"]) / m / "receipt.json")
        if key["scan"] != receipt["scan"]:
            raise ValueError("Supplemental scans differ from the reference")
    data = batch.read(cache / (m + ".json"))
    if data["key"] != key:
        raise ValueError("Changed OCR inputs")
    _, bundle = capture.load_bundle(files["capture"].parent)
    trace = wm.captured_trace(manifest, bundle, batch.read(files["job"]), meta, video)
    if e.get("panel_epochs"):
        meta = with_epochs(
            meta, batch.read(Path(e["panel_epochs"])), m, manifest["video_sha256"]
        )
    roster = manifest["roster"]
    fps = manifest["fps"]
    boundary = len(p["reads"])
    extra = list(accepted(p["reads"], data["rows"], roster))
    p["reads"].extend(extra)
    projected = wm.project(m, meta, p, roster, video, uploads, fps)
    cameras = {}

    def camera(r):
        k = r["view"], r["epoch"]
        if k not in cameras:
            cameras[k] = load_camera(
                m.split("_")[0], *k, p["views"][k[0]], uploads=uploads
            )
        return cameras[k]

    grid = {x["frame"] for x in trace}
    h.save(out / m / "localized.json", extra)
    for arm, cross, loc in [
        ("views", True, False),
        ("faces", False, True),
        ("both", True, True),
    ]:
        visible = {
            f: [x for x in rs if loc or x["ref"] < boundary]
            for f, rs in projected.items()
        }

        result, details = recover(
            base,
            meta,
            trace,
            roster,
            fps,
            visible,
            p["reads"],
            boundary,
            camera,
            grid,
            pairer=partial(supported, cross=cross, localized=loc),
            native_floor=0.95,
        )
        h.save(out / m / (arm + ".json"), result)
        if arm == "both":
            h.save(out / m / "sources.json", details)
        print(m, arm, result["rescan"], flush=True)
    h.save(
        out / m / "receipt.json",
        {
            "seconds": time.monotonic() - start,
            "key": key,
            "reference": cfg["name"],
            "baseline": h.file_hash(Path(cfg["reference"]) / m / "paths.json"),
            "association": h.file_hash(
                Path(__file__).with_name("whole_match_bumpers.py")
            ),
            "module": h.file_hash(Path(__file__)),
            "ocr": h.file_hash(cache / (m + ".json")),
            "weights": p["weights"],
        },
    )


def main():
    import argparse
    import os

    os.umask(0o077)
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("reference", type=h.private)
    a.add_argument("--scans", type=h.private, required=True)
    a.add_argument("--ocr", type=h.private, required=True)
    a.add_argument("--out", type=h.private, required=True)
    a.add_argument("--extract", choices=["cpu", "mps", "cuda"])
    args = a.parse_args()
    cfg = batch.read(args.reference)
    if any(h.file_hash(Path(k)) != v for k, v in cfg["artifacts"].items()):
        raise ValueError("Reference changed")
    if args.extract:
        args.ocr.mkdir(parents=True, exist_ok=False)
        extract(cfg, args.scans, args.ocr, args.extract)
    args.out.mkdir(parents=True, exist_ok=False)
    for e in batch.read(Path(cfg["plan"])):
        replay(e, cfg, args.scans, args.ocr, args.out)


if __name__ == "__main__":
    main()
