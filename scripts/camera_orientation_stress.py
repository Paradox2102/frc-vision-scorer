"""Inject faults in decoded samples from known upright local broadcasts.

Run with python -m scripts.camera_orientation_stress MATCH [MATCH ...].
Uses the event layout if available, otherwise detects one without saving it.
These checks measure mirror detection and pixel correction. A panel swap
by itself should never trigger a reflection. Identifying the camera in
a swapped panel is a separate per-match calibration check.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from web.field import auto_calibrate as ac
from web.field import camera_orientation as co
from web.field.composite_layout import layout_to_cameras, load_event_layout_record
from web.field.field_model import FieldModel
from web.field.season import season_for_event

LEFT, RIGHT = "corner_left", "corner_right"


def _tile(frame, rect):
    x, y, w, h = rect
    return frame[y : y + h, x : x + w]


def inject(frame, layout, *, swap=False, flips=()):
    """Independent fault generator. Keep masked graphics in the destination slot."""
    out = frame.copy()
    for name, panel in layout.items():
        source = {LEFT: RIGHT, RIGHT: LEFT}.get(name, name) if swap else name
        if source == name and name not in flips:
            continue
        src = layout[source]
        pixels = _tile(frame, src.crop).copy()
        for rect in src.masks:
            _tile(pixels, rect)[:] = 0
        dst = _tile(out, panel.crop)
        if pixels.shape != dst.shape:
            pixels = cv2.resize(pixels, panel.crop[2:], interpolation=cv2.INTER_LINEAR)
        dst[:] = pixels[:, ::-1] if name in flips else pixels
        for rect in panel.masks:
            _tile(dst, rect)[:] = _tile(_tile(frame, panel.crop), rect)
    return out


def _cases(frames, layout):
    yield "clean", frames, (), False
    for name in layout:
        yield name, [inject(f, layout, flips=(name,)) for f in frames], (name,), False
    if {LEFT, RIGHT} <= layout.keys():
        for label, swap, flips in (
            ("swap", True, ()),
            ("swap_main", True, ("main",)),
            ("both_corners", False, (LEFT, RIGHT)),
            ("all", False, tuple(layout)),
        ):
            yield label, [inject(f, layout, swap=swap, flips=flips) for f in frames], flips, swap
    # A switch during one recording should be reported, never auto-corrected globally.
    yield "switch", frames[:2] + [inject(f, layout, flips=("main",)) for f in frames[2:]], (), False
    for height in (720, 540):
        low = []
        for f in frames:
            h, w = f.shape[:2]
            small = cv2.resize(f, (round(w * height / h), height), interpolation=cv2.INTER_AREA)
            low.append(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR))
        yield f"clean_{height}", low, (), False
        yield f"main_{height}", [inject(f, layout, flips=("main",)) for f in low], ("main",), False


def run(match):
    cv2.setNumThreads(1)
    path = ac.local_video_for(match)
    if not path:
        raise FileNotFoundError(f"Prepare {match} first")
    event = match.split("_")[0]
    record = load_event_layout_record(event)
    if not record or record.get("status") not in ("auto", "confirmed"):
        record = ac.detect_with_preview(str(path), event_key=event)[0]
    layout = layout_to_cameras(record)
    if "main" not in layout:
        raise ValueError(f"{match} has no main view")
    fm = FieldModel.load(season_for_event(event).tag_layout)
    frames = co.video_samples(path)
    if len(frames) != 5:
        raise ValueError(f"{match} requires five readable sample frames")
    rows = []
    for label, inputs, flips, swap in _cases(frames, layout):
        if label.startswith("clean"):
            reference = inputs
        report = co.inspect_frames(inputs, layout, fm)
        actual = {k for k, r in report.items() if r["status"] == "mirrored"}
        source = co.oriented(path, report)
        exact = None
        if label != "switch":
            # Reflected mask footprints hide pixels lost behind the original overlay.
            exact = True
            for original, raw in zip(reference, inputs):
                expected = inject(original, layout, swap=swap)
                for name in flips:
                    panel = layout[name]
                    tile = _tile(expected, panel.crop)
                    for rect in panel.masks:
                        _tile(tile[:, ::-1], rect)[:] = 0
                    for rect in panel.masks:
                        _tile(tile, rect)[:] = _tile(_tile(original, panel.crop), rect)
                fixed = source.apply(raw.copy()) if actual else raw
                exact &= np.array_equal(fixed, expected)
        rows.append(
            {
                "case": label,
                "expected": sorted(flips),
                "flipped": sorted(actual),
                "pixels_match": exact,
                "panels": report,
            }
        )
    return match, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matches", nargs="+")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    results = {}
    failed = False
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for key, rows in pool.map(run, args.matches):
            results[key] = rows
            problems = []
            for r in rows:
                if r["flipped"] != r["expected"] or r["pixels_match"] is False:
                    problems.append(r["case"])
                elif r["case"] == "switch" and r["panels"]["main"]["status"] != "conflict":
                    problems.append("switch unreported")
            print(key, len(rows), "cases", ", ".join(problems) or "OK", flush=True)
            failed |= bool(problems)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
