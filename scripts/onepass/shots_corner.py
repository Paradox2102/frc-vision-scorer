"""Corner-camera pictures for the shot network, labelled through field position.

    python -m scripts.onepass.shots_corner SITE MAIN_SHOTS OUT [--part 0/2]

Our detector finds robots in each verified corner view. A box takes the label of the exported robot standing at the same
spot at the same moment. While the main camera does not see that robot, "no shot" is unknown, not negative.
"""

import argparse
import copy
import json
import pickle
import zipfile
from math import dist
from pathlib import Path

import cv2
import numpy as np

from scripts.onepass.export_crops import VIDEOS
from web.field import store
from web.field.composite_layout import load_layout
from web.field.onepass import engine, shots
from web.field.onepass.shots import CORNER_CONF, NEAR_M, cut

VIEWS = shots.VIEWS[1:]


def corners(event, key):
    """{view: calibration} for corner views whose check on this very match passed."""
    out, layout = {}, load_layout(event_key=event)
    for view in VIEWS:
        row = store.load_permatch_log(event, view)
        row = row.get("matches", row).get(key) or {}
        outcome = row.get("job_outcome") or row.get("status")
        version = row.get("version_id") if outcome == "adopted" else row.get("epoch_checked") if outcome == "kept" else None
        if not version or view not in layout:
            continue
        found = next((v for v in store.load_versions(event, view, include_rejected=True) if v["version_id"] == version), None)
        if found is None:
            continue
        cal = found["calibration"]
        cal = copy.copy(cal) if hasattr(cal, "image_to_field") else engine_calibration(cal)
        cal.crop_region = tuple(int(v) for v in layout[view].crop)
        if tuple(cal.image_size) == cal.crop_region[2:]:
            out[view] = cal
    return out


def engine_calibration(data):
    from web.field.calibration import CameraCalibration

    return CameraCalibration.from_json(data)


def build(key, source, archive, out, nets):
    event = key.split("_")[0]
    cams = corners(event, key)
    if not cams:
        return 0, "no verified corner view"
    with zipfile.ZipFile(archive) as z:
        meta, data = (json.loads(z.read(f"{event}/{key}/{n}.json")) for n in ("meta", "frames"))
    cap = cv2.VideoCapture(str(source))
    ratio = round(cap.get(cv2.CAP_PROP_FPS) / meta["fps"])
    cap.release()
    tracks, first, last = data["tracks"], data["tracks_f0"], data["tracks_f1"]
    ticks = list(range(first, last - 2, 3))
    frames = [t * ratio for t in ticks]
    index = {f: i for i, f in enumerate(frames)}
    top = min(c.crop_region[1] for c in cams.values())
    changes, rows, pictures, off = {}, [], [], []
    for group in engine.decode(source, frames, lag=2 if ratio == 2 else 1, rows=(top, 1080), changes=changes):
        moved = {f: changes.pop(f) for f, _ in group}
        for view, cam in cams.items():
            x, y, w, h = cam.crop_region
            panels = [im[y:y + h, x:x + w] for _, im in group]
            from web.field.window_student import field_frame

            for (f, _), panel, (robots, _) in zip(group, panels, nets.boxes([field_frame(p) for p in panels], True), strict=True):
                i = index[f]
                k = ticks[i] - first
                pairs = []
                for n, (box, conf, side) in enumerate(robots):
                    if conf < CORNER_CONF or min(box[2] - box[0], box[3] - box[1]) < 24:
                        continue
                    pos = engine.place(box, cam, (w, h))
                    for s, t in tracks.items() if pos else ():
                        if t["x"][k] is None or side not in ("unknown", "red" if s[0] == "R" else "blue"):
                            continue
                        d = dist(pos, (t["x"][k], t["y"][k]))
                        if d < NEAR_M:
                            pairs.append((d, n, s, box))
                used = set()
                for d, n, s, box in sorted(pairs, key=lambda p: p[0]):
                    if n in used or s in used:
                        continue
                    used |= {n, s}
                    ok, blob = cv2.imencode(".jpg", cut(panel, moved[f][y - top:y - top + h, x:x + w], box),
                                            [cv2.IMWRITE_JPEG_QUALITY, 86])
                    hidden = tracks[s]["b0"][k] is None
                    pictures.append(blob.tobytes())
                    rows.append((s, i, VIEWS.index(view) + 1, hidden, round(d, 2)))
                    off.append(d)
    (out / f"{key}.pkl").write_bytes(pickle.dumps({"key": key, "ticks": len(ticks), "rows": rows, "pictures": pictures}))
    return len(rows), f"{sum(r[3] for r in rows)} while hidden from main, {np.median(off) if off else 9:.2f} m median offset, {list(cams)}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site", type=Path)
    p.add_argument("main_shots", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--part", default="0/1")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    part, parts = map(int, a.part.split("/"))
    nets = engine.Models(unified="models/onepass/detector.pt", raw=True)
    keys = [f.stem for f in sorted(a.main_shots.glob("*.pkl"))][part::parts][: a.limit]
    for n, key in enumerate(keys, 1):
        if (a.out / f"{key}.pkl").exists():
            continue
        source = next(d / f"{key}.mp4" for d in VIDEOS if (d / f"{key}.mp4").exists())
        try:
            count, note = build(key, source, a.site / f"{key.split('_')[0]}.zip", a.out, nets)
        except Exception as exc:
            count, note = 0, f"failed: {type(exc).__name__}: {exc}"
        print(n, len(keys), key, count, note, flush=True)


if __name__ == "__main__":
    main()
