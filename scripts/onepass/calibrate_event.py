"""Calibrate every camera of a broadcast from the field's own AprilTags. Nothing is placed by hand.

    python -m scripts.onepass.calibrate_event OUT MATCH.mp4 ... [--jobs 3]

Finds the camera panels, reads the season from the match key, solves lens and pose, and checks the result on frames the
solve did not use. Writes OUT/<match>.json with a calibration per camera and OUT/<match>_<camera>.jpg to look at.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2


def one(job):
    from web.field import auto_calibrate as ac
    from web.field import layout_detect, season
    from web.field.field_model import FieldModel
    from web.field.lens_borrow import LensLender

    cv2.setNumThreads(2)
    video, out = job
    key = video.stem
    game = season.season_for_event(key.split("_")[0])
    fm = FieldModel.load(game.tag_layout)
    window = (18.0, 1e9)
    if game.endgame_layout_switch:
        window = (18.0, ac.endgame_cutoff(game, window)["cutoff_s"])
    layout, _ = layout_detect.detect_layout_video(video, (20, window[1] if window[1] < 1e8 else None))
    doc, lenders = {"match": key, "layout": layout["cameras"], "cameras": {}}, []
    for name in sorted(layout["cameras"], key=lambda n: n != "main"):
        crop = tuple(int(v) for v in layout["cameras"][name]["crop"])
        gate = 0.5 if name == "main" else 0.3
        cfg = ac.AutoCalibConfig(window=window, drift_max_m=gate, field_season=fm.season, jev_verify=False)
        try:
            r = ac.run_camera(video, key, name, crop, fm, [], cfg=cfg, lenders=lenders)
        except Exception as e:  # a camera that cannot be solved is a result too
            doc["cameras"][name] = {"status": "error", "reason": f"{type(e).__name__}: {e}"[:300]}
            continue
        rec = r.record
        doc["cameras"][name] = {k: rec.get(k) for k in ("status", "method", "reason", "metrics")}
        if r.calibration is not None:
            r.calibration.crop_region = crop
            doc["cameras"][name]["calibration"] = json.loads(json.dumps(r.calibration.to_json()))
            if name != "main" and rec["status"] == "ready":
                lenders.append(LensLender(name, r.calibration, kind="auto_record"))
        if r.overlay is not None:
            cv2.imwrite(str(out / f"{key}_{name}.jpg"), r.overlay)
    (out / f"{key}.json").write_text(json.dumps(doc, indent=1))
    return key, {n: (c["status"], c.get("method"), (c.get("metrics") or {}).get("n_tags"), (c.get("metrics") or {}).get("rms_px"),
                     (c.get("metrics") or {}).get("val_median_m")) for n, c in doc["cameras"].items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("videos", type=Path, nargs="+")
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        for key, result in pool.map(one, [(v, a.out) for v in a.videos]):
            print(key, json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
