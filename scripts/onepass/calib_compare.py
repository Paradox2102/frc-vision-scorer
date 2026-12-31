"""Compare tag-matching calibration with the calibrations the scorer uses today, on real and simulated broadcasts.

    python -m scripts.onepass.calib_compare MAIN_CHECKOUT OUT.jsonl MATCH [MATCH ...]
    python -m scripts.onepass.calib_compare MAIN_CHECKOUT OUT.jsonl --sim FOLDER MATCH [MATCH ...]

Real matches: every tag that can be read in this match is predicted twice, by the calibration the match's newest finished
replay really used and by a fresh solve that leaves this tag out. The miss is measured in metres at the tag. Simulated ones: floor points against the exact
camera, for the fresh solve and for the scorer's own automatic solver.
"""

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)


def footage(root, key):
    event = key.split("_")[0]
    return next(p for p in (root / d / f"{key}.mp4" for d in ("data/videos", "data/test_footage", f"data/prior_years/{event}")) if p.exists())


def used(root, key, store):
    """{view: calibration} of the newest finished replay, following its own record of moved and re-solved cameras."""
    import sqlite3

    event = key.split("_")[0]
    db = sqlite3.connect(f"file:{root / 'frc_scorer.db'}?mode=ro", uri=True)
    for rid, path in db.execute("select id, meta_path from replays where match_key = ? and status = 'complete' order by created_at desc", (key,)):
        file = root / "web/replays" / str(rid) / "meta.json"
        file = file if file.exists() else root / str(path or "none")
        if not file.is_file():
            continue
        summary, out = json.loads(file.read_text())["summary"], {}
        named = {"main": summary.get("calibration_version")}
        for view, info in (summary.get("corner_calibration") or {}).items():
            named[view] = None if info.get("status") in ("rejected", "dropped") else info.get("version_id") or info.get("epoch_checked")
        for view, version in named.items():
            out[view] = next((v["calibration"] for v in store.load_versions(event, view, include_rejected=True) if v["version_id"] == version), None)
        return str(rid), {v: c for v, c in out.items() if c is not None}, {v: (i or {}).get("status") for v, i in (summary.get("corner_calibration") or {}).items()}
    return None, {}, {}


def floor_gap(a, b):
    """Median and 90th percentile distance, in metres, between two cameras' ideas of the same floor pixels."""
    w, h = a.image_size
    gaps = []
    for x in np.arange(0.5, 16.5, 0.75):
        for y in np.arange(0.4, 8, 0.75):
            uv, ok = a.project_checked(np.array([[x, y, 0.1]]))
            if ok[0] and 0 < uv[0][0] < w and 0 < uv[0][1] < h and (q := b.image_to_field(tuple(uv[0]), 0.1)) is not None:
                gaps.append(np.hypot(q[0] - x, q[1] - y))
    return [round(float(np.median(gaps)), 3), round(float(np.percentile(gaps, 90)), 3), len(gaps)] if gaps else None


def off(cal, fm, tag, corners):
    """How far a calibration puts one tag from where it is seen, in metres at the tag's distance."""
    world = fm.tag_corners_3d(tag)
    uv = np.array([cal.field_to_image(p) for p in world])
    depth = ((cv2.Rodrigues(cal.rvec)[0] @ world.T).T + cal.tvec.ravel())[:, 2].mean()
    return round(float(np.linalg.norm(uv.mean(0) - corners.mean(0)) * depth / cal.K[0, 0]), 3)


def main():
    from scripts.onepass import few_tags as ft
    from web.field import auto_calibrate as ac
    from web.field import store
    from web.field.field_model import FieldModel

    root, out, rest = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    sim = Path(rest[1]) if rest[0] == "--sim" else None
    keys = rest[2:] if sim else rest
    store.UPLOAD_DIR = root / "web/uploads"  # read only
    fm = FieldModel.load("2026-rebuilt-welded")
    for key in keys:
        event, video = key.split("_")[0], footage(root, key)
        layout = json.loads((store.UPLOAD_DIR / f"composite_layout_{event}.json").read_text())["cameras"]
        exact = {}
        if sim:
            from scripts import manta_sim_truth as mt

            exact = {n: mt.to_calibration(c, fm.season)[0] for n, c in mt.sim_cameras(mt.load_truth(str(sim / key.split("_")[1]))).items()}
        rid, real, said = used(root, key, store)
        for view, spec in layout.items():
            crop = tuple(int(v) for v in spec["crop"])
            row = {"match": key, "view": view}
            stored = real.get(view)
            row |= {"replay": rid, "job_said": said.get(view)}
            picture = ac.median_frame(video, crop, 18.0, 150.0, n=31)
            start = time.time()
            fresh, report = ft.solve(picture, fm)
            row |= {"status": report["status"], "read": len(report["read"]), "found": len(report.get("found", {})), "solve_s": round(time.time() - start, 1),
                    "rms_px": report.get("rms_px"), "camera": report.get("camera_at"), "focal": report.get("focal"), "k1": report.get("k1")}
            tags = ft.readable(picture, set(fm.tags))
            if stored is not None and stored.K is not None and tuple(stored.image_size) == picture.shape[1::-1]:
                row["stored_off_m"] = {int(t): off(stored, fm, t, c) for t, c in tags.items()}
                row["fresh_left_out_m"] = {int(t): report["left_out_m"][t] for t in tags if t in report.get("left_out_m", {})}
                if fresh is not None and report["status"] == "ready":
                    row["floor_fresh_vs_stored"] = floor_gap(fresh, stored)
            if view in exact:
                truth = exact[view]
                if fresh is not None:
                    row["truth_fresh"] = floor_gap(truth, fresh)
                cfg = replace(ac.AutoCalibConfig(), jev_verify=False, field_season=fm.season)
                r = ac.run_camera(video, key, view, crop, fm, [], cfg=cfg)
                row["auto_status"], row["auto_tags"] = r.record["status"], (r.record.get("metrics") or {}).get("n_tags")
                if r.calibration is not None:
                    row["truth_auto"] = floor_gap(truth, r.calibration)
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # the tag library can crash while Python tears it down
