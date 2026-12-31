"""Everything the one-pass engine needs to know about 2025 recordings: clock, line-up and all three cameras.

    python -m scripts.onepass.prepare_2025 ROOT MAINS VIDEO [VIDEO ...]

MAINS holds main cameras solved by calibrate_season. The barge cameras solve themselves from the tags on the reef. ROOT gets the
layout of season_test: matches/<match>.json and cal/<match>.json.
"""

import argparse
import dataclasses
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from scripts.onepass.reef_data import clock_end
from web.field import season
from web.field.ground_truth import video_fingerprint
from web.field.calibration import CameraCalibration
from web.field.field_model import FieldModel
from web.field.onepass import climb_cam, lens_check, reef_watch


def timetable(video, end, fps, start=-153.3, over=2.8, change=-23.5):
    """What the engine wants to know about time. A 2025 match always lasts the same, so the clock's zero gives all of it."""
    at = lambda s: max(0, round((end + s) * fps))  # noqa: E731
    row = next(m for m in json.loads(Path(f".parallax-dev/numbers/tba/{video.stem.split('_')[0]}.json").read_text()) if m["key"] == video.stem)
    periods = [{"start_frame": at(-152.6), "end_frame": at(-138.0), "start_seconds": 14, "end_seconds": 0, "label": "auto"},
               {"start_frame": at(-135.0), "end_frame": at(0.0), "start_seconds": 135, "end_seconds": 0, "label": "teleop"}]
    return {"key": video.stem, "video": str(video), "fps": fps, "ranges": [[at(start), at(over)]], "periods": periods, "red": row["red"], "blue": row["blue"],
            "fingerprint": video_fingerprint(video), "corners_until": at(change), "clock": "ok"}


def solved_before(root, event):
    """Reef cameras from matches of the event that are already prepared, each from the match that solved it best."""
    best = {}
    for f in sorted((root / "cal").glob(f"{event}_*.json")):
        for name, v in json.loads(f.read_text()).get("panels", {}).items():
            cal = CameraCalibration.from_json(v["calibration"])
            if v.get("borrowed"):
                continue
            if name not in best or cal.rms_error < best[name][1].rms_error:
                best[name] = (v["top"], cal, np.array(v["look"], np.float32) if "look" in v else None, v.get("reef"))
    return {tuple(k.split()): v for k, v in best.items()}


def climb_before(root, event, picture):
    """The climb camera of another match of the event, if this picture shows the same scene. Robots often hide both tags for good, but
    the camera hardly moves in between. A director who never switched to it shows something else entirely."""
    look, best = reef_watch.small(picture), None
    for f in sorted((root / "cal").glob(f"{event}_*.json")):
        old = json.loads(f.read_text())["cameras"].get("climb")
        if old and "look" in old and old["method"] == "climb_cam":
            same = reef_watch.alike(look, np.array(old["look"], np.float32))
            if same > 0.58 and (best is None or same > best[0]):
                best = (same, f.stem, CameraCalibration.from_json(old["calibration"]))
    return best


def one(video, root, mains):
    start, key = time.time(), video.stem
    try:
        main = json.loads((mains / f"{key}.json").read_text())
        if len(main["notes"]["main"].get("tags") or ()) < 5:
            return key, "main camera solved from too few tags"
        end = clock_end(video)
        if end is None:
            return key, "clock not read"
        (root / "matches").mkdir(parents=True, exist_ok=True)
        (root / "matches" / f"{key}.json").write_text(json.dumps(timetable(video, end, cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS)), indent=1))
        layout = season.season_for_event(key.split("_")[0]).tag_layout
        panels, notes = reef_watch.panels(video, end, layout, FieldModel.load(layout), known=solved_before(root, key.split("_")[0]))
        kept = {k: {"top": n["top"], "reef": n["reef"], "borrowed": n["reason"] == "same camera in another match", "look": n["look"].round(2).tolist(),
                    "calibration": CameraCalibration.to_json(n["camera"])} for k, n in notes.items() if "camera" in n}
        cams = {"main": {"status": "ready", "method": "calibrate_season", "calibration": main["cameras"]["main"]}}
        for p in panels:
            if p.look is not None:  # the wide pair is up for all but the last twenty seconds, then the narrow one
                name = ("corner_" if p.crop[2] > 700 else "end_") + ("left" if p.crop[0] == 0 else "right")
                cal = dataclasses.replace(p.view.camera, crop_region=tuple(int(v) for v in p.crop))
                cams[name] = {"status": "ready", "method": "barge_cams", "calibration": CameraCalibration.to_json(cal)}
        top = panels[0].crop[1] if panels else reef_watch.TOPS[0]
        crop = (climb_cam.ACROSS[0], top, climb_cam.ACROSS[1], 1080 - top)
        picture = lens_check.median([q["x"] for _, q in lens_check.moments(video, {"x": crop}, (end - 15, end + 1), count=11)])
        cal, _, note = climb_cam.solve(picture, FieldModel.load(layout))
        method = "climb_cam"
        if cal is None and (past := climb_before(root, key.split("_")[0], picture)):
            cal, method, note = past[2], "same camera in another match", {"from": past[1], "alike": round(past[0], 2)}
        if cal is not None:
            cams["climb"] = {"status": "ready", "method": method, "note": note, "look": reef_watch.small(picture).round(2).tolist(), "calibration": CameraCalibration.to_json(dataclasses.replace(cal, crop_region=crop))}
        (root / "cal").mkdir(parents=True, exist_ok=True)
        (root / "cal" / f"{key}.json").write_text(json.dumps({"match": key, "end": end, "cameras": cams, "panels": kept}, default=float))
        return key, f"end {end:.1f} s, cameras {sorted(cams)}, {time.time() - start:.0f} s"
    except Exception as error:
        return key, f"failed: {type(error).__name__} {error}"


def lacking(file):
    """Whether a prepared match misses one of its cameras."""
    if not file.exists():
        return False
    doc = json.loads(file.read_text())
    return len(doc["panels"]) < 4 or "climb" not in doc["cameras"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("mains", type=Path)
    p.add_argument("videos", type=Path, nargs="+")
    a = p.parse_args()
    todo = a.videos
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
        for _ in range(2):  # a second look at matches with a camera missing: by then others of their event can lend theirs
            for key, note in pool.map(one, todo, [a.root] * len(todo), [a.mains] * len(todo)):
                print(key, note, flush=True)
            todo = [v for v in todo if len(a.videos) > 1 and lacking(a.root / "cal" / f"{v.stem}.json")]
            if not todo:
                break


if __name__ == "__main__":
    main()
