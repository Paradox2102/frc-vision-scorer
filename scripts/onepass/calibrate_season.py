"""Carry a few solved camera sets of an event over to all its matches, correcting nudges and changed lenses.

    python -m scripts.onepass.calibrate_season OUT --base CAL_DIR [CAL_DIR ...] -- VIDEO [VIDEO ...]

CAL_DIR holds results of calibrate_event or few_tags. OUT/match.json gets {cameras: {name: calibration}, notes}. A camera that
no known set explains is left out.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

GOOD_M = 0.05


def bases(folders, event):
    """[{camera: calibration}] of every solved match of the event, best first."""
    from web.field.calibration import CameraCalibration

    out = []
    for folder in folders:
        for f in sorted(folder.glob(f"{event}_*.json")):
            doc = json.loads(f.read_text())
            cams = {n: CameraCalibration.from_json(c["calibration"]) for n, c in doc["cameras"].items() if c.get("status") == "ready" and c.get("calibration")}
            for n, c in cams.items():
                c.crop_region = tuple(doc["layout"][n]["crop"] if n in doc.get("layout", {}) else c.crop_region)
            if "main" in cams:
                out.append(cams)
    return out


def one(job):
    from web.field import auto_calibrate as ac
    from web.field import season
    from web.field.onepass import lens_check

    cv2.setNumThreads(1)
    video, out, folders, only = job
    target = out / f"{video.stem}.json"
    if target.exists():
        return video.stem, "done before"
    start, event = time.time(), video.stem.split("_")[0]
    game, window = season.season_for_event(event), (18.0, 150.0)
    if game.endgame_layout_switch:
        window = (18.0, min(150.0, ac.endgame_cutoff(game, window)["cutoff_s"]))
    best, notes, late = {}, {}, {}
    for cams in bases(folders, event):
        cams = {n: c for n, c in cams.items() if n in only}
        want = {n: c for n, c in cams.items() if n == "main" or n not in best}
        if all(n in best for n in cams):
            break
        got, said, since = lens_check.refresh(video, want, window)
        for n in want:
            off = said[n].get("now_m") if said[n]["action"].startswith("new") else said[n].get("off_m")
            if n in got and n not in best and off is not None and off < GOOD_M:
                best[n], notes[n], late[n] = got[n], said[n], since.get(n)
            elif n not in best:
                notes[n] = said[n]
    target.write_text(json.dumps({"match": video.stem, "window": window, "cameras": {n: c.to_json() for n, c in best.items()}, "notes": notes,
                                  "since": {n: t for n, t in late.items() if t}}))
    return video.stem, f"{sorted(best)} " + ", ".join(f"{n}: {q['action']}" for n, q in notes.items() if n not in best) + f" {time.time() - start:.0f} s"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, nargs="+", required=True)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--only", nargs="+", default=["main", "corner_left", "corner_right"])
    p.add_argument("videos", type=Path, nargs="+")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        for key, note in pool.map(one, [(v, a.out, a.base, a.only) for v in a.videos]):
            print(key, note, flush=True)


if __name__ == "__main__":
    main()
