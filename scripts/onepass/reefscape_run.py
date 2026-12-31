"""Run whole prepared 2025 matches through one pass and time it.

    python -m scripts.onepass.reefscape_run ROOT OUT MATCH [MATCH ...]      ROOT from prepare_2025
"""

import argparse
import json
import pickle
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ultralytics import YOLO

from scripts.onepass.announce import of_2025
from scripts.onepass.climbs_run import official
from scripts.onepass.season_test import cameras
from web import announcer
from web.field import season
from web.field.calibration import CameraCalibration
from web.field.onepass import calls, ear, engine, hang_net, reef_net, reef_watch, reefscape
from web.field.onepass.reef_view import ReefView


def kept_panels(doc, layout, video):
    """The reef panels as prepare_2025 solved them, with a fresh look of each for noticing when the director shows something else."""
    from web.field.onepass import lens_check

    out, end = [], doc["end"]
    for name, p in doc["panels"].items():
        cal, (kind, side) = CameraCalibration.from_json(p["calibration"]), name.split()
        wide = 955 if kind == "wide" else 568
        crop = (0 if side == "left" else 1920 - wide, p["top"], wide, 1080 - p["top"])
        a, b, start, stop = (end - 150, end - 26, end - 155, end - 17) if kind == "wide" else (end - 15, end - 0.5, end - 23, end + 4)
        same = reef_watch.steady([q["x"] for _, q in lens_check.moments(video, {"x": crop}, (a, b), count=7)])
        out.append(reef_watch.Panel(ReefView(cal, "blue" if side == "left" else "red", layout, "barge"), crop, start, stop, reef_watch.small(lens_check.median(same))))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("matches", nargs="+")
    p.add_argument("--announcer", action="store_true", help="Read the announcer too, while watching if the card has room")
    p.add_argument("--abroad", action="store_true", help="An event outside the US: the announcer may speak another language")
    p.add_argument("--names", type=Path, help="JSON of team numbers and nicknames for the announcer")
    a = p.parse_args()
    nicknames, listener = json.loads(a.names.read_text()) if a.names else {}, ThreadPoolExecutor(1)
    a.out.mkdir(parents=True, exist_ok=True)
    models, net = engine.Models(unified="models/onepass/detector_2025.pt", fields=["main", "corners"], cloth_conf=0.3, raw=True), reef_net.load()
    cages, hang = YOLO("models/onepass/cages.pt"), hang_net.load()
    for key in a.matches:
        match, doc = (json.loads((a.root / d / f"{key}.json").read_text()) for d in ("matches", "cal"))
        roster = announcer.build_roster(match["red"], match["blue"], nicknames)
        listening = listener.submit(calls.hear, match["video"], roster, 2025, world=a.abroad) if a.announcer and ear.room() else None
        start, layout = time.perf_counter(), season.season_for_event(key.split("_")[0]).tag_layout
        cap, pictures = cv2.VideoCapture(match["video"]), []
        for t in np.linspace(doc["end"] - 130, doc["end"] - 30, 8):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, image = cap.read()
            pictures += [image] if ok else []
        panels, boxes = kept_panels(doc, layout, Path(match["video"])), reefscape.board_boxes(pictures)
        ready = time.perf_counter()
        got = reefscape.watch(match, cameras(a.root, key), doc["end"], panels, boxes, models, net, layout=layout, cage_net=cages, hang=hang, official=official(key))
        done, clock = time.perf_counter(), got.pop("clock")
        if a.announcer:
            heard = listening.result() if listening else calls.hear(match["video"], roster, 2025, world=a.abroad)
            heard, got["climbs"] = of_2025(match, got["robots"], doc["end"], got["climbs"], {**heard, "roster": roster})
            got["heard"] = heard
            print(key, "announcer", heard["seconds"], len(heard["calls"]), "calls,", f"{time.perf_counter() - done:.1f} s longer")
        with (a.out / f"{key}.pkl").open("wb") as f:
            pickle.dump({"match": match, "end": doc["end"], **got}, f)
        corals = Counter(c["status"] for v in got["corals"].values() for c in v)
        print(key, f"{done - start:.0f} s ({ready - start:.0f} s looking for graphics and panels)", "corals", dict(corals), "algae", dict(Counter(e["how"] for e in got["algae"])),
              "climbs", dict(Counter(r["answer"] for r in got["climbs"])), "taken from the ground", {k: sum(o["by"] is not None for o in v) for k, v in got["ground"].items()},
              {k: round(v, 1) for k, v in sorted(getattr(clock, "spent", getattr(clock, "seconds", {})).items(), key=lambda x: -x[1])[:9]}, flush=True)


if __name__ == "__main__":
    main()
