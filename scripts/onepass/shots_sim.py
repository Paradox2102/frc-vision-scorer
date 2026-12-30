"""Shot pictures from simulated matches, where every launch and its outcome are known for every camera.

    python -m scripts.onepass.shots_sim PACKS VIDEOS OUT [--jobs 3]

PACKS holds the public sim_*_training_*.zip files, VIDEOS their broadcast recordings. Robots hidden from the main
camera keep exact labels, which no real recording can offer.
"""

import argparse
import json
import pickle
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from web.field.onepass.shots import cut, motion

FIELD_TOP = 160  # the field camera's first row on the broadcast screen
SEEN_PX = 350  # visible pixels that make a robot worth looking at
SIDES = ("view_blue", "view_red")


def usable(box, pixels):
    return box is not None and pixels >= SEEN_PX and min(box[2] - box[0], box[3] - box[1]) >= 20


def build(job):
    cv2.setNumThreads(1)
    pack, video, out = job
    with zipfile.ZipFile(pack) as z:
        root = z.namelist()[0].split("/")[0] + "/"
        shots, places = (json.loads(z.read(root + n)) for n in ("scoring_truth.json", "positions_truth.json"))
        ends = root + "alliance/index.json"  # a few packs only have the main camera
        ends = json.loads(z.read(ends)) if ends in z.namelist() else {"frames": [], "cameras": []}
    key, slots = shots["match"], sorted(shots["teams"])
    if key != pack.name.split("_training_")[0].removeprefix("sim_"):  # it names the output file
        return pack.name, 0, "the match inside does not fit the file name"
    robots, length = places["robots"], places["frames"]
    alliance = {f["video_frame"]: f for f in ends["frames"]}
    cams = {c["name"]: c for c in ends["cameras"]}
    start, stop = shots["events"]["match_start"], shots["events"]["match_end"]
    count = min(length, int(cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FRAME_COUNT)))
    if abs(count - length) > 2:
        return key, 0, f"frame counts differ: {length}, {count}"
    offset = shots["first_source_frame"]
    ticks = [f for f in range(1, count - 2, 3)]
    index = {f: i for i, f in enumerate(ticks)}
    names = ("hub", "other", "scored", "missed")
    labels = {s: {n: np.zeros(len(ticks), np.int16) for n in names} for s in slots}
    for r in shots["launches"]:
        i = (r["launch_frame"] - offset - 1) // 3
        if r["slot"] in labels and 0 <= i < len(ticks):
            mine = labels[r["slot"]]
            mine["hub" if r["target"] == "own_hub" else "other"][i] += 1
            if r["outcome"] in ("scored", "missed"):
                mine[r["outcome"]][i] += 1
    cap, before, rows, pictures, hidden = cv2.VideoCapture(str(video)), None, [], [], 0
    for f in range(ticks[-1] + 1):
        ok, image = cap.read() if f in index or f + 1 in index else (cap.grab(), None)
        if not ok:
            break
        if f + 1 in index:
            before = image
        if f not in index:
            continue
        change, i = motion(image, before), index[f]
        for s in slots:
            views = {}
            box = robots[s]["box_visible"][f]
            if usable(box, robots[s]["visible_px"][f] or 0):
                views[0] = (image[:760], change[:760], [box[0], box[1] + FIELD_TOP, box[2], box[3] + FIELD_TOP])
            for v, name in enumerate(SIDES, 1):
                r = (alliance.get(f, {}).get(name) or {}).get("robots", {}).get(s)
                if r and usable(r.get("box_visible"), r.get("visible_px") or 0):
                    (x, y), (w, h) = cams[name]["place"], cams[name]["size"]
                    views[v] = (image[y:y + h, x:x + w], change[y:y + h, x:x + w], r["box_visible"])
            hidden += 0 not in views and bool(views)
            for v, (panel, moved, box) in views.items():
                ok, blob = cv2.imencode(".jpg", cut(panel, moved, box), [cv2.IMWRITE_JPEG_QUALITY, 86])
                pictures.append(blob.tobytes())
                rows.append((s, i, v))
    lost = sum(int(labels[s]["hub"][i]) for s in slots for i in range(len(ticks)))
    (out / f"{key}.pkl").write_bytes(pickle.dumps({"key": key, "ticks": len(ticks), "rows": rows, "pictures": pictures, "labels": labels,
                                                   "span": (start - offset, stop - offset), "simulated": True}))
    return key, len(rows), f"{hidden} robot-ticks seen only by a corner, {lost} hub shots"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packs", type=Path)
    p.add_argument("videos", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for pack in sorted(a.packs.glob("sim_*_training_*.zip")):
        video = a.videos / f"{pack.stem.replace('_training_', '_')}_broadcast_1080p.mp4"
        if video.exists() and not (a.out / f"{pack.name.split('_training_')[0].removeprefix('sim_')}.pkl").exists():
            jobs.append((pack, video, a.out))
    with ProcessPoolExecutor(a.jobs) as pool:
        for n, r in enumerate(pool.map(build, jobs[: a.limit]), 1):
            print(n, *r, flush=True)


if __name__ == "__main__":
    main()
