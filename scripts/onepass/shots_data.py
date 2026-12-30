"""Cut robot crops with motion and launch labels from local broadcasts and public FRC Vision Scout exports.

    python -m scripts.onepass.shots_data SITE OUT [--matches 60] [--jobs 2]

One row per robot and 0.1 s: a 96 px picture around and above the robot, the change since 33 ms earlier, and how many
balls the export says it sent to its own hub or passed in that tenth of a second. Ambiguous launches are masked out.
"""

import argparse
import json
import pickle
import random
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.onepass.export_crops import HELD, VIDEOS
from scripts.onepass.looks_data import EVENTS
from web.field.onepass.shots import cut, motion

GOLD = {"2026cur_qm22", "2026cur_qm84"}  # hand-labelled firing seconds


def build(job):
    cv2.setNumThreads(1)
    key, source, archive, youtube, out = job
    event = key.split("_")[0]
    with zipfile.ZipFile(archive) as z:
        try:
            meta, data = (json.loads(z.read(f"{event}/{key}/{n}.json")) for n in ("meta", "frames"))
        except KeyError:
            return key, 0, "not in the archive"
    cap = cv2.VideoCapture(str(source))
    fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    ratio = round(fps / meta["fps"])
    if youtube != meta["youtube"]["id"] or meta["youtube"]["offset_s"] or (meta.get("broadcast_stalls") or {}).get("cuts"):
        return key, 0, "different recording"
    if ratio not in (1, 2) or abs(ratio * meta["frames"] - count) > 2 * ratio or round(meta["fps"]) != 30:
        return key, 0, "different clock"
    tracks, first, last = data["tracks"], data["tracks_f0"], data["tracks_f1"]
    ix = {n: i for i, n in enumerate(data["launches"]["fields"])}
    ticks = list(range(first, last - 2, 3))
    hub, away = ({s: np.zeros(len(ticks), np.int16) for s in tracks} for _ in range(2))
    unsure = {s: np.zeros(len(ticks), bool) for s in tracks}
    for r in data["launches"]["rows"]:
        i = (r[ix["launch_frame"]] - first) // 3
        if not 0 <= i < len(ticks):
            continue
        if (s := r[ix["slot"]]) in tracks:
            (hub if r[ix["target"]] == "own_hub" else away)[s][i] += 1
        elif r[ix["unassigned_reason"]] in ("ambiguous", "stream"):
            for s in str(r[ix["candidates"]] or "").split(";"):
                if s in unsure:
                    unsure[s][max(0, i - 1):i + 2] = True
    rows, pictures = [], []
    wanted = {t * ratio: i for i, t in enumerate(ticks)}
    back = 2 if ratio == 2 else 1  # 33 ms: one frame at 30, two at 60 where neighbours can repeat
    before = None
    for f in range(ticks[-1] * ratio + 1):
        if not cap.grab():
            break
        if f + back in wanted:
            ok, before = cap.retrieve()
        if f not in wanted or before is None:
            continue
        ok, image = cap.retrieve()
        i = wanted[f]
        k = ticks[i] - first
        change = motion(image[:760], before[:760])
        for s, t in tracks.items():
            box = [t[f"b{j}"][k] for j in range(4)]
            if None in box or min(box[2] - box[0], box[3] - box[1]) < 24:
                continue
            ok, blob = cv2.imencode(".jpg", cut(image[:760], change, box), [cv2.IMWRITE_JPEG_QUALITY, 86])
            pictures.append(blob.tobytes())
            rows.append((s, i, int(hub[s][i]), int(away[s][i]), bool(unsure[s][i]), t["x"][k], t["y"][k], *box))
    teams = {s: str(meta["robots"][s]["team"]) for s in tracks}
    out.joinpath(f"{key}.pkl").write_bytes(pickle.dumps({"key": key, "ticks": len(ticks), "rows": rows, "pictures": pictures,
                                                         "teams": teams, "tick_s": 0.1}))
    return key, len(rows), f"{sum(map(len, pictures)) / 1e6:.0f} MB, {int(sum(r[2] for r in rows))} hub, {int(sum(r[3] for r in rows))} other"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--matches", type=int, default=60, help="Per event")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    by_event = {}
    for r in json.loads((a.site / "index.json").read_text())["matches"]:
        key, event = r["id"], r["event_key"]
        source = next((d / f"{key}.mp4" for d in VIDEOS if (d / f"{key}.mp4").exists()), None)
        archive = a.site / f"{event}.zip"
        if source and archive.exists() and key not in HELD | GOLD and event not in EVENTS:
            by_event.setdefault(event, []).append((key, source, archive, r["youtube_id"], a.out))
    rng, jobs = random.Random(2102), []
    for event in sorted(by_event):
        rows = sorted(by_event[event])
        rng.shuffle(rows)
        jobs += rows[: a.matches]
    jobs = [j for j in jobs if not (a.out / f"{j[0]}.pkl").exists()][: a.limit]
    print(len(jobs), "matches", flush=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        for i, (key, n, note) in enumerate(pool.map(build, jobs), 1):
            print(i, key, n, note, flush=True)


if __name__ == "__main__":
    main()
