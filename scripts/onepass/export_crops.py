"""Cut labelled robot crops from local broadcasts using public FRC Vision Scout exports.

    python -m scripts.onepass.export_crops SITE OUT [--jobs 2] [--events 2026cur ...]

SITE holds index.json and the event ZIPs from data.frcscout.app. A crop needs a confirmed team, a detector box
and the same YouTube recording as our file. Heading and position come along for the angle model.
"""

import argparse
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.onepass.looks_data import EVENTS, MATCHES

# Everything the benchmark scores stays out of training.
HELD = MATCHES | {"2026capoh_qm31", "2026casgv_qm31", "2026cc_qm42", "2026okok_qm33"}
VIDEOS = (Path("data/videos"), Path("data/test_footage"))
EVERY = 0.8  # seconds between looks at one robot
CLEAR = 0.15  # largest share of a crop another robot may cover


def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h) / max(1, (a[2] - a[0]) * (a[3] - a[1]))


def cut(job):
    import cv2

    cv2.setNumThreads(2)
    key, source, archive, youtube, out = job
    event = key.split("_")[0]
    with zipfile.ZipFile(archive) as z:
        names = {n.split("/")[-2] + "/" + n.split("/")[-1]: n for n in z.namelist() if n.count("/") >= 1}
        try:
            meta, data = (json.loads(z.read(names[f"{key}/{n}.json"])) for n in ("meta", "frames"))
        except KeyError:
            return key, 0, "not in the archive"
    cap = cv2.VideoCapture(str(source))
    fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    ratio = round(fps / meta["fps"])
    if youtube != meta["youtube"]["id"] or meta["youtube"]["offset_s"] or (meta.get("broadcast_stalls") or {}).get("cuts"):
        return key, 0, "different recording"
    if ratio not in (1, 2) or abs(ratio * meta["frames"] - count) > 2 * ratio:
        return key, 0, f"frame counts differ: {meta['frames']} x{ratio}, {count:.0f}"
    tracks, first = {s: t for s, t in data["tracks"].items() if s in ("R1", "R2", "R3", "B1", "B2", "B3")}, data["tracks_f0"]
    heads, step = data.get("headings") or {"robots": {}, "f0": 0, "step": 6}, max(1, round(EVERY * meta["fps"]))
    wanted = {}
    for i in range(0, data["tracks_f1"] - first + 1, step):
        boxes = {s: [t[f"b{j}"][i] for j in range(4)] for s, t in tracks.items()}
        boxes = {s: b for s, b in boxes.items() if None not in b}
        for s, b in boxes.items():
            if tracks[s]["id_state"][i] != "C" or min(b[2] - b[0], b[3] - b[1]) < 32:
                continue
            if any(overlap(b, q) > CLEAR for r, q in boxes.items() if r != s):
                continue
            wanted.setdefault((first + i) * ratio, []).append((s, b, i))
    folder = out / event / (key + "s")
    (folder / "crops").mkdir(parents=True, exist_ok=True)
    roster = {side: sorted(str(meta["robots"][s]["team"]) for s in tracks if s[0] == side[0].upper()) for side in ("red", "blue")}
    n, last = 0, max(wanted, default=-1)
    with (folder / "manifest.jsonl").open("w") as man, (folder / "labels_robot.jsonl").open("w") as lab:
        for f in range(last + 1):
            if not cap.grab():
                break
            if f not in wanted:
                continue
            ok, image = cap.retrieve()
            for s, b, i in wanted[f] if ok else ():
                w, h = b[2] - b[0], b[3] - b[1]
                x0, y0 = max(0, int(b[0] - 0.1 * w)), max(0, int(b[1] - 0.1 * h))
                x1, y1 = min(image.shape[1], int(b[2] + 0.1 * w)), min(image.shape[0], int(b[3] + 0.1 * h))
                crop = image[y0:y1, x0:x1]
                if min(crop.shape[:2]) < 24:
                    continue
                team, path = str(meta["robots"][s]["team"]), folder / "crops" / f"{s}_f{f}.jpg"
                cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
                turn = heads["robots"].get(s)
                j = round((first + i - heads["f0"]) / heads["step"])
                known = turn and 0 <= j < len(turn["deg"])
                rel = str(path.relative_to(out))
                man.write(json.dumps({"path": rel, "event": event, "match_key": folder.name, "detector": "robot",
                                      "t_sec": f / fps, "tracklet_id": f"{s}_{f // round(2 * fps)}", "roster": roster, "box": b,
                                      "frame": f, "xy": [tracks[s]["x"][i], tracks[s]["y"][i]],
                                      "deg": turn["deg"][j] if known else None, "sure": turn["sure"][j] if known else "-"}) + "\n")
                lab.write(json.dumps({"path": rel, "team": team, "off_alliance": False}) + "\n")
                n += 1
    (folder / "summary.json").write_text("{}")
    return key, n, ""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--events", nargs="*")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    jobs = []
    for r in json.loads((a.site / "index.json").read_text())["matches"]:
        key, event = r["id"], r["event_key"]
        archive = a.site / f"{event}.zip"
        source = next((d / f"{key}.mp4" for d in VIDEOS if (d / f"{key}.mp4").exists()), None)
        if source and archive.exists() and key not in HELD and event not in EVENTS and (not a.events or event in a.events):
            if not (a.out / event / (key + "s") / "summary.json").exists():
                jobs.append((key, source, archive, r["youtube_id"], a.out))
    jobs = jobs[: a.limit]
    print(len(jobs), "matches", flush=True)
    total = 0
    with ProcessPoolExecutor(a.jobs) as pool:
        for i, (key, n, why) in enumerate(pool.map(cut, jobs), 1):
            total += n
            if why or i % 20 == 0:
                print(i, key, n, total, why, flush=True)
    print("done", total, "crops")


if __name__ == "__main__":
    main()
