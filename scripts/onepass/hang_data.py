"""Pictures of robots in the 2025 climb panel, with the official result as the label: hanging on a cage at the buzzer or not.

    python -m scripts.onepass.hang_data OUT VIDEO [VIDEO ...]

Every robot is named by reading its bumper in the same picture. Nobody labels anything: after the buzzer a robot that climbed hangs and
one that did not stands. The seconds before are kept too, without a label: the network finds out itself when each climb began.
OUT/<match>.npz holds rows (second, team, colour, box, official) and the crops as JPEG.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

TOP = {"2025gal": 733, "2025hop": 733}
ACROSS = (568, 784)
TIMES = [*np.arange(-18.5, -0.9, 1.0), *np.arange(-0.4, 2.7, 0.5)]


def pictures(video):
    from scripts.onepass.reef_data import clock_end

    key = video.stem
    end = clock_end(video)
    if end is None:
        return key, None
    cap, top, out = cv2.VideoCapture(str(video)), TOP.get(key.split("_")[0], 645), []
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, round((end + TIMES[0]) * fps))
    want, at = [round((end + t) * fps) for t in TIMES], round((end + TIMES[0]) * fps)
    for t, f in zip(TIMES, want, strict=True):
        while at < f and cap.grab():
            at += 1
        ok, image = cap.read()
        at += 1
        if not ok:
            break
        out.append((t, image[top:1080, ACROSS[0]:ACROSS[0] + ACROSS[1]].copy()))
    return key, out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("videos", type=Path, nargs="+")
    a = p.parse_args()
    from web.bumper_register import deinterlace_crop
    from web.field import window_student as ws
    from web.field.onepass import engine
    from web.field.onepass.hang_net import crop

    a.out.mkdir(parents=True, exist_ok=True)
    models = engine.Models(unified="models/onepass/detector_2025.pt", fields=["main", "corners"], cloth_conf=0.3, raw=True)
    truth, begin, total = {}, time.time(), 0
    todo = [v for v in a.videos if not (a.out / f"{v.stem}.npz").exists()]
    with ThreadPoolExecutor(4) as pool:
        for key, shots in pool.map(pictures, todo):
            event = key.split("_")[0]
            if event not in truth:
                truth[event] = json.loads((a.videos[0].parents[1] / event / "reef_gt.json").read_text())
            if not shots or key not in truth[event]:
                print(key, "clock not read", flush=True)
                continue
            doc = truth[event][key]
            official = {t[3:]: e for s in ("red", "blue") for t, e in zip(doc["teams"][s], doc["reef"][s]["endgame"], strict=True)}
            teams = {s: sorted(t[3:] for t in doc["teams"][s]) for s in ("blue", "red")}
            found = models.boxes([ws.field_frame(i) for _, i in shots], True)
            ask = []
            for n, ((_, image), (robots, cloth)) in enumerate(zip(shots, found, strict=True)):
                h, w = image.shape[:2]
                for box, conf, side in cloth:
                    if min(box[2] - box[0], box[3] - box[1]) < 7:
                        continue
                    x0, y0, x1, y1 = ws.pad_box(box, ws.PAD_BUMPER, w, h)
                    mid = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                    body = [r for r in robots if r[0][0] <= mid[0] <= r[0][2] and r[0][1] <= mid[1] <= r[0][3] + 6]
                    if body:
                        body = min(body, key=lambda r: abs(r[0][3] - box[3]))
                        ask.append((n, side, body[0], deinterlace_crop(image[y0:y1, x0:x1].copy())))
            answers = models.reader.read([q[3] for q in ask], [teams] * len(ask), [q[1] for q in ask]) if ask else []
            best = {}
            for (n, side, body, _), r in zip(ask, answers, strict=True):
                if r["team"] and r["p"] > 0.9 and r["p"] > best.get((n, r["team"]), (0,))[0]:
                    best[n, r["team"]] = (float(r["p"]), side, body)
            rows, blobs = [], []
            for (n, team), (sure, side, body) in sorted(best.items()):
                rows.append((round(float(shots[n][0]), 2), team, side, *[round(float(v), 1) for v in body], official.get(team, "?"), round(sure, 3)))
                blobs.append(cv2.imencode(".jpg", crop(shots[n][1], body), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
            np.savez(a.out / f"{key}.npz", rows=np.array(json.dumps(rows)), ends=np.cumsum([0, *map(len, blobs)]), jpeg=np.frombuffer(b"".join(blobs), np.uint8))
            total += len(rows)
            print(key, len(rows), "robots named", total, f"{time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    main()
