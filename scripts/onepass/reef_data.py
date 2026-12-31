"""Straightened reef pictures of whole 2025 matches with what the official result says about every branch.

    python -m scripts.onepass.reef_data OUT MAIN_CALS VIDEO [VIDEO ...] [--jobs 6]

A branch empty at the end was empty all along. One filled in auto is filled from then on. In between is unknown (-1).
OUT/match.npz: times, views, label [views, times, 36], spots, facing, ends. OUT/match.bin: the JPEG bytes.
"""

import argparse
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

RATE = 2.0  # pictures a second
TOP = {"2025gal": 733, "2025hop": 733}  # where the lower panels start, 645 elsewhere
SLOTS = [(level, b) for level in ("L2", "L3", "L4") for b in "ABCDEFGHIJKL"]


def clock_end(video, tops=(20, 134), tries=16):
    """Video second at which the match clock reaches 0:00, from the digits on the scoreboard."""
    from web.field.onepass import ball_counter
    from web.field.onepass.job import find_scoreboard

    board = find_scoreboard(video)
    if board is None:
        return None
    x, y, w, h = board["match_clock"]
    cap, found = cv2.VideoCapture(str(video)), []
    for t in np.linspace(*tops, tries):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, image = cap.read()
        if not ok:
            continue
        marks = [m for m in ball_counter.glyphs(255 - image[y:y + h, x:x + w]) if not m[2]]
        if len(marks) != 3:
            continue
        names, known = ball_counter.examples()
        z = np.stack([m[0].astype(np.float32).ravel() for m in marks])
        z -= z.mean(1, keepdims=True)
        fit = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-6) @ known.T
        a, b, c = (int(names[i]) for i in fit.argmax(1))
        if fit.max(1).min() > 0.7 and b < 6 and 60 * a + 10 * b + c <= 135:
            found.append(t + 60 * a + 10 * b + c + 0.5)
    if len(found) < 4:
        return None
    middle = float(np.median(found))
    near = [v for v in found if abs(v - middle) < 1.5]
    return float(np.mean(near)) if len(near) >= 4 else None


def truth(result, side, times, end):
    """[times, 36] of 1 filled, 0 empty, -1 unknown."""
    r = result["reef"][side]
    auto, final = ({(level, b) for level, row in r[k]["branches"].items() for b in row} for k in ("auto", "final"))
    out = np.full((len(times), 36), -1, np.int8)
    for i, slot in enumerate(SLOTS):
        if slot not in final and slot not in auto:
            out[:, i] = 0
        elif slot in auto and slot in final:
            out[times > end - 134, i] = 1
            out[times < end - 153, i] = 0
        elif slot in final:
            out[times < end - 153, i] = 0
            out[times > end + 1.0, i] = 1
    return out


def one(job):
    from web.field import season
    from web.field.calibration import CameraCalibration
    from web.field.field_model import FieldModel
    from web.field.onepass import barge_cams, lens_check
    from web.field.onepass.reef_view import ReefView

    cv2.setNumThreads(1)
    video, out, mains, ends_only = job
    key, start = video.stem, time.time()
    if (out / f"{key}.npz").exists():
        return key, "done before"
    event = key.split("_")[0]
    result = json.loads((video.parent / "reef_gt.json").read_text()).get(key)
    end = clock_end(video)
    if result is None or end is None:
        return key, "no result" if result is None else "clock not read"
    layout = season.season_for_event(event).tag_layout
    fm, y0 = FieldModel.load(layout), TOP.get(event, 645)
    tall, change = 1080 - y0, end - 20.0
    panels = {"wide": {"left": (0, y0, 955, tall), "right": (965, y0, 955, tall)}, "narrow": {"left": (0, y0, 568, tall), "right": (1352, y0, 568, tall)}}
    views, notes = [], {}
    for name, (a, b) in {"wide": (end - 150, change - 6), "narrow": (change + 5, end - 0.5)}.items():
        seen = lens_check.moments(video, panels[name], (a, b), count=9)
        for n, crop in panels[name].items():
            cal, note = barge_cams.solve(lens_check.median([p[n] for _, p in seen]), fm)
            notes[f"{name} {n}"] = note.get("error_px") if cal else note["reason"]
            if cal is not None:
                span = (end - 160, change - 2.5) if name == "wide" else (change + 3.0, end + 1.5)
                views.append((ReefView(cal, note["reef"], layout, "barge"), crop, span))
    main = mains / f"{key}.json"
    doc = json.loads(main.read_text()) if main.exists() else {"cameras": {}}
    if "main" in doc["cameras"] and len(doc["notes"]["main"].get("tags") or ()) >= 5:  # fewer cannot vouch for a whole lens
        cal = CameraCalibration.from_json(doc["cameras"]["main"])
        crop = tuple(cal.crop_region)
        views += [(ReefView(cal, side, layout, "main"), crop, (end - 160, end + 1.5)) for side in ("red", "blue")]
    if not views:
        return key, f"no camera {notes}"
    fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS)
    step = round(fps / (4 * RATE if ends_only else RATE))
    pipe = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{max(0, end - 161):.3f}", "-to", f"{end + 2:.3f}", "-i", str(video), "-vf", f"select=not(mod(n\\,{step})),format=bgr24",
                             "-fps_mode", "passthrough", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    size, i, blobs, rows, times = 1920 * 1080 * 3, 0, [], [], []
    while len(data := pipe.stdout.read(size)) == size:
        image, t = np.frombuffer(data, np.uint8).reshape(1080, 1920, 3), max(0, end - 161) + i * step / fps
        wanted = not ends_only or -133.5 <= t - end <= -131 or -1.5 <= t - end  # when the official result knows every place
        for v, (view, (x, y, w, h), (a, b)) in enumerate(views):
            if wanted and a <= t <= b:
                blobs.append(cv2.imencode(".jpg", view.cut(image[y:y + h, x:x + w]), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
                rows.append((v, i))
        times.append(t)
        i += 1
    pipe.wait()
    times = np.array(times)
    (out / f"{key}.bin").write_bytes(b"".join(blobs))
    np.savez_compressed(out / f"{key}.npz", times=times - end, rows=np.array(rows, np.int32), ends=np.cumsum([0, *map(len, blobs)]),
                        kinds=[v[0].kind for v in views], sides=[v[0].side for v in views], spots=np.stack([v[0].spots for v in views]), facing=np.stack([v[0].facing for v in views]),
                        red=truth(result, "red", times, end), blue=truth(result, "blue", times, end))
    return key, f"{[v[0].kind + ' ' + v[0].side for v in views]} {notes} {len(blobs)} pictures {sum(map(len, blobs)) / 1e6:.0f} MB {time.time() - start:.0f} s"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("mains", type=Path)
    p.add_argument("videos", type=Path, nargs="+")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--ends-only", action="store_true", help="Only the moments after auto and after the match, for many more reef states")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        for key, note in pool.map(one, [(v, a.out, a.mains, a.ends_only) for v in a.videos]):
            print(key, note, flush=True)


if __name__ == "__main__":
    main()
