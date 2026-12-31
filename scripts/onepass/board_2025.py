"""Read the 2025 scoreboard of whole recordings ten times a second: algae, coral and score of both alliances.

    python -m scripts.onepass.board_2025 OUT VIDEO [VIDEO ...]

Only the strip with the graphics leaves the video decoder. OUT/<match>.json holds one row per tenth of a second, None where unread.
"""

import argparse
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from scripts.onepass.reef_data import clock_end
from web.field.onepass import ball_counter, reef_counters
from web.scoreboard import detect_regions

TALL, RATE = 160, 10


def strips(video, wide, tall):
    """Pictures of the top of the recording, RATE a second."""
    codec = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(video)],
                           capture_output=True, text=True, check=True).stdout.strip()
    pipe = subprocess.Popen(["ffmpeg", "-v", "error", "-c:v", f"{codec}_cuvid", "-crop", f"0x{tall - TALL}x0x0", "-i", str(video), "-vf",
                             f"fps={RATE},format=bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    size = TALL * wide * 3
    while len(raw := pipe.stdout.read(size)) == size:
        yield np.frombuffer(raw, np.uint8).reshape(TALL, wide, 3)
    pipe.wait()


def one(video, out):
    try:
        return read(video, out)
    except Exception as error:  # one odd recording must not end the batch
        return video.stem, f"failed: {type(error).__name__} {error}"


def read(video, out):
    start = time.time()
    cap = cv2.VideoCapture(str(video))
    wide, tall, count, pictures = int(cap.get(3)), int(cap.get(4)), int(cap.get(7)), []
    for share in np.linspace(0.2, 0.75, 8):
        cap.set(1, int(share * count))
        ok, image = cap.read()
        pictures += [image] if ok else []
    at = reef_counters.locate(pictures)
    boards = [b for p in pictures if (b := detect_regions(p))]
    if not at or len(at) < 2 or len(boards) < 3:
        return video.stem, f"no scoreboard: counters {sorted(at or ())}, score seen {len(boards)} times"
    score = {s: np.median([b[f"{s}_center"] for b in boards], axis=0).astype(int) for s in ("red", "blue")}
    boxes = {(s, n): b for s, pair in at.items() for n, b in zip(("algae", "coral"), pair, strict=True)} | {(s, "score"): b for s, b in score.items()}
    if any(y + h > TALL for _, y, _, h in boxes.values()):
        return video.stem, f"graphics lower than the strip: {({' '.join(k): [int(v) for v in b] for k, b in boxes.items()})}"
    rows, spent = {f"{s} {n}": [] for s, n in boxes}, 0.0
    for strip in strips(video, wide, tall):
        t = time.perf_counter()
        for (s, n), (x, y, w, h) in boxes.items():
            look = ball_counter.read if n == "score" else reef_counters.read
            rows[f"{s} {n}"].append(look(strip[y:y + h, x:x + w]))
        spent += time.perf_counter() - t
    ticks = len(next(iter(rows.values())))
    (out / f"{video.stem}.json").write_text(json.dumps({"end": clock_end(video), "rate": RATE, "boxes": {" ".join(k): [int(v) for v in b] for k, b in boxes.items()}, "rows": rows}))
    return video.stem, f"{ticks} ticks, read {({k: round(sum(v is not None for v in r) / max(1, ticks), 2) for k, r in rows.items()})}, reading {spent:.1f} s of {time.time() - start:.0f} s"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("videos", type=Path, nargs="+")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
        for name, note in pool.map(one, a.videos, [a.out] * len(a.videos)):
            print(name, note, flush=True)


if __name__ == "__main__":
    main()
