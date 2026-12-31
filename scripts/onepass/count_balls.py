"""Read the on-screen ball counter through whole recordings, ten times a second.

    python -m scripts.onepass.count_balls OUT_DIR VIDEO [VIDEO ...] [--jobs 5]

OUT_DIR/match.npz holds raw reads (-1 where unread) and settled counts [red, blue] per tick, and the frame of each tick.
"""

import argparse
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from web.field.onepass import ball_counter


def one(job):
    out, video = job
    cv2.setNumThreads(1)
    target = out / f"{video.stem}.npz"
    if target.exists():
        return video.stem, "done before", 0.0
    start, cap = time.time(), cv2.VideoCapture(str(video))
    count, fps, wide = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    pictures = []
    for share in np.linspace(0.12, 0.92, 14):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(count * share))
        ok, image = cap.read()
        if ok:
            pictures.append(image)
    bars = ball_counter.locate(pictures)
    if bars is None:
        return video.stem, "no counter", time.time() - start
    top, low = min(b[1] for b in bars.values()), max(b[1] + b[3] for b in bars.values())
    step = round(fps / 10)
    pipe = subprocess.Popen(["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-i", str(video), "-vf", f"select=not(mod(n\\,{step})),format=bgr24,crop={wide}:{low - top}:0:{top}",
                             "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    size, raw = wide * (low - top) * 3, []
    while len(data := pipe.stdout.read(size)) == size:
        strip = np.frombuffer(data, np.uint8).reshape(low - top, wide, 3)
        raw.append([ball_counter.read(strip[y - top:y - top + h, x:x + w]) for x, y, w, h in (bars["red"], bars["blue"])])
    pipe.wait()
    counts = np.stack([ball_counter.settle([r[j] for r in raw]) for j in range(2)])
    np.savez_compressed(target, raw=np.array([[-1 if v is None else v for v in r] for r in raw]).T, balls=counts, step=step, fps=fps)
    return video.stem, f"{counts[0, -1]} red, {counts[1, -1]} blue, {np.mean([v is not None for r in raw for v in r]):.0%} read", time.time() - start


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("videos", type=Path, nargs="+")
    p.add_argument("--jobs", type=int, default=5)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        for key, note, spent in pool.map(one, [(a.out, v) for v in a.videos]):
            print(key, note, f"{spent:.0f} s", flush=True)


if __name__ == "__main__":
    main()
