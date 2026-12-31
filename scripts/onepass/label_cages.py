"""Outline the climbing cages in the end-of-match panel of 2025 broadcasts with SAM 3, once and offline.

    python -m scripts.onepass.label_cages OUT VIDEO [VIDEO ...] [--per-match 8]

A cage hangs straight until a robot takes hold of it, so its tilt tells about every try to climb. OUT/images holds the panels,
OUT/cages/*.json the corners of each cage, its colour and the teacher's score. The small network learns from these.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ASK, KEEP = "rectangular metal frame", 0.2
TOP = {"2025gal": 733, "2025hop": 733}
ACROSS = (568, 784)  # left edge and width of the panel


def panel(image, event):
    top = TOP.get(event, 645)
    return image[top:1080, ACROSS[0]:ACROSS[0] + ACROSS[1]]


def cage(mask, picture):
    """{"corners", "side", "colour"} of a mask that is a cage by shape and paint, else None."""
    points = np.argwhere(mask)[:, ::-1].astype(np.float32)
    if len(points) < 60:
        return None
    (_, (a, b), _) = rect = cv2.minAreaRect(points)
    if min(a, b) < 6 or not 1.7 < max(a, b) / min(a, b) < 6.5:
        return None
    h, s, v = cv2.split(cv2.cvtColor(picture, cv2.COLOR_BGR2HSV))
    vivid = mask & (s > 90) & (v > 40)
    red, blue = (vivid & ((h < 9) | (h > 168))).sum() / mask.sum(), (vivid & (h > 98) & (h < 128)).sum() / mask.sum()
    if max(red, blue) < 0.3:
        return None
    return {"corners": cv2.boxPoints(rect).round(1).tolist(), "side": "red" if red > blue else "blue", "colour": round(float(max(red, blue)), 2)}


def pictures(video, count):
    from scripts.onepass.reef_data import clock_end

    end = clock_end(video)
    if end is None:
        return video.stem, []
    cap, out, rng = cv2.VideoCapture(str(video)), [], np.random.default_rng(sum(map(ord, video.stem)))
    for t in np.sort(rng.uniform(-17.5, 1.0, count)):
        cap.set(cv2.CAP_PROP_POS_MSEC, (end + t) * 1000)
        ok, image = cap.read()
        if ok:
            out.append((round(float(t), 2), panel(image, video.stem.split("_")[0]).copy()))
    return video.stem, out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("videos", type=Path, nargs="+")
    p.add_argument("--per-match", type=int, default=8)
    a = p.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / "cages").mkdir(exist_ok=True)
    todo = [v for v in a.videos if not list((a.out / "cages").glob(f"{v.stem}_*.json"))]
    teacher, begin, done, found = Sam3Processor(build_sam3_image_model(), confidence_threshold=KEEP), time.time(), 0, 0
    with ThreadPoolExecutor(5) as pool:
        for key, shots in pool.map(lambda v: pictures(v, a.per_match), todo):
            for t, image in shots:
                with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                    r = teacher.set_text_prompt(prompt=ASK, state=teacher.set_image(Image.fromarray(image[..., ::-1])))
                    masks, scores = r["masks"].cpu().numpy().reshape(-1, *image.shape[:2]) > 0, r["scores"].float().cpu().numpy()
                cages = [{**c, "score": round(float(s), 2)} for m, s in zip(masks, scores, strict=True) if (c := cage(m, image))]
                name = f"{key}_{t + 20:05.2f}"
                cv2.imwrite(str(a.out / "images" / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (a.out / "cages" / f"{name}.json").write_text(json.dumps({"t": t, "cages": cages}))
                done, found = done + 1, found + len(cages)
            print(key, done, "pictures", found, "cages", f"{time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    main()
