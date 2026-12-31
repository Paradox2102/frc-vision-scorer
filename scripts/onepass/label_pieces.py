"""Label coral and algae in real 2025 broadcasts with SAM 3, once and offline. The small detector learns from the result.

    python -m scripts.onepass.label_pieces OUT VIDEO [VIDEO ...] [--per-match 14]

OUT/images/*.jpg are camera panels, OUT/pieces/*.json the boxes [x0, y0, x1, y1, score] per class. Nothing here runs with a match.
"""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

ASK = {"coral": "white tube", "algae": "teal ball"}
KEEP = 0.25  # low answers are stored too, so the cut-off can be chosen later
TOP = {"2025gal": 733, "2025hop": 733}


def panels(event):
    top = TOP.get(event, 645)
    return {"main": (0, 0, 1920, top), "left": (0, top, 955, 1080 - top), "right": (965, top, 955, 1080 - top)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("videos", type=Path, nargs="+")
    p.add_argument("--per-match", type=int, default=14)
    a = p.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / "pieces").mkdir(exist_ok=True)
    teacher, begin, done = Sam3Processor(build_sam3_image_model(), confidence_threshold=KEEP), time.time(), 0
    for video in a.videos:
        rng = np.random.default_rng(sum(map(ord, video.stem)))
        cap = cv2.VideoCapture(str(video))
        for t in np.sort(rng.uniform(8, 138, a.per_match)):  # before the panels change for the end of the match
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, image = cap.read()
            if not ok:
                continue
            for name, (x, y, w, h) in panels(video.stem.split("_")[0]).items():
                if name != "main" and rng.random() < 0.4:
                    continue
                key = f"{video.stem}_{int(t * 10):04d}_{name}"
                if (a.out / "pieces" / f"{key}.json").exists():
                    continue
                panel, found = image[y:y + h, x:x + w], {}
                with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                    state = teacher.set_image(Image.fromarray(panel[..., ::-1]))
                    for kind, words in ASK.items():
                        r = teacher.set_text_prompt(prompt=words, state=state)
                        found[kind] = np.c_[r["boxes"].float().cpu().numpy(), r["scores"].float().cpu().numpy()].round(3).tolist()
                cv2.imwrite(str(a.out / "images" / f"{key}.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 90])
                (a.out / "pieces" / f"{key}.json").write_text(json.dumps({"size": [w, h], "asked": ASK, **found}))
                done += 1
        print(video.stem, done, f"{time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    main()
