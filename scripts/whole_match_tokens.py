"""Recover unconstrained digit distributions from original broadcast bumper boxes."""

import argparse
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from scripts import hindsight as h
from scripts.whole_match_batch import read
from web.field import window_student as ws


def probabilities(reader, images):
    import torch

    from web.students.digit_reader import preprocess

    model = reader.model
    x = torch.from_numpy(np.stack([preprocess(c, reader.trim) for c in images])).to(
        next(model.parameters())
    )
    with torch.inference_mode():
        memory = model.encode(x)
        # Prefix only with the free-running decoder's own digits, never a roster number.
        strings, _ = model.greedy(memory)
        ids = model.tok.encode(strings, x.device, length=model.max_label_length)[:, :-1]
        steps = ids.shape[1]
        mask = torch.ones((steps, steps), device=x.device, dtype=torch.bool).triu(1)
        logits = model.head(model.decode(ids, memory, mask, None, tgt_query_mask=mask))
        return strings, logits.float().softmax(-1).cpu().numpy()


def extract(video, packet, device):
    from web.bumper_register import deinterlace_crop
    from web.students.digit_reader import DigitReader
    from web.students.paths import MODELS

    ckpt = MODELS / "s1_digits.pt"
    if (
        h.file_hash(video) != packet["video"]
        or h.file_hash(ckpt) != packet["weights"][1]
    ):
        raise ValueError("Video or reader mismatch")
    reader = DigitReader(ckpt, device=device, use_prior=False)
    by_frame = defaultdict(list)
    for i, r in enumerate(packet["reads"]):
        if r["confidence"] >= 0.5 and r["color"] in ("red", "blue"):
            by_frame[r["frame"]].append(i)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    refs, images, texts, values = [], [], [], []

    def flush():
        if images:
            strings, probs = probabilities(reader, images)
            texts.extend(strings)
            values.extend(probs)
            images.clear()

    try:
        for f in range(max(by_frame, default=-1) + 1):
            if not cap.grab():
                raise ValueError("Short broadcast")
            if f not in by_frame:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError("Failed to decode")
            for i in by_frame[f]:
                r = packet["reads"][i]
                u, v, w, height = packet["views"][r["view"]]
                a, b, c, d = ws.pad_box(r["box"], ws.PAD_BUMPER, w, height)
                images.append(
                    deinterlace_crop(image[v + b : v + d, u + a : u + c].copy())
                )
                refs.append(i)
                if len(images) == 64:
                    flush()
        flush()
    finally:
        cap.release()
    return {"ref": refs, "text": texts, "prob": np.asarray(values, dtype=np.float32)}


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--out", type=h.private, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for entry in read(args.plan):
        start = time.monotonic()
        m = entry["match"]
        if not re.fullmatch("[a-zA-Z0-9_-]+", m) or (args.out / (m + ".npz")).exists():
            raise ValueError("Bad or duplicate match")
        packet = read(Path(entry["reads"]))
        data = extract(
            Path(entry.get("video", Path("data/videos") / (m + ".mp4"))),
            packet,
            args.device,
        )
        elapsed = time.monotonic() - start
        np.savez_compressed(
            args.out / (m + ".npz"),
            **data,
            scan=h.file_hash(Path(entry["reads"])),
            device=args.device,
            seconds=elapsed,
        )
        print(m, len(data["ref"]), elapsed, flush=True)


if __name__ == "__main__":
    main()
