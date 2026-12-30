"""Offline PARSeq retries on ambiguous, already detected bumper boxes."""

from collections import defaultdict

import cv2

from scripts import hindsight as h
from web.field import window_student as ws


def retryable(x):
    # A correction is a candidate, never an independent confirmation.
    return bool(
        x["team"]
        and x["text"] != x["team"]
        and x["p"] >= 0.8
        and x["confidence"] >= 0.5
    )


def choose(x, tight, native):
    """Replace one decision, never append votes or change the proposed team."""
    if not retryable(x) or any(
        q["text"] != x["team"] or q["team"] != x["team"] or q["p"] < 0.95
        for q in (tight, native)
    ):
        return x
    return dict(x, text=tight["text"], p=min(tight["p"], native["p"]))


def alternatives(video, packet, frames, device):
    from web.bumper_register import deinterlace_crop
    from web.students.digit_reader import DigitReader
    from web.students.paths import MODELS

    ckpt = MODELS / "s1_digits.pt"
    if (
        h.file_hash(video) != packet["video"]
        or h.file_hash(ckpt) != packet["weights"][1]
    ):
        raise ValueError("Different recording or reader checkpoint")
    grid = set(frames)
    by_frame = defaultdict(list)
    for i, x in enumerate(packet["reads"]):
        if retryable(x) and x["frame"] in grid:
            by_frame[x["frame"]].append(i)
    if not by_frame:
        return []
    reader = DigitReader(ckpt, device=device, batch=48)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    pending = []
    result = []

    def flush():
        if not pending:
            return
        for j, mode in [(1, "tight"), (2, "native")]:
            prediction = reader.read(
                [u[j] for u in pending],
                [packet["roster"]] * len(pending),
                [packet["reads"][u[0]["ref"]]["color"] for u in pending],
            )
            for (row, _, _), q in zip(pending, prediction, strict=True):
                row[mode] = {"text": q["read"], "team": q["team"], "p": q["p"]}
        result.extend(row for row, _, _ in pending)
        pending.clear()

    try:
        for f in range(max(by_frame) + 1):
            if not cap.grab():
                raise ValueError("Incomplete recording")
            if f not in by_frame:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError("Failed to retrieve bumper frame")
            for i in by_frame[f]:
                x = packet["reads"][i]
                u, v, w, hgt = packet["views"][x["view"]]

                def crop(box, pad, u=u, v=v, w=w, hgt=hgt, image=image):
                    a, b, c, d = ws.pad_box(box, pad, w, hgt)
                    return image[v + b : v + d, u + a : u + c].copy()

                pending.append(
                    (
                        {"ref": i},
                        deinterlace_crop(crop(x["box"], 0.12)),
                        crop(x["box"], ws.PAD_BUMPER),
                    )
                )
                if len(pending) == 192:
                    flush()
        flush()
    finally:
        cap.release()
    return result


def adapted(packet, variants):
    rows = list(packet["reads"])
    seen = set()
    for x in variants:
        i = x["ref"]
        if (
            type(i) is not int
            or not 0 <= i < len(rows)
            or i in seen
            or not retryable(rows[i])
        ):
            raise ValueError("Invalid crop reference")
        seen.add(i)
        rows[i] = choose(rows[i], x["tight"], x["native"])
    return dict(packet, reads=rows)
