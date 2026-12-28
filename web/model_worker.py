"""Model bindings for the native scorer. Invoked over private stdin/stdout pipes.

Each input is a JSON header followed by one packed uint8 BGR tensor. Responses
are newline-delimited JSON. The caller supplies checkpoints and prediction
parameters. This module owns model instances, never matches or job state.
"""

from __future__ import annotations

import json
import os
import sys
from typing import BinaryIO


class Models:
    def __init__(self):
        self.detectors = {}
        self.ocr = None

    def predict(self, header, frame):
        op = header["op"]
        if op == "detect":
            from ultralytics import YOLO

            from web.device import place_detector

            path = header["weights"]
            if path not in self.detectors:
                self.detectors[path] = place_detector(YOLO(path))
            result = self.detectors[path](frame, **header["options"])[0]
            return {"names": result.names, "boxes": result.boxes.data.cpu().tolist()}
        if op == "read":
            if self.ocr is None:
                import easyocr
                import torch

                self.ocr = easyocr.Reader(
                    ["en"], gpu=torch.cuda.is_available(), verbose=False
                )
            readings = self.ocr.readtext(frame, **header["options"])
            return {
                "readings": [
                    {
                        "text": text,
                        "confidence": float(conf),
                        "points": [[float(x), float(y)] for x, y in points],
                    }
                    for points, text, conf in readings
                ]
            }
        raise ValueError("unknown model operation")


def serve(reader: BinaryIO, writer: BinaryIO) -> None:
    import numpy as np

    models = Models()
    while line := reader.readline(65536):
        if not line.endswith(b"\n"):
            raise ValueError("incomplete worker header")
        header = json.loads(line)
        w, h = header["width"], header["height"]
        if not (0 < w <= 32768 and 0 < h <= 32768 and w * h <= 128 * 1024 * 1024):
            raise ValueError("invalid tensor dimensions")
        pixels = bytearray(w * h * 3)
        if reader.readinto(pixels) != len(pixels):
            raise EOFError("incomplete tensor")
        try:
            frame = np.frombuffer(pixels, dtype=np.uint8).reshape(h, w, 3)
            result = models.predict(header, frame)
            response = json.dumps(result, separators=(",", ":"), allow_nan=False)
        except (
            OSError,
            ImportError,
            TypeError,
            ValueError,
            RuntimeError,
            KeyError,
            AssertionError,
        ) as exc:
            response = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
        writer.write(response.encode("utf-8") + b"\n")
        writer.flush()


if __name__ == "__main__":
    # Native libraries and model loaders may log to fd 1, even when verbose
    # mode is disabled. Reserve a separate descriptor for framed replies.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as replies:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        serve(sys.stdin.buffer, replies)
