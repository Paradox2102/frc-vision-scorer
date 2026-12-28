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
        self.vlm = None
        self.digit_path = None
        self.sam = None
        self.image_masks = None
        self.embedders = {}
        self.launch_net = None
        self.field_detectors = {}

    def field_keypoints(self, header, frame):
        from web.students.field_keypoints import FieldKeypointDetector

        weights = header["weights"]
        if weights not in self.field_detectors:
            self.field_detectors[weights] = FieldKeypointDetector(weights)
        detector = self.field_detectors[weights]
        if header["op"] == "field_spec":
            return {"field_spec": {
                "season": detector.season,
                "names": detector.keypoint_names,
                "count": detector.num_keypoints,
                "height": detector.input_hw[0],
                "width": detector.input_hw[1],
            }}
        coords, scores, _ = detector.predict_canvas(frame)
        return {"vectors": coords.tolist(), "probabilities": scores.tolist()}

    def digits(self, header, frame):
        import torch
        from web.model_device import best_device
        from web.students.parseq import PARSeq

        path = header["weights"]
        if self.digit_path != path:
            ck = torch.load(path, map_location="cpu", weights_only=True)
            net = PARSeq(**ck["config"])
            net.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
            net.to(best_device()).eval()
            if next(net.parameters()).is_cuda:
                net.half()
            prior = ck.get("prior")
            self.bank = None
            self.bias = {}
            if prior is not None:
                bank = (
                    torch.as_tensor(prior["bank"]).float().div_(255).sub_(0.5).div_(0.5)
                )
                with torch.no_grad():
                    x = bank.permute(0, 3, 1, 2).to(next(net.parameters()))
                    self.bank = net.encode(x)
            self.spec = {
                "rules": (prior or ck)["rules"],
                "use_colour": ck.get("use_colour", True),
                "trim": float(ck.get("trim", 0)),
                "lam": float((prior or {}).get("lam", 0)),
            }
            self.digit_path = path
            self.digit_model = net
        if header["op"] == "digit_spec":
            return {"spec": self.spec}
        net = self.digit_model
        teams = header["options"]["teams"]
        with torch.no_grad():
            # The input is a stack of 32x128 BGR tiles. Only tensor layout,
            # normalization, and the network forward passes happen here.
            x = torch.from_numpy(frame.reshape(-1, 32, 128, 3)).flip(-1)
            x = x.float().div_(255).sub_(0.5).div_(0.5)
            x = x.permute(0, 3, 1, 2).to(next(net.parameters()))
            encoded = net.encode(x)
            lp = net.score_strings(encoded, [teams] * len(x))
            tokens = net.greedy_ids(encoded).tolist() if header["options"].get("decode") else []
            if self.bank is not None:
                missing = sorted(set(teams).difference(self.bias))
                for i in range(0, len(missing), 8):
                    chunk = missing[i : i + 8]
                    logits = net.score_strings(self.bank, [chunk] * len(self.bank))
                    self.bias.update(zip(chunk, logits.float().mean(0).cpu().tolist()))
        return {
            "logp": lp.cpu().tolist(),
            "digit_ids": tokens,
            "bias": [self.bias.get(k, 0.0) for k in teams],
        }

    def dino(self, header, frame):
        """Use the checkpoint's image transform and the unpooled CLS token."""
        import torch
        from web.model_device import best_device

        path = header["weights"]
        timm_model = path.startswith("timm/")
        if path not in self.embedders:
            if timm_model:
                import timm

                net = timm.create_model(path, pretrained=True, num_classes=0)
                cfg = timm.data.resolve_model_data_config(net)
                preprocess = timm.data.create_transform(**cfg, is_training=False)
            else:
                from transformers import AutoImageProcessor, AutoModel

                preprocess = AutoImageProcessor.from_pretrained(path)
                net = AutoModel.from_pretrained(path)
            self.embedders[path] = (net.to(best_device()).eval(), preprocess)
        if header["op"] == "embed_spec":
            return {}
        net, preprocess = self.embedders[path]
        p = next(net.parameters())
        crops, top = [], 0
        for w, h in header["options"]["shapes"]:
            crops.append(frame[top : top + h, :w, ::-1].copy())
            top += h
        with torch.inference_mode():
            if timm_model:
                from PIL import Image

                x = torch.stack([preprocess(Image.fromarray(c)) for c in crops])
                cls = net.forward_features(x.to(p))[:, 0]
            else:
                x = preprocess(images=crops, return_tensors="pt").to(p.device, p.dtype)
                cls = net(**x).last_hidden_state[:, 0]
            rows = torch.nn.functional.normalize(cls, dim=1)
            return {"vectors": rows.float().cpu().tolist()}

    def embeddings(self, header, frame):
        import torch
        from pathlib import Path
        from web.model_device import best_device
        from web.student_models import load_net

        path = header["weights"]
        if path not in self.embedders:
            device = best_device()
            net, ck = load_net(Path(path), device)
            size = int((ck.get("input") or {}).get("size", 224))
            if device.startswith("cuda"):
                net.half()
                if getattr(net, "head_mode", "mlp") == "bnneck":
                    net.proj.float()
            self.embedders[path] = (net, size)
        net, size = self.embedders[path]
        if header["op"] == "embed_spec":
            return {"width": size}
        x = (
            torch.from_numpy(frame.reshape(-1, size, size, 3))
            .flip(-1)
            .float()
            .div_(255)
        )
        x = (x - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor(
            [0.229, 0.224, 0.225]
        )
        x = x.permute(0, 3, 1, 2).contiguous().to(next(net.parameters()))
        with torch.inference_mode():
            return {"vectors": net(x).float().cpu().tolist()}

    def launch(self, header, frame):
        import torch

        if self.launch_net is None:
            from web.student_models import make_launch_net
            from web.model_device import best_device

            state = torch.load(header["weights"], weights_only=True, map_location="cpu")
            net = make_launch_net()
            net.load_state_dict(state["state_dict"])
            self.launch_net = net.eval().to(best_device())
        p = next(self.launch_net.parameters())
        x = torch.from_numpy(frame.reshape(-1, 18, 96, 96)).to(p).div_(255)
        scalars = torch.tensor(
            header["options"]["scalars"], device=p.device, dtype=p.dtype
        )
        with torch.inference_mode():
            return {
                "probabilities": self.launch_net(x, scalars).sigmoid().cpu().tolist()
            }

    def predict(self, header, frame):
        op = header["op"]
        if op == "model_device":
            from web.model_device import best_device

            return {"device": best_device()}
        if op in {"embed_spec", "embed"}:
            if header["options"].get("dinov3"):
                return self.dino(header, frame)
            return self.embeddings(header, frame)
        if op in {"field_spec", "field_keypoints"}:
            return self.field_keypoints(header, frame)
        if op.startswith("bench_"):
            from web.model_bench import tensor_probe

            return {"benchmark": tensor_probe(self, op, header["options"])}
        if op == "launch":
            return self.launch(header, frame)
        if op == "sam_overlay":
            if self.image_masks is None:
                from web.mask_model import ImageMasks

                self.image_masks = ImageMasks(header["weights"])
            return self.image_masks.predict(frame, header["options"]["boxes"])
        if op == "sam_load":
            from web.mask_model import MaskModel

            self.sam = MaskModel(header["weights"], header["options"])
            result = {"sam_device": self.sam.device}
            if self.sam.device == "cuda":
                import torch

                try:
                    result["free_bytes"] = int(torch.cuda.mem_get_info(0)[0])
                except RuntimeError:
                    pass
            return result
        if op.startswith("sam_"):
            if self.sam is None:
                raise RuntimeError("missing SAM predictor")
            return self.sam.dispatch(op, header["options"])
        if op in {"digit_spec", "digit_scores"}:
            return self.digits(header, frame)
        if op == "detect":
            from ultralytics import YOLO

            from web.model_device import place_detector

            path = header["weights"]
            if path not in self.detectors:
                self.detectors[path] = place_detector(YOLO(path))
            rows = header["options"].pop("batch_rows", 0)
            if rows:
                import numpy as np

                results = self.detectors[path](
                    list(np.split(frame, rows)), **header["options"]
                )
                return {
                    "names": results[0].names,
                    "batch_boxes": [r.boxes.data.cpu().tolist() for r in results],
                }
            result = self.detectors[path](frame, **header["options"])[0]
            return {"names": result.names, "boxes": result.boxes.data.cpu().tolist()}
        if op == "vlm":
            from web.inference.vlm_worker import VisionLanguageModel

            if self.vlm is None or self.vlm.name != header["weights"]:
                self.vlm = VisionLanguageModel(header["weights"])
            return self.vlm.generate(frame, header["options"])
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
