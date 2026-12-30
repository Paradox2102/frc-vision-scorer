"""Box-prompted SAM 3 masks for a requested HUD render only."""

from contextlib import nullcontext

import numpy as np

from web import hud_draw


class Overlay:
    def __init__(self):
        self.count = 0
        self.model = None

    def _load(self):
        from web.device import best_device
        from web.field.sam3_checkpoint import resolve_sam3_checkpoint
        from web.field.sam3_tracker import build_on_fresh_thread

        self.device = best_device()
        if self.device == "cpu":
            raise RuntimeError("SAM 3 overlays require a supported GPU")
        if self.device == "cuda":
            from web.field import sam3_rocm
            sam3_rocm.install()
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.model = build_on_fresh_thread(
            build_sam3_image_model, device=self.device, enable_inst_interactivity=True,
            checkpoint_path=resolve_sam3_checkpoint(multiplex=False),
        )
        self.processor = Sam3Processor(self.model, device=self.device)

    def _predict(self, main, boxes):
        import torch
        from PIL import Image

        if self.model is None:
            self._load()
        precision = (torch.autocast("cuda", dtype=torch.bfloat16)
                     if self.device == "cuda" else nullcontext())
        with torch.inference_mode(), precision:
            state = self.processor.set_image(Image.fromarray(main[:, :, ::-1].copy()))
            masks, _, _ = self.model.predict_inst(
                state, box=np.asarray(boxes, np.float32), multimask_output=False)
        if hasattr(masks, "cpu"):
            masks = masks.float().cpu().numpy()
        return np.asarray(masks).reshape(len(boxes), *main.shape[:2]) > 0.5

    def apply(self, main, line, rows):
        """Prompt only measured main-view boxes. Mutate the in-memory draw copy."""
        h, w = main.shape[:2]
        entries, boxes = [], []
        for e in line.get("main") or ():
            row = rows.get(e.get("slot"))
            if not row or e.get("ghost") or row.get("state") in ("estimated", "coasting"):
                continue
            x, y, X, Y = e["box"]
            box = max(0, x), max(0, y), min(w, X), min(h, Y)
            if box[0] < box[2] and box[1] < box[3]:
                entries.append(e)
                boxes.append(box)
        if boxes:
            for entry, mask in zip(entries, self._predict(main, boxes), strict=True):
                poly = hud_draw.mask_poly(mask)
                if poly:
                    entry["mask_poly"] = poly
                    self.count += 1
