"""Shared S1 bumper scan for scorer jobs and offline replay experiments."""

from web.field import window_student as ws


def scan(
    reader,
    frames,
    roster,
    views,
    *,
    conf_floor=ws.BUMPER_CONF,
    min_side=ws.MIN_SIDE_PX,
    imgsz=ws.DET_IMGSZ,
):
    """Detect each panel at native aspect ratio. Read a crop once, keeping abstentions."""
    from web.bumper_register import deinterlace_crop

    batches = []
    for view, (x, y, w, height) in views.items():
        panels = [f[y : y + height, x : x + w] for _, f in frames]
        if any(p.shape[:2] != (height, w) for p in panels):
            raise ValueError("invalid panel")
        detected = reader.detect(
            [ws.field_frame(p) for p in panels], conf=conf_floor, imgsz=imgsz
        )
        for (fn, _), image, detections in zip(frames, panels, detected, strict=True):
            for box, conf, color in detections:
                a, b, c, d = box
                if conf < conf_floor or min(c - a, d - b) < min_side:
                    continue
                l, t, r, bottom = ws.pad_box(box, ws.PAD_BUMPER, w, height)
                if l >= r or t >= bottom:
                    continue
                crop = deinterlace_crop(image[t:bottom, l:r].copy())
                batches.append((fn, view, box, conf, color, crop))
    if not batches:
        return
    reads = reader.read(
        [x[-1] for x in batches], [roster] * len(batches), [x[-2] for x in batches]
    )
    for (fn, view, box, conf, color, _), read in zip(batches, reads, strict=True):
        yield {
            "frame": fn,
            "view": view,
            "box": box,
            "confidence": conf,
            "color": color,
            "text": read["read"],
            "team": read["team"],
            "p": read["p"],
        }
