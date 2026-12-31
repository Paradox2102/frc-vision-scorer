"""Label broadcast panels for the compact detector with the big models as teachers.

    python -m scripts.onepass.label_frames OUT --site SITE [--main 40] [--corner 25] [--events ...]
    python -m scripts.onepass.label_frames OUT --teacher LABELLER.pt --events 2025bcvi --only 2025bcvi_qm10

Three teachers vote: the view's own det_v5 detector, the bumper detector on a deinterlaced field, and where a public
FRC Vision Scout export exists, its robot boxes. Agreement becomes a label. Something only one weak vote supports is
painted grey, so the student learns nothing from it. Frames where the teachers disagree are the hard ones: keep more.
"""

import argparse
import json
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np

from scripts.onepass.export_crops import HELD
from scripts.onepass.looks_data import EVENTS
from web.students.paths import MAIN

NAMES = ("fuel_ball", "robot", "hub_opening", "blue_bumper", "red_bumper")
ROBOT, BLUE, RED = 1, 3, 4
# Extra held-out matches from the det_v5 study.
STUDY = {"2026cur_qm59", "2026cur_qm90", "2026cur_qm119", "2026cur_sf3m1"}
W = 1920
LAYOUTS = {  # event: (folder, main rows, corner rows, corner columns)
    "2026cur": ("data/videos", (0, 723), (703, 1080), ((0, 960), (960, 1920))),
    "2026cascmp": ("data/videos", (0, 703), (743, 1080), ((0, 937), (979, 1920))),
    "2026cabl": ("data/videos", (0, 721), (721, 1080), ((0, 640), (640, 1280), (1280, 1920))),
    "2025gal": ("data/prior_years/2025gal", (0, 730), (733, 1080), ((0, 960), (960, 1920))),
    "2025bcvi": ("data/prior_years/2025bcvi", (0, 640), (648, 1080), ((0, 960), (960, 1920))),
    "2025cafr": ("data/prior_years/2025cafr", (0, 640), (648, 1080), ((0, 960), (960, 1920))),
    "2025caph": ("data/prior_years/2025caph", (0, 640), (648, 1080), ((0, 960), (960, 1920))),
}


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def vote(own, cloth, scout, season):
    """[(class, box)], [boxes to paint grey], disagreement score."""
    labels, grey, hard = [], [], 0
    robots = []
    for box, conf in sorted(((b, c) for k, b, c in own if k == ROBOT), key=lambda r: -r[1]):
        if any(iou(box, b) > 0.6 for b, _ in robots):
            continue
        # A robot is about as wide as its bumper. A wider box has swallowed a reef, a hub or a second robot.
        under = [b[2] - b[0] for _, b, c in cloth if c >= 0.4 and box[0] - 8 <= b[0] and b[2] <= box[2] + 8
                 and box[1] <= (b[1] + b[3]) / 2 <= box[3] + 8]
        if under and max(under) < 0.45 * (box[2] - box[0]) and box[2] - box[0] > 90 and not any(iou(box, s) > 0.45 for s in scout):
            grey.append(box)
            continue
        robots.append((box, conf))
    for box, conf in robots:
        backed = any(iou(box, s) > 0.45 for s in scout) or any(
            box[0] <= (b[0] + b[2]) / 2 <= box[2] and box[1] <= (b[1] + b[3]) / 2 <= box[3] for _, b, c in cloth if c > 0.5)
        if conf >= 0.45 or (backed and conf >= 0.2):
            labels.append((ROBOT, box))
            hard += conf < 0.45
        elif conf >= 0.2:
            grey.append(box)
    for s in scout:
        if not any(iou(s, b) > 0.35 for _, b in labels):
            labels.append((ROBOT, s))
            grey = [g for g in grey if iou(g, s) < 0.35]
            hard += 2
    for k, box, conf in cloth:
        if conf >= 0.4:
            labels.append((k, box))
        elif conf >= 0.2:
            grey.append(box)
    for k, box, conf in own:
        if k in (BLUE, RED) and conf >= 0.5 and not any(iou(box, b) > 0.3 for q, b in labels if q in (BLUE, RED)):
            labels.append((k, box))
        elif k in (0, 2) and season == 2026 and conf >= 0.3:
            labels.append((k, box))
    return labels, grey, hard


class OneTeacher:
    """A single labeller, for tests where the usual teachers have seen too much. It looks twice: once at the picture and
    once at a deinterlaced field, where moving bumpers are sharp."""

    def __init__(self, weights):
        from ultralytics import YOLO

        self.net = YOLO(str(weights))

    def __call__(self, images, corner):
        from web.field.window_student import field_frame

        size = 1024 if corner else 1280
        looks = [self.net.predict(x, imgsz=size, conf=0.2, device=0, half=True, verbose=False)
                 for x in (images, [field_frame(i) for i in images])]
        for first, second in zip(*looks, strict=True):
            a, b = ([(int(r[5]), tuple(map(float, r[:4])), float(r[4])) for r in x.boxes.data.float().cpu().numpy()] for x in (first, second))
            yield a, [r for r in b if r[0] in (BLUE, RED)]


def equipment(found, share=0.6):
    """Robot boxes that sit in the same place through most of a match, found[i] being one moment's labels."""
    boxes = [[b for k, b in labels if k == ROBOT] for labels in found]
    still = []
    for b in (b for row in boxes for b in row):
        if any(iou(b, s) > 0.7 for s in still):
            continue
        if sum(any(iou(b, c) > 0.7 for c in row) for row in boxes) > share * len(boxes):
            still.append(b)
    return still


class Teachers:
    def __init__(self):
        from ultralytics import RTDETR, YOLO

        from web.students.paths import BUMPER_WEIGHTS

        self.main = YOLO("runs/train/det_v5_yolo26l_1280/weights/best.pt")
        self.corner = RTDETR("runs/train/det_v5_rtdetrl_1024/weights/best.pt")
        self.bumper = YOLO(str(BUMPER_WEIGHTS))

    def __call__(self, images, corner):
        from web.field.window_student import colour_of, field_frame

        net, size = (self.corner, 1024) if corner else (self.main, 1280)
        own = net.predict(images, imgsz=size, conf=0.2, device=0, half=True, verbose=False)
        cloth = self.bumper.predict([field_frame(i) for i in images], imgsz=960 if corner else 1280, conf=0.2, device=0,
                                    half=True, verbose=False)
        for o, c in zip(own, cloth, strict=True):
            a, b = (x.boxes.data.float().cpu().numpy() for x in (o, c))
            yield ([(int(r[5]), tuple(map(float, r[:4])), float(r[4])) for r in a],
                   [({"blue": BLUE, "red": RED}[side], tuple(map(float, r[:4])), float(r[4])) for r in b
                    if (side := colour_of(c.names[int(r[5])])) in ("blue", "red")])


def scout_boxes(site, key):
    """{our source frame: [boxes]} on the full broadcast picture, or {}."""
    archive = site / f"{key.split('_')[0]}.zip"
    if not archive.exists():
        return {}, None
    with zipfile.ZipFile(archive) as z:
        try:
            name = f"{key.split('_')[0]}/{key}"
            meta, data = (json.loads(z.read(f"{name}/{n}.json")) for n in ("meta", "frames"))
        except KeyError:
            return {}, None
    if meta["youtube"]["offset_s"] or (meta.get("broadcast_stalls") or {}).get("cuts"):
        return {}, None
    out = {}
    for t in data["tracks"].values():
        for i, x in enumerate(t["b0"]):
            box = [t[f"b{j}"][i] for j in range(4)]
            if None not in box and t["pos_state"][i] not in "c-":
                out.setdefault(data["tracks_f0"] + i, []).append(tuple(map(float, box)))
    return out, meta["fps"]


def write(folder, name, image, labels, grey):
    h, w = image.shape[:2]
    image = image.copy()
    for x0, y0, x1, y1 in grey:
        if not any(iou((x0, y0, x1, y1), b) > 0.2 for _, b in labels):
            image[int(y0):int(y1), int(x0):int(x1)] = 114
    lines = []
    for k, (x0, y0, x1, y1) in labels:
        x0, x1, y0, y1 = max(0, x0), min(w, x1), max(0, y0), min(h, y1)
        if x1 - x0 > 3 and y1 - y0 > 3:
            lines.append(f"{k} {(x0 + x1) / 2 / w:.5f} {(y0 + y1) / 2 / h:.5f} {(x1 - x0) / w:.5f} {(y1 - y0) / h:.5f}")
    cv2.imwrite(str(folder / "images" / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    (folder / "labels" / f"{name}.txt").write_text("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--site", type=Path, help="Folder with public exports, for their boxes as a third vote")
    p.add_argument("--teacher", type=Path, help="Label with this one detector only, and drop robots that never move")
    p.add_argument("--only", nargs="*", help="Just these match keys")
    p.add_argument("--matches", type=int, default=45, help="Matches per event")
    p.add_argument("--main", type=int, default=16, help="Main frames kept per match")
    p.add_argument("--corner", type=int, default=16, help="Corner panels kept per match")
    p.add_argument("--events", nargs="*", default=list(LAYOUTS))
    a = p.parse_args()
    for d in ("images", "labels"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    rng, teach = random.Random(2102), OneTeacher(a.teacher) if a.teacher else Teachers()
    youtube = {r["id"]: r["youtube_id"] for r in json.loads((a.site / "index.json").read_text())["matches"]} if a.site else {}
    total = 0
    for event in a.events:
        folder, rows, low, columns = LAYOUTS[event]
        folder = Path(folder) if Path(folder).is_dir() else MAIN / folder  # linked worktrees have no footage of their own
        files = [f for f in sorted(folder.glob(f"{event}_*.mp4")) if f.stem not in HELD | STUDY and event not in EVENTS]
        if a.only:
            files = [f for f in files if f.stem in a.only]
        rng.shuffle(files)
        for file in files[: a.matches]:
            key = file.stem
            if list((a.out / "labels").glob(f"{key}_*")):
                continue
            cap = cv2.VideoCapture(str(file))
            fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            boxes, rate = scout_boxes(a.site, key) if key in youtube else ({}, None)
            ratio = round(fps / rate) if rate else 1
            # Look at twice as many moments as we keep, then prefer the ones the teachers disagree on.
            n = 2 * max(a.main, a.corner // len(columns) + 1)
            moments = sorted(rng.sample(range(int(0.08 * count) // ratio, int(0.85 * count) // ratio), n))
            pictures = []
            for m in moments:
                cap.set(cv2.CAP_PROP_POS_FRAMES, m * ratio)
                ok, image = cap.read()
                if ok and image.shape[1] == W:
                    pictures.append((m, image))
            cap.release()
            found = {"main": [], "corner": []}
            for kind, spans in (("main", ((0, W),)), ("corner", columns)):
                y0, y1 = rows if kind == "main" else low
                panels = [(m, i, im[y0:y1, x0:x1]) for m, im in pictures for i, (x0, x1) in enumerate(spans)]
                for s in range(0, len(panels), 8):
                    part = panels[s:s + 8]
                    for (m, i, panel), (own, cloth) in zip(part, teach([q[2] for q in part], kind == "corner"), strict=True):
                        scout = boxes.get(m, []) if kind == "main" else []
                        labels, grey, hard = vote(own, cloth, [b for b in scout if b[3] <= y1], int(event[:4]))
                        found[kind].append((hard + rng.random(), f"{key}_{kind}{i}_{m}", panel, labels, grey))
            if a.teacher:
                for kind in found:
                    for side in {r[1].rsplit("_", 1)[0] for r in found[kind]}:
                        rows_here = [r for r in found[kind] if r[1].rsplit("_", 1)[0] == side]
                        still = equipment([r[3] for r in rows_here])
                        for r in rows_here:
                            cloth = [b for k, b in r[3] if k in (BLUE, RED)]
                            for b in [b for k, b in r[3] if k == ROBOT and any(iou(b, s) > 0.7 for s in still)]:
                                r[3].remove((ROBOT, b))
                                if any(b[0] <= (c[0] + c[2]) / 2 <= b[2] and b[1] <= (c[1] + c[3]) / 2 <= b[3] for c in cloth):
                                    r[4].append(b)  # a parked robot or equipment: teach neither
            for kind, keep in (("main", a.main), ("corner", a.corner)):
                ranked = sorted(found[kind], key=lambda r: -r[0])
                chosen = ranked[: keep // 2] + rng.sample(ranked[keep // 2:], min(keep - keep // 2, max(0, len(ranked) - keep // 2)))
                for _, name, panel, labels, grey in chosen:
                    write(a.out, name, panel, labels, grey)
                    total += 1
        print(event, total, flush=True)
    (a.out / "names.json").write_text(json.dumps(NAMES))


if __name__ == "__main__":
    main()
