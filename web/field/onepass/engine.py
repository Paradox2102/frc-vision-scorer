"""One-pass match engine: decode once, run the small models in batches, solve at the end.

No live tracker, no judge, no JPEG export and no second video pass. Every tick yields
robot boxes, bumper reads and robot embeddings. The whole-match solver does the rest.

    decode thread -> detect (robots, bumpers) -> crop -> read (S1) + embed (S4) -> solve
"""

from __future__ import annotations

import queue
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from math import dist

import cv2
import numpy as np

FPS = 10
PUSH_M = 0.35  # bumper edge nearest the camera to robot centre, as output_center_push
MERGE_M = 0.67
PIECES = ("coral", "algae")  # 2025
ROBOT_CONF = 0.30
BATCH = 8


class Clock:
    """Wall time per stage. GPU stages synchronize, so the parts add up honestly."""

    def __init__(self):
        self.spent = defaultdict(float)

    def __call__(self, name):
        return _Span(self, name)


class _Span:
    def __init__(self, clock, name):
        self.clock, self.name = clock, name

    def __enter__(self):
        self.start = time.perf_counter()

    def __exit__(self, *_):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.clock.spent[self.name] += time.perf_counter() - self.start


def decode(path, frames, batch=BATCH, depth=3, lag=0, rows=None, changes=None):
    """Decode on a background thread. Skipped frames are grabbed, never converted.

    ``path`` is a file, or a camera_orientation source for a recording with a mirrored camera. With ``lag`` the picture
    that many frames earlier is read too, and what moved since goes into ``changes[frame]`` for the given picture rows."""
    from web.field.camera_orientation import open_capture

    from .shots import motion

    out = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def put(item):
        while not stop.is_set():
            try:
                return out.put(item, timeout=0.2)
            except queue.Full:
                continue

    def work():
        cap = open_capture(path)
        try:
            if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0]):
                raise ValueError(f"Cannot open {path}")
            wanted, group, before = set(frames), [], None
            for f in range(frames[0], frames[-1] + 1):
                if not cap.grab():
                    raise ValueError(f"Truncated video at {f}")
                if lag and f + lag in wanted and f not in wanted:
                    ok, before = cap.retrieve()
                    before = before[rows[0]:rows[1]].copy() if ok else None
                if f in wanted:
                    ok, image = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Decode failed at {f}")
                    if lag:
                        now = image[rows[0]:rows[1]]
                        changes[f] = np.zeros(now.shape[:2], np.uint8) if before is None else motion(now, before)
                        before = None
                    group.append((f, image))
                    if len(group) == batch or f == frames[-1]:
                        put(group)
                        group = []
            put(None)
        except Exception as exc:
            put(exc)
        finally:
            cap.release()

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    try:
        while (item := out.get()) is not None:
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()
        thread.join()


def send(array, device):
    """An array on the device. NVIDIA cards copy from pinned memory in the background, the others share the processor's memory."""
    import torch

    x = torch.from_numpy(array)
    return x.pin_memory().to(device, non_blocking=True) if str(device).startswith("cuda") else x.to(device)


class Models:
    """Perception networks. With ``unified`` one compact detector replaces all three big ones."""

    def __init__(self, main="runs/train/det_v5_yolo26l_1280/weights/best.pt",
                 corner="runs/train/det_v5_rtdetrl_1024/weights/best.pt", unified=None,
                 main_size=960, half=True, fields=(), cloth_conf=None, raw=False, embedder=None, device=None):
        from ultralytics import RTDETR, YOLO

        from web.device import best_device
        from web.field.window_student import StudentReader
        from web.students.s4_embedder import S4Embedder

        self.device = device or best_device()
        self.half, self.unified, self.main_size = half and self.device.startswith("cuda"), bool(unified), main_size
        self.fields = set(fields)  # views shown to the unified detector as a single deinterlaced field
        self.cloth_conf, self.raw, self._net = cloth_conf, raw, None
        if unified:
            self.main = self.corner = YOLO(unified)
        else:
            self.main = YOLO(main)
            self.corner = (RTDETR if "rtdetr" in corner else YOLO)(corner) if corner else None
        self.reader = StudentReader(device=self.device)
        self.embedder = S4Embedder(embedder, device=self.device) if embedder else S4Embedder(device=self.device)
        if raw:
            from web.students.fast_digits import FastDigitReader
            from web.students.paths import MODELS

            self.reader.s1 = FastDigitReader(MODELS / "s1_digits.pt", device=self.device, cuda_graphs=False)  # batches vary in size

    def direct(self, images, size=960, conf=0.2):
        """The unified network without its framework wrapper: same resize and padding, normalized on the GPU.

        Only for detectors that end in final boxes, such as YOLO26. All images of a call share one shape.
        """
        import torch

        if self._net is None:
            self._net = self.main.model.to(self.device).eval().fuse()
            self._net = self._net.half() if self.half else self._net
            self.names = self.main.names
        h, w = images[0].shape[:2]
        r = min(size / h, size / w)
        nh, nw = round(h * r), round(w * r)
        if (nh, nw) != (h, w):
            images = [cv2.resize(i, (nw, nh), interpolation=cv2.INTER_LINEAR) for i in images]
        ph, pw = -nh % 32, -nw % 32
        top, left = round(ph / 2 - 0.1), round(pw / 2 - 0.1)
        with torch.inference_mode():
            x = send(np.stack(images), self.device)
            x = x.flip(3).permute(0, 3, 1, 2).to(torch.float16 if self.half else torch.float32) / 255
            x = torch.nn.functional.pad(x, (left, pw - left, top, ph - top), value=114 / 255)
            out = self._net(x)
            out = (out[0] if isinstance(out, (list, tuple)) else out).float()
            out = out if self.device.startswith("cuda") else out.cpu()  # Metal has been wrong about writing into every other column
            out[..., 0:4] = (out[..., 0:4] - out.new_tensor([left, top, left, top])) / r
            out[..., 0:4:2] = out[..., 0:4:2].clamp(0, w)
            out[..., 1:4:2] = out[..., 1:4:2].clamp(0, h)
            out = out.cpu().numpy()
        return [o[o[:, 4] > conf] for o in out]

    def boxes(self, images, corner):
        """Per image: robots [(box, conf, colour)] and bumpers [(box, conf, colour)]."""
        net = self.corner if corner else self.main
        size = (960 if self.unified else 1024) if corner else self.main_size
        if self.unified and self.raw:
            result = self.direct(images, size)
        else:
            result = [r.boxes.data.float().cpu().numpy()
                      for r in net.predict(images, imgsz=size, conf=0.2, half=self.half, device=self.device, verbose=False)]
        out = []
        for rows in result:
            names = [net.names[int(k)] for k in rows[:, 5]]
            cloth = [(tuple(map(float, b[:4])), float(b[4]), n.split("_")[0])
                     for b, n in zip(rows, names) if n.endswith("_bumper")]
            robots = [(tuple(map(float, b[:4])), float(b[4]), colour(b, cloth))
                      for b, n in zip(rows, names) if n == "robot" and b[4] >= ROBOT_CONF]
            out.append((robots, cloth))
        # A detector that knows this season's game pieces sees them in the same look. Kept beside the robots, per image.
        self.pieces = [[(n, float(b[4]), tuple(map(float, b[:4]))) for b in rows if (n := net.names[int(b[5])]) in PIECES] for rows in result]
        return out


def colour(body, cloth):
    votes = defaultdict(float)
    for box, conf, side in cloth:
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if body[0] <= x <= body[2] and body[1] <= y <= body[3]:
            votes[side] += conf
    return max(votes, key=votes.get) if votes else "unknown"


def place(box, camera, size, field=(16.54, 8.07)):
    """Ground position of a robot from the bottom of its box, or None off the field."""
    from web.field.calibration import push_from_camera

    w, h = size
    if (box[2] - box[0]) * (box[3] - box[1]) > 0.5 * w * h:
        return None
    xy = push_from_camera(camera, camera.image_to_field(((box[0] + box[2]) / 2, box[3])), PUSH_M)
    if xy is None or not (-0.3 <= xy[0] <= field[0] + 0.3 and -0.3 <= xy[1] <= field[1] + 0.3):
        return None
    return tuple(map(float, xy))


def observe(match, cameras, models, *, until=None, corner_robots=True, clock=None):
    """Perception only: {frame: [robot rows]}, embeddings and bumper reads from one video pass."""
    from web.bumper_register import deinterlace_crop
    from web.field import window_student as ws
    from web.field.hindsight.panels import project_read
    from web.students.s4_embedder import field_deinterlace, robot_crop

    clock = clock or Clock()
    step = round(match["fps"] / FPS)
    start, end = match["ranges"][0][0], match["ranges"][-1][1]
    frames = [f for f in range(start + (-start) % step, end + 1, step)
              if any(a <= f <= b for a, b in match["ranges"])]
    roster = {t: side for side in ("red", "blue") for t in match[side]}
    teams = {side: sorted(match[side]) for side in ("blue", "red")}
    robots, panels, vectors, ref, count = {f: [] for f in frames}, defaultdict(list), [], 0, 0

    source = decode(match["video"], frames)
    while True:
        with clock("wait for decode"):
            group = next(source, None)
        if group is None:
            break
        reads, crops, looks = [], [], []
        for name, cam in cameras.items():
            x, y, w, h = cam.crop_region
            live = [(f, im[y:y + h, x:x + w]) for f, im in group
                    if name == "main" or until is None or f < until]
            if not live:
                continue
            with clock("prepare"):
                small = min(1.0, models.main_size / w) if name == "main" else 1.0
                split = models.unified and ("main" if name == "main" else "corners") in models.fields
                inputs = [ws.field_frame(p) if split else p for _, p in live]
                inputs = [cv2.resize(p, None, fx=small, fy=small, interpolation=cv2.INTER_AREA)
                          if small < 1 else p.copy() for p in inputs]
            cloth = None
            if models.unified or name == "main" or corner_robots:
                with clock(f"detect {'main' if name == 'main' else 'corners'}"):
                    result = models.boxes(inputs, name != "main")
                with clock("crop"):
                    for (f, panel), (rows, _) in zip(live, result, strict=True):
                        for box, conf, side in rows:
                            box = tuple(v / small for v in box)
                            if (pos := place(box, cam, (w, h))) is None:
                                continue
                            row = {"pos": pos, "color": side, "conf": conf, "view": name, "box": box, "vec": None}
                            if name == "main" and (crop := robot_crop(panel, box)) is not None:
                                looks.append(field_deinterlace(crop).copy())
                                row["vec"], count = count, count + 1
                            robots[f].append(row)
                if models.unified:
                    cloth = [[(tuple(v / small for v in b), c, s) for b, c, s in rows] for _, rows in result]
            if cloth is None:
                with clock("bumpers"):
                    cloth = models.reader.detect([ws.field_frame(p) for _, p in live], conf=ws.BUMPER_CONF)
            with clock("crop"):
                for (f, panel), rows in zip(live, cloth, strict=True):
                    for box, conf, side in rows:
                        if side is None or conf < (models.cloth_conf or ws.BUMPER_CONF) or min(box[2] - box[0], box[3] - box[1]) < ws.MIN_SIDE_PX:
                            continue
                        a, b, c, d = ws.pad_box(box, ws.PAD_BUMPER, w, h)
                        reads.append((f, name, cam, (w, h), box, conf, side))
                        crops.append(deinterlace_crop(panel[b:d, a:c].copy()))
        if crops:
            with clock("read"):
                answers = models.reader.read(crops, [teams] * len(crops), [r[-1] for r in reads])
            for (f, name, cam, size, box, conf, side), r in zip(reads, answers, strict=True):
                w, h = size
                box = (max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3]))
                row = project_read({"box": box, "confidence": conf, "color": side, "view": name,
                                    "team": r["team"], "text": r["read"], "p": r["p"]},
                                   ref, cam, size, roster)
                ref += 1
                if row is not None:
                    panels[f].append(row)
        if looks:
            with clock("embed"):
                vectors.append(models.embedder.embed_crops(looks))
    return {"robots": robots, "panels": dict(panels), "vectors": np.concatenate(vectors), "roster": roster}, clock


def stage(source, work, depth=3):
    """Run ``work`` over ``source`` on its own thread, in order, with a bounded queue. Errors surface in the reader."""
    out, stop = queue.Queue(maxsize=depth), threading.Event()

    def put(item):
        while not stop.is_set():
            try:
                return out.put(item, timeout=0.2)
            except queue.Full:
                continue

    def run():
        try:
            for item in source:
                if stop.is_set():
                    return
                put((work(item), None))
            put((None, StopIteration))
        except Exception as exc:
            put((None, exc))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        while True:
            item, end = out.get()
            if end is StopIteration:
                return
            if end is not None:
                raise end
            yield item
    finally:
        stop.set()
        thread.join()


def square(crop, size):
    """The appearance model's letterbox up to the float math, which the GPU does for a whole batch."""
    from web.students.s4_embedder import MEAN

    h, w = crop.shape[:2]
    side = max(h, w)
    canvas = np.empty((side, side, 3), np.uint8)
    canvas[:] = (MEAN * 255).round().astype(np.uint8)
    y, x = (side - h) // 2, (side - w) // 2
    canvas[y:y + h, x:x + w] = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_CUBIC if side < size else cv2.INTER_AREA)


def observe_fast(match, cameras, models, *, until=None, since=None, corner_robots=True, clock=None, helpers=6, tap=None, shots=None, turns=None):
    """The same evidence as ``observe`` with overlapping stages. Needs the unified detector.

    decode -> prepare (helpers) -> detect -> crop (helpers) + read + embed. Batches keep their order and their contents,
    so every network sees exactly the inputs it would see one step at a time.
    ``until`` ends all corner views at a frame, or each at its own as {camera: frame}. ``since`` {camera: frame} starts one later, after it stopped moving.
    ``shots`` is a loaded shot network: its eye looks at every robot during the pass. ``turns`` is the loaded
    network of heading.py, which does the same for the angle of its bumper box.
    """
    import torch

    from . import heading as facing
    from . import shots as shooting

    from web.bumper_register import deinterlace_crop
    from web.field import window_student as ws
    from web.field.hindsight.panels import project_read
    from web.students.s4_embedder import MEAN, STD, field_deinterlace, robot_crop

    if not models.unified:
        raise ValueError("The overlapping engine needs one unified detector")
    clock = clock or Clock()
    step = round(match["fps"] / FPS)
    start, end = match["ranges"][0][0], match["ranges"][-1][1]
    frames = [f for f in range(start + (-start) % step, end + 1, step)
              if any(a <= f <= b for a, b in match["ranges"])]
    roster = {t: side for side in ("red", "blue") for t in match[side]}
    teams = {side: sorted(match[side]) for side in ("blue", "red")}
    robots, panels, vectors = {f: [] for f in frames}, defaultdict(list), []
    count = {"ref": 0, "vec": 0, "shot": 0, "turn": 0}
    gazes, headings, changes = [], [], {}
    numbers = defaultdict(list)  # frame -> bumper numbers read in the climb panel, with their boxes
    pieces = {name: {} for name in cameras}  # view -> frame -> [(coral or algae, confidence, box)]
    lag = max(1, round(shooting.LAG_S * match["fps"])) if shots is not None else 0
    top = min(c.crop_region[1] for c in cameras.values())
    low = max(c.crop_region[1] + c.crop_region[3] for c in cameras.values())
    net = models.embedder
    mean, std = (torch.tensor(np.asarray(v, np.float32), device=net.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    pool = ThreadPoolExecutor(helpers)

    index = {f: i for i, f in enumerate(frames)}
    ends = until if isinstance(until, dict) else {} if until is None else dict.fromkeys(cameras, until)

    def prepare(group):
        views = []
        if tap is not None:
            for f, image in group:
                tap(index[f], f, image)
        for name, cam in cameras.items():
            x, y, w, h = cam.crop_region
            live = [(f, im[y:y + h, x:x + w]) for f, im in group if name == "main" or (f < ends.get(name, f + 1) and f >= (since or {}).get(name, 0))]
            if live:
                small = min(1.0, models.main_size / w) if name == "main" else 1.0
                split = ("main" if name == "main" else "corners") in models.fields

                def shrink(panel, small=small, split=split):
                    panel = ws.field_frame(panel) if split else panel
                    return cv2.resize(panel, None, fx=small, fy=small, interpolation=cv2.INTER_AREA) if small < 1 else panel.copy()

                views.append((name, cam, small, live, [pool.submit(shrink, p) for _, p in live]))
        return [(n, c, s, live, [j.result() for j in jobs]) for n, c, s, live, jobs in views]

    def detect(views):
        found = []
        for name, cam, small, live, inputs in views:
            found.append((name, cam, small, live, models.boxes(inputs, name != "main")))
            for (f, _), seen in zip(live, models.pieces, strict=True):
                if seen:
                    pieces[name][f] = [(kind, conf, tuple(v / small for v in box)) for kind, conf, box in seen]
        return found

    def cut_robot(panel, box):
        crop = robot_crop(panel, box)
        return None if crop is None else square(field_deinterlace(crop), net.size)

    def cut_bumper(panel, box):
        a, b, c, d = box
        return deinterlace_crop(panel[b:d, a:c].copy())

    def evidence(views):
        reads, looks, tiles, faces = [], [], [], []
        moved = {f: changes.pop(f) for f in {f for v in views for f, _ in v[3]} if f in changes}
        for name, cam, small, live, result in views:
            size = cam.crop_region[2:]
            x, y, w, h = cam.crop_region
            for (f, panel), (rows, cloth) in zip(live, result, strict=True):
                for box, conf, side in rows:
                    box = tuple(v / small for v in box)
                    if (pos := place(box, cam, size)) is None:
                        continue
                    row = {"pos": pos, "color": side, "conf": conf, "view": name, "box": box, "vec": None}
                    if name == "main":
                        looks.append((row, pool.submit(cut_robot, panel, box)))
                    if shots is not None and (name == "main" or conf >= shooting.CORNER_CONF):
                        change = moved[f][y - top:y - top + h, x:x + w]
                        tiles.append((row, pool.submit(shooting.cut, panel, change, box)))
                    if turns is not None and (name == "main" or conf >= shooting.CORNER_CONF) and (how := facing.aim(cam, pos)):
                        faces.append((row, how, pool.submit(facing.cut, panel, how)))
                    robots[f].append(row)
                for box, conf, side in cloth:
                    box = tuple(v / small for v in box)
                    if conf >= (models.cloth_conf or ws.BUMPER_CONF) and min(box[2] - box[0], box[3] - box[1]) >= ws.MIN_SIDE_PX:
                        reads.append(((f, name, cam, size, box, conf, side),
                                      pool.submit(cut_bumper, panel, ws.pad_box(box, ws.PAD_BUMPER, *size))))
        if reads:
            answers = models.reader.read([j.result() for _, j in reads], [teams] * len(reads), [r[-1] for r, _ in reads])
            for ((f, name, cam, (w, h), box, conf, side), _), r in zip(reads, answers, strict=True):
                box = (max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3]))
                if name == "climb" and r["team"]:
                    numbers[f].append((box, r["team"], float(r["p"]), side))
                row = project_read({"box": box, "confidence": conf, "color": side, "view": name,
                                    "team": r["team"], "text": r["read"], "p": r["p"]},
                                   count["ref"], cam, (w, h), roster)
                count["ref"] += 1
                if row is not None:
                    panels[f].append(row)
        ready = [(row, x) for row, j in looks if (x := j.result()) is not None]
        for row, _ in ready:
            row["vec"], count["vec"] = count["vec"], count["vec"] + 1
        for i in range(0, len(ready), 64):
            x = send(np.stack([x for _, x in ready[i:i + 64]]), net.device)
            with torch.inference_mode():
                x = (x.permute(0, 3, 1, 2).float() / 255 - mean) / std
                x = x.half() if net.half else x
                vectors.append(net.net(x).float().cpu().numpy())
        if tiles:
            gazes.append(shooting.look(shots, [j.result() for _, j in tiles]))
            for row, _ in tiles:
                row["shot"], count["shot"] = count["shot"], count["shot"] + 1
        if faces:
            found = facing.look(turns, [j.result() for *_, j in faces], [how[1] for _, how, _ in faces])
            headings.append(np.stack([facing.turned(e, how[2]) for e, (_, how, _) in zip(found, faces, strict=True)]).astype(np.float16))
            for row, *_ in faces:
                row["turn"], count["turn"] = count["turn"], count["turn"] + 1

    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)  # the helpers are the parallelism
    try:
        with clock("pipeline"):
            prepared = stage(decode(match["video"], frames, lag=lag, rows=(top, low), changes=changes), prepare)
            for _ in stage(stage(prepared, detect), evidence):
                pass
    finally:
        cv2.setNumThreads(threads)
        pool.shutdown()
    return {"robots": robots, "panels": dict(panels), "vectors": np.concatenate(vectors), "roster": roster, "pieces": pieces, "numbers": dict(numbers),
            "gazes": np.concatenate(gazes) if gazes else None, "headings": np.concatenate(headings) if headings else None}, clock


def assemble(seen, cameras, *, corners=True):
    """Fuse the views of each tick with the scorer's own ray gate. CPU only, repeatable."""
    from web.field.detect_bridge import corner_detection_weight
    from web.field.fusion import fuse_detections
    from web.field.tracker import FieldDetection

    centers = {n: tuple(map(float, c.camera_center[:2])) for n, c in cameras.items()}
    marks = {r["vec"]: r for v in seen["robots"].values() for r in v if r["vec"] is not None}
    trace, keys, rows = [], [], []
    for f, found in seen["robots"].items():
        views = defaultdict(list)
        for r in found:
            # The views of the last seconds: "end_left" and "end_right" watch a reef like the corners, "climb" the barge from close by.
            weight = 0.8 if r["view"] == "climb" else corner_detection_weight(r["view"].replace("end_", "corner_"), r["pos"], (16.54, 8.07),
                                             blue_end=centers[r["view"]][0] < 8.27)
            if weight > 0 and (corners or r["view"] == "main"):
                views[r["view"]].append((FieldDetection(r["pos"], r["color"], r["box"], weight, track_id=r["vec"],
                                                          det_conf=r["conf"]), None))
        nodes = []
        for obs in fuse_detections(views, {}, camera_centers=centers):
            d = obs.detection
            vec = next((t for v, t in obs.members if v == "main"), None)
            if vec is not None:
                keys.append((f, len(nodes)))
                rows.append(vec)
            nodes.append({"pos": tuple(map(float, d.pos)), "color": d.color, "main_box": d.box,
                          "has_main_box": d.box is not None, "conf": d.det_conf,
                          **{k: marks[vec].get(k) if vec in marks else None for k in ("shot", "turn")}})
        trace.append({"frame": f, "det_to_slot": {}, "fused": nodes})
    return trace, {"keys": np.asarray(keys), "vectors": seen["vectors"][rows]}


def solve(match, trace, packed, panels, roster, *, refine=True):
    """Digits first, then again with a gallery seeded by exact reads on the solved paths."""
    from web.field.hindsight import whole_match as wm

    meta = {"frames": [{"frame_num": u["frame"], "robots": []} for u in trace],
            "summary": {"periods": match["periods"], "processing_ranges": match["ranges"],
                        "fps": FPS, "output_center_push": {}}}
    fps = match["fps"]
    first = wm.solve(meta, trace, roster, fps, None, panels)
    where = {f["frame_num"]: {str(r["team_number"]): r["field_pos"] for r in f["robots"]
                              if r["state"] == "visible"} for f in first["frames"]}
    seeds = []
    for frame, update in zip(meta["frames"], trace, strict=True):
        f = update["frame"]
        for n in wm.observations(frame, update, {}, panels.get(f, [])):
            exact = {r["team"] for r in n.reads if r["team"] and r["exact"]}
            team = exact.pop() if len(exact) == 1 else None
            spot = where.get(f, {}).get(team)
            seeds.append(team if spot is not None and dist(spot, n.xy) < 0.8 else None)

    plain = wm.gallery

    def seeded(nodes, times, indices, vectors, teams):
        views = [wm.Observation(n.xy, n.source, n.color, s, s is not None)
                 for n, s in zip(nodes, seeds, strict=True)]
        return plain(views, times, indices, vectors, teams)

    wm.gallery = seeded
    try:
        result = wm.solve(meta, trace, roster, fps, packed, panels)
    finally:
        wm.gallery = plain
    return polish(result, fps) if refine else result


def polish(result, fps):
    """The scorer's own learned gap filling and path refinement. Both skip unsupported matches."""
    from web.field.hindsight.learned import refine_paths
    from web.field.hindsight.motion_fill import fill_missing

    result["summary"]["source_fps"] = fps
    result, info = fill_missing(result, True)
    try:
        return refine_paths(result, info)[0]
    except Exception as exc:  # optional: solved paths are already complete
        print(f"[onepass] path refinement skipped: {exc}")
        return result


def sightings(solved, trace, seen, key):
    """({team: [(tick, view, index)]}, {team: [ticks, 2] positions}): every look of one kind at the solved robots.

    The main view follows the detection the path used. A corner view gives its robot to the nearest path of the same
    alliance, one to one, within the distance the training pictures were matched at. ``key`` is "shot" or "turn".
    """
    from .shots import NEAR_M, VIEWS

    looks = {t: [] for t in seen["roster"]}
    spots = {t: np.full((len(trace), 2), np.nan) for t in looks}
    for i, (path, update) in enumerate(zip(solved["frames"], trace, strict=True)):
        corner = [r for r in seen["robots"][update["frame"]] if r["view"] != "main" and r.get(key) is not None]
        pairs = []
        for r in path["robots"]:
            source = r.get("source") or ""
            if source.startswith("fused/") and (k := update["fused"][int(source.split("/")[1])].get(key)) is not None:
                looks[r["team_number"]].append((i, 0, k))
            spot = r.get("attribution_field_pos") or r["field_pos"]
            spots[r["team_number"]][i] = spot[:2]
            pairs += [(d, n, r["team_number"]) for n, c in enumerate(corner)
                      if c["color"] in (r["alliance"], "unknown") and (d := dist(c["pos"], spot)) < NEAR_M]
        used = set()
        for _, n, team in sorted(pairs):
            view = corner[n]["view"]
            if n not in used and (view, team) not in used:
                used |= {n, (view, team)}
                looks[team].append((i, VIEWS.index(view), corner[n][key]))
    return looks, spots


def firing(solved, trace, seen, net, scores=None):
    """{team: [ticks, 2]} balls per tick, read along each solved path from every camera that saw the robot.

    ``scores`` is [{red, blue}] per tick as read off the picture. All zero means it could not be read."""
    from .shots import flow, rates

    looks, spots = sightings(solved, trace, seen, "shot")
    features = {t: [(i, v, seen["gazes"][k]) for i, v, k in rows] for t, rows in looks.items()}
    scored = None
    if scores is not None and any(any(s.values()) for s in scores):
        gained = {side: flow([s[side] for s in scores]) for side in ("red", "blue")}
        scored = {t: gained[seen["roster"][t]] for t in features}
    return rates(net, features, len(trace), spots, {t: 1 if seen["roster"][t] == "red" else -1 for t in features}, scored)


def facing(solved, trace, seen):
    """{team: (angle of the bumper box in radians, -pi/4 to pi/4, and certainty)}, both [ticks], along each solved path."""
    from .heading import follow

    looks, _ = sightings(solved, trace, seen, "turn")
    return {t: follow([(i, seen["headings"][k].astype(float)) for i, _, k in rows], len(trace)) for t, rows in looks.items()}
