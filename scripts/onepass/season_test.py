"""Track robots at events and in seasons the detector never saw.

    python -m scripts.onepass.season_test prepare ROOT VIDEO ...        clock, line-up and cameras, no predictions
    python -m scripts.onepass.season_test sheets ROOT MATCH ...         numbered pictures for a reviewer to name robots
    python -m scripts.onepass.season_test run ROOT DETECTOR.pt NAME     track every prepared match and score it
    python -m scripts.onepass.season_test score ROOT NAME ...           score finished runs again

ROOT/cal holds calibrate_event output, ROOT/marks/<match>.json the reviewer's answers:
{"<frame>": {"<box number>": "<team>" | null, ...}} with null for a box that is no robot or cannot be told.
Marks are made from the pictures alone, before any tracking exists for the match.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from web.students.paths import MAIN

STEP = 240  # source frames between marks: eight seconds
BIG = MAIN / "runs/train/det_v5_yolo26l_1280/weights/best.pt"  # proposes boxes for the reviewer, never the detector under test


def prepare(video, root):
    from web import app
    from web.field import season
    from web.field.ground_truth import video_fingerprint

    key = video.stem
    out = root / "matches" / f"{key}.json"
    if out.exists():
        return key, "kept"
    cap = cv2.VideoCapture(str(video))
    fps, total, w, h = (cap.get(getattr(cv2, f"CAP_PROP_{n}")) for n in ("FPS", "FRAME_COUNT", "FRAME_WIDTH", "FRAME_HEIGHT"))
    cap.release()
    game = season.season_for_event(key.split("_")[0])
    over = int(h * app.OVERHEAD_CROP_RATIO)
    region = app.scale_ocr_regions(int(w), over).get("match_clock")
    step = max(1, round(fps * app.MATCH_CLOCK_SAMPLE_SECONDS))
    samples = app.scan_clock_samples(video, int(total), step, over, lambda o: app.read_match_clock_roi(o, region))
    ranges, periods, fallback, why = app.compute_active_windows(samples, fps, int(total), auto_s=game.auto_s, teleop_s=game.teleop_s)
    row = next(m for m in json.loads(Path(f".parallax-dev/numbers/tba/{key.split('_')[0]}.json").read_text()) if m["key"] == key)
    end = None
    if game.endgame_layout_switch:
        from web.field import auto_calibrate as ac

        clock = ac.endgame_start_from_clock(samples, fps, periods, game)
        end = int(ac.endgame_cutoff(game, (18.0, 1e9), clock=clock)["cutoff_s"] * fps)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"key": key, "video": str(video), "fps": fps, "ranges": [list(r) for r in ranges], "periods": periods,
                               "red": row["red"], "blue": row["blue"], "fingerprint": video_fingerprint(video),
                               "corners_until": end, "clock": "failed: " + str(why) if fallback else "ok"}, indent=1))
    return key, "clock failed" if fallback else "ok", ranges, end


def cameras(root, key):
    from web.field.calibration import CameraCalibration

    doc = json.loads((root / "cal" / f"{key}.json").read_text())["cameras"]
    return {n: CameraCalibration.from_json(c["calibration"]) for n, c in doc.items() if c["status"] == "ready" and c.get("calibration")}


def frames_for(match):
    """Frames to mark, on the engine's 10 Hz grid."""
    step = max(1, round(match["fps"] / 10))
    lo, hi = match["ranges"][0][0], match["ranges"][-1][1]
    first = lo + (-lo) % step + 5 * step
    return [f for f in range(first, hi, STEP // step * step) if any(a <= f <= b for a, b in match["ranges"])]


def sheets(root, key):
    """One picture per marked frame: the whole field with numbered boxes, then each box enlarged at three moments."""
    from ultralytics import YOLO

    match = json.loads((root / "matches" / f"{key}.json").read_text())
    crop = json.loads((root / "cal" / f"{key}.json").read_text())["layout"]["main"]["crop"]
    x0, y0, w, h = (int(v) for v in crop)
    net, cap, boxes = YOLO(str(BIG)), cv2.VideoCapture(match["video"]), {}
    out = root / "sheets" / key
    out.mkdir(parents=True, exist_ok=True)
    around = (-6, 0, 6)
    for f in frames_for(match):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f + around[0])
        near = {}
        for d in range(around[0], around[-1] + 1):
            ok, image = cap.read()
            if ok and d in around:
                near[d] = image[y0:y0 + h, x0:x0 + w]
        if 0 not in near:
            continue
        r = net.predict(near[0], imgsz=1280, conf=0.2, verbose=False)[0]
        found = [b.tolist() for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), strict=True) if int(c) == 1]
        keep = []
        for b in found:
            if not any(overlap(b, k) > 0.55 for k in keep):
                keep.append(b)
        boxes[f] = [[round(v, 1) for v in b] for b in sorted(keep)]
        field = near[0].copy()
        for n, b in enumerate(boxes[f], 1):
            p, q = (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))
            cv2.rectangle(field, p, q, (0, 255, 255), 2)
            cv2.putText(field, str(n), (p[0], max(20, p[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
            cv2.putText(field, str(n), (p[0], max(20, p[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        tiles = []
        for n, b in enumerate(boxes[f][:12], 1):
            cx, cy, s = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]) * 0.65 + 8
            row = []
            for d in around:
                src = near.get(d, near[0])
                m = np.float32([[160 / (2 * s), 0, 80 - cx * 160 / (2 * s)], [0, 160 / (2 * s), 80 - cy * 160 / (2 * s)]])
                row.append(cv2.warpAffine(src, m, (160, 160), flags=cv2.INTER_CUBIC))
            tile = cv2.hconcat(row)
            cv2.putText(tile, str(n), (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
            cv2.putText(tile, str(n), (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            tiles.append(tile)
        while len(tiles) % 4:
            tiles.append(np.zeros((160, 480, 3), np.uint8))
        rows = [cv2.hconcat(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
        width = max(w, 1920)
        page = [cv2.copyMakeBorder(i, 0, 4, 0, width - i.shape[1], cv2.BORDER_CONSTANT) for i in [field, *rows]]
        cv2.imwrite(str(out / f"{f:06d}.jpg"), cv2.vconcat(page), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (root / "boxes").mkdir(exist_ok=True)
    (root / "boxes" / f"{key}.json").write_text(json.dumps(boxes))
    return key, len(boxes), sum(map(len, boxes.values()))


def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def truth(root, key, main, whole_only=False):
    """{frame: {team: {"xy": field metres}}} from the reviewer's names, on the ground under each numbered box, plus robots
    the reviewer found without a box. ``whole_only`` leaves out robots whose bumper was partly hidden: their mark can sit
    half a robot away from the truth."""
    from web.field.onepass.engine import place

    marks, boxes = (json.loads((root / n / f"{key}.json").read_text()) for n in ("marks", "boxes"))
    extra = root / "marks_extra" / f"{key}.json"
    extra = json.loads(extra.read_text()) if extra.exists() else {}
    partial = {(f, int(n)) for f, rows in (extra.get("partial") or {}).items() for n in rows}
    out, size = {}, main.crop_region[2:]
    spots = [(f, team, tuple(boxes[f][int(n) - 1])) for f, names in marks.items() for n, team in names.items()
             if team is not None and not (whole_only and (f, int(n)) in partial)]
    spots += [(f, team, (x - 1, y - 2, x + 1, y)) for f, rows in (extra.get("missed") or {}).items() for x, y, team in rows if not whole_only]
    for f, team, box in spots:
        spot = place(box, main, size)
        if spot is not None:
            out.setdefault(int(f), {}).setdefault(str(team), {"xy": list(spot[:2])})
    return out


def score(root, key, main, result, whole_only=False, radius=1.0):
    """[correct, wrong team, unnamed, missed]. Each mark is paired with at most one tracked robot, nearest overall."""
    from scipy.optimize import linear_sum_assignment

    frames = {f["frame_num"]: f["robots"] for f in result["frames"]}
    count = [0, 0, 0, 0]
    for f, marks in truth(root, key, main, whole_only).items():
        rows = frames.get(f) or frames[min(frames, key=lambda n: abs(n - f))]
        teams = list(marks)
        d = np.array([[np.hypot(marks[t]["xy"][0] - r["field_pos"][0], marks[t]["xy"][1] - r["field_pos"][1]) for r in rows] for t in teams]).reshape(len(teams), -1)
        pairs = {i: j for i, j in zip(*linear_sum_assignment(np.where(d <= radius, d, 1e6)), strict=True) if d[i, j] <= radius} if len(rows) else {}
        for i, t in enumerate(teams):
            team = rows[pairs[i]].get("team_number") if i in pairs else None
            count[3 if i not in pairs else 2 if team is None else 0 if str(team) == t else 1] += 1
    return count


def report(root, name):
    """Print and save the scores of finished runs, per match and per event."""
    out, sums = {}, {}
    for file in sorted((root / "runs" / name).glob("*.json")):
        key, result = file.stem, json.loads(file.read_text())
        main = cameras(root, key)["main"]
        out[key] = {k: score(root, key, main, result, w, r) for k, w, r in (("all", False, 1), ("clear", True, 1), ("all_1.5m", False, 1.5), ("clear_0.5m", True, 0.5))}
        for group in (key.split("_")[0], "total"):
            for k, c in out[key].items():
                sums.setdefault(group, {}).setdefault(k, np.zeros(4, int))[:] += c
    (root / "runs" / f"{name}.score.json").write_text(json.dumps(out, indent=1))
    for group, row in {**{k: {n: np.array(c) for n, c in v.items()} for k, v in out.items()}, **sums}.items():
        print(f"{name:22} {group:14}", "   ".join(f"{k} {c[0]}/{c.sum()} {c[0] / max(1, c.sum()):.1%} wrong {c[1]}" for k, c in row.items()), flush=True)


def run(root, detector, name, only):
    from web.field.onepass import engine

    models, warm = engine.Models(unified=str(detector), fields=["main", "corners"], cloth_conf=0.3, raw=True), False
    for file in sorted((root / "matches").glob("*.json")):
        match = json.loads(file.read_text())
        key = match["key"]
        if (only and key not in only) or not (root / "marks" / f"{key}.json").exists():
            continue
        cams, until = cameras(root, key), match["corners_until"]
        if not warm:
            r = match["ranges"][0]
            engine.observe_fast({**match, "ranges": [[r[0], r[0] + 120]]}, cams, models, until=until)
            warm = True
        start = time.perf_counter()
        obs, _ = engine.observe_fast(match, cams, models, until=until)
        trace, packed = engine.assemble(obs, cams)
        result = engine.solve(match, trace, packed, obs["panels"], obs["roster"])
        result["wall_s"] = round(time.perf_counter() - start, 1)
        result["robots_seen_per_tick"] = round(float(np.mean([len(v) for v in obs["robots"].values()])), 2)
        (root / "runs" / name).mkdir(parents=True, exist_ok=True)
        (root / "runs" / name / f"{key}.json").write_text(json.dumps(result, default=float))
        print(key, sorted(cams), result["wall_s"], "s,", result["robots_seen_per_tick"], "sightings per tick", flush=True)
    report(root, name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["prepare", "sheets", "run", "score"])
    p.add_argument("root", type=Path)
    p.add_argument("args", nargs="*")
    p.add_argument("--only", nargs="*", default=[])
    a = p.parse_args()
    if a.what == "score":
        for name in a.args:
            report(a.root, name)
        return
    if a.what == "run":
        run(a.root, Path(a.args[0]), a.args[1], set(a.only))
        return
    for x in a.args:
        print(*(prepare(Path(x), a.root) if a.what == "prepare" else sheets(a.root, x)), flush=True)


if __name__ == "__main__":
    main()
