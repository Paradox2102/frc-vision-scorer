"""Run the one-pass engine for a scorer job and publish its paths."""

import copy
import json
import threading
import time
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from web.field.floor_fuel import save_floor_fuel
from web.field.hindsight import FILENAME
from web.field.hindsight.delivery import build
from web.field.view_names import camera_of

from . import credit, deliver, engine, shots

WEIGHTS = Path(__file__).resolve().parents[3] / "models/onepass/detector.pt"
SCORE_EVERY = 5  # analysed pictures between scoreboard reads, as in the live loop
_models = _shots = None
_lock = threading.Lock()


def models():
    """Loaded once per process and kept: about 1 GB, and loading takes longer than some matches' solve."""
    global _models
    with _lock:
        if _models is None:
            if not WEIGHTS.is_file() or WEIGHTS.stat().st_size < 1024:
                raise RuntimeError(f"Missing one-pass detector: {WEIGHTS}. Run git lfs pull.")
            _models = engine.Models(unified=str(WEIGHTS), fields=("main", "corners"), cloth_conf=0.3, raw=True)
        return _models


def cameras(views):
    """The engine's cameras from a job's calibrated views, each cut the way the job cuts it."""
    out, until = {}, None
    for view in views:
        if view.calibration is None:
            continue
        name = camera_of(view)
        if name in out:
            raise ValueError("The one-pass engine cannot follow a camera that moves during the match")
        cal = copy.copy(view.calibration)
        cal.crop_region = tuple(view.crop)
        out[name] = cal
        end = getattr(view, "active_until_frame", None)
        if name != "main" and end is not None:
            until = end + 1 if until is None else min(until, end + 1)
    if "main" not in out:
        raise ValueError("The one-pass engine needs a calibrated main camera")
    return out, until


def shot_network():
    """The shot network, or None without its weights: paths and scores do not depend on it."""
    global _shots
    with _lock:
        if _shots is None and shots.WEIGHTS.is_file() and shots.WEIGHTS.stat().st_size > 1024:
            _shots = shots.load()
        return _shots


class Scoreboard:
    """Read both alliance scores beside the pass. Keeps only small copies of the score boxes, never whole pictures."""

    def __init__(self, regions, height, read, filters, fps, workers=4):
        self.regions, self.height, self.read, self.filters, self.fps = regions, height, read, filters, fps
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="score")
        self.jobs = []

    def tap(self, index, frame, image):
        if index < 10 or index % SCORE_EVERY:
            return
        for side in ("blue", "red"):
            box = self.regions.get(f"{side}_center")
            if box is None:
                continue
            x, y, w, h = box
            roi = image[:self.height][y:y + h, x:x + w]
            if roi.shape[:2] == (h, w) and roi.size:
                self.jobs.append((index, frame, side, self.pool.submit(self.read, roi.copy())))

    def finish(self, count):
        """[{red, blue}] per analysed picture. Reads are accepted in time order, exactly as in the live loop."""
        changes, now = {}, {"blue": 0, "red": 0}
        for index, frame, side, job in self.jobs:
            value = self.filters[side].accept(job.result(), frame / self.fps)
            if value is not None:
                now[side] = value
            changes[index] = dict(now)
        self.pool.shutdown()
        rows, last = [], {"blue": 0, "red": 0}
        for i in range(count):
            last = changes.get(i, last)
            rows.append(last)
        return rows

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def run(match, views, video, *, regions, height, read, filters, stopped=lambda: False, progress=None):
    """Perception, scoreboard and solve. ``match`` holds red, blue, fps, ranges and periods."""
    from web.hud_draw import main_thumb

    start = time.monotonic()
    cams, until = cameras(views)
    nets, shooter = models(), shot_network()
    loaded = time.monotonic()
    board = Scoreboard(regions, height, read, filters, match["fps"])
    thumbs, first = [], []
    total = sum(b - a + 1 for a, b in match["ranges"]) / max(1, round(match["fps"] / engine.FPS))

    def tap(index, frame, image):
        if stopped():
            raise InterruptedError("Stopped by user")
        thumbs.append(main_thumb(image[:height]))
        if len(first) < 2:
            first.append(image.copy())
        board.tap(index, frame, image)
        if progress is not None and index % 50 == 0:
            progress(min(1.0, index / total))

    try:
        seen, _ = engine.observe_fast({**match, "video": video}, cams, nets, until=until, tap=tap, shots=shooter)
        watched = time.monotonic()
        scores = board.finish(len(seen["robots"]))
    finally:
        board.close()
    read_done = time.monotonic()
    trace, packed = engine.assemble(seen, cams)
    solved = engine.solve(match, trace, packed, seen["panels"], seen["roster"])
    fired = engine.firing(solved, trace, seen, shooter) if shooter is not None else None
    end = time.monotonic()
    timings = {"onepass.models": loaded - start, "onepass.watch": watched - loaded, "onepass.scores": read_done - watched,
               "onepass.solve": end - read_done}
    return {"seen": seen, "trace": trace, "packed": packed, "solved": solved, "scores": scores, "fired": fired, "thumbs": thumbs,
            "first": first, "main_camera": cams["main"].camera_center, "timings": timings}


def scoring_events(points, frames, roster, fps):
    """One event per whole point. Shares below a point carry over to the robot's next one."""
    names, owed, out = deliver.stations(roster), Counter(), []
    clock = [f["frame_num"] / fps for f in frames]
    for e in points.get("events", ()):
        i = min(len(clock) - 1, bisect_left(clock, float(e["t"])))
        for team, share in (e.get("splits") or {}).items():
            if team not in names:
                continue
            owed[team] += float(share)
            while owed[team] >= 0.5:
                owed[team] -= 1
                out.append({"frame_num": i, "alliance": roster[team], "slot": names[team], "confidence": None,
                            "timestamp": round(float(e["t"]), 3), "team_number": team, "robot_label": team})
    return out


def publish(directory, found, *, job_id, match_key, roster, periods, fps, summary):
    """Write whole_match.json and the fuel document, and join the paths into replay frames.

    Returns (info, Delivery, fuel document or None)."""
    paths = found["solved"]
    counts = Counter(r["state"] for f in paths["frames"] for r in f["robots"])
    if not counts["visible"]:
        raise ValueError("Whole-match solver found no paths")
    live = deliver.live_rows(paths["frames"], found["trace"], roster, found["seen"]["panels"], found["scores"])
    info = {"status": "complete", "file": FILENAME, "frames": len(live), "roster": roster, "visible": counts["visible"],
            "estimated": counts["estimated"], "embeddings": len(found["packed"]["keys"]),
            "panels": sum(map(len, found["seen"]["panels"].values())),
            "prepare_s": round(found["timings"]["onepass.watch"], 3), "solve_s": round(found["timings"]["onepass.solve"], 3),
            "models": "onepass", "embedding_dim": int(found["packed"]["vectors"].shape[1]), "engine": "onepass"}
    paths["summary"].update(replay_id=job_id, match_key=match_key, source_fps=fps, periods=periods,
                            processing_ranges=summary["processing_ranges"], tracking_backend_used="onepass", whole_match=info)
    target = Path(directory) / FILENAME
    tmp = target.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(paths, allow_nan=False, separators=(",", ":")))
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    events, fuel = [], None
    if found["fired"] is not None:
        fuel = credit.document(found["fired"], paths["frames"], found["scores"], roster, periods, fps,
                               ids={"meta": {"replay_id": job_id, "match_key": match_key}})
        save_floor_fuel(Path(directory) / "floor_fuel.json.gz", fuel)
        events = scoring_events(fuel["point_attribution"], paths["frames"], roster, fps)
    return info, build(live, events, paths["frames"], found["trace"], roster, periods, fps), fuel
