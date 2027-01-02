"""Run the one-pass engine for a scorer job and publish its paths."""

import copy
import json
import os
import threading
import time
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from web.field.floor_fuel import save_floor_fuel
from web.field.hindsight import FILENAME
from web.field.hindsight.delivery import build
from web.field.view_names import camera_of

from . import attendance, ball_counter, carpet, credit, deliver, engine, fouls, lens_check, lights, referees, shots

WEIGHTS = Path(__file__).resolve().parents[3] / "models/onepass/detector.pt"
SCORE_EVERY = 5  # analysed pictures between scoreboard reads, as in the live loop
_models = _shots = _heading = None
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


def heading_network():
    """The network for the angle of bumper boxes, or None when its weights are missing."""
    from . import heading

    global _heading
    with _lock:
        if _heading is None and heading.WEIGHTS.is_file() and heading.WEIGHTS.stat().st_size > 1024:
            _heading = heading.load()
        return _heading


def find_scoreboard(path, samples=14, need=4):
    """Where this recording shows the clock and both scores, as {"match_clock", "red_center", "blue_center"} boxes in
    full-picture pixels, or None. Events move the graphic, put red on either side and change it between matches, so look
    at the recording instead of trusting a stored position."""
    from collections import Counter

    import cv2

    from web.field.camera_orientation import open_capture
    from web.scoreboard import detect_regions

    cap, seen = open_capture(path), []
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for share in np.linspace(0.12, 0.8, samples):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(share * count))
        ok, image = cap.read()
        if ok and (boxes := detect_regions(image)):
            seen.append(tuple(sorted((k, tuple(v)) for k, v in boxes.items())))
    cap.release()
    if not seen:
        return None

    def close(a, b):
        return all(k == m and max(abs(p - q) for p, q in zip(v, w, strict=True)) <= 8 for (k, v), (m, w) in zip(a, b, strict=True))

    best = max(Counter(seen), key=lambda b: sum(close(b, c) for c in seen))
    return dict(best) if sum(close(best, c) for c in seen) >= need else None


def forgiving(read):
    """The clock reader, answering None when Tesseract fails on one picture instead of ending the job."""
    import pytesseract

    def safe(picture):
        try:
            return read(picture)
        except pytesseract.TesseractError:
            return None

    return safe


def watch_lights(cams, bars, since, until):
    """Looks at the lights over the driver stations during the pass, or None without any."""
    try:  # a light behind the ball counter is not a light. The counter's icon sits on either side of the number
        watch = lights.Watch(cams, hide=[(x - h, y, w + 2 * h, h) for x, y, w, h in (bars or {}).values()], since=since, until=until)
        return watch if watch.lights else None
    except Exception as e:  # noqa: BLE001 - an extra must never cost a match
        print(f"  [onepass] No station lights: {type(e).__name__}: {e}")
        return None


def match_span(periods, fps):
    """(first, last) second of the match in the recording, or None. Pictures go on after the buzzer."""
    return ((periods[0].get("true_start_frame") or periods[0]["start_frame"]) / fps, periods[-1]["end_frame"] / fps) if periods else None


def who_played(nets, stills, cams, seen, frames, told, fps, periods=()):
    """The teams whose robot did not play, or None if that could not be looked up."""
    roster, span = seen["roster"], match_span(periods, fps)
    span = tuple(s * fps for s in span) if span else (frames[0]["frame_num"], frames[-1]["frame_num"])
    try:
        rows = attendance.check(seen["robots"], frames, roster, told, span,
                                lambda side, teams: attendance.standing(nets, stills, cams, frames, span, side, teams))
    except Exception as e:  # noqa: BLE001 - an extra must never cost a match
        print(f"  [onepass] Attendance not checked: {type(e).__name__}: {e}")
        return None
    if rows:
        print("  [onepass] Robots without a path: " + ". ".join(f"{r['team']} ({r['station']}) {r['verdict']}, {r['why']}" for r in rows))
    return rows


def station_lights(watch, frames, fps, roster, periods=()):
    """What the lights showed, checked against the solved paths, or None. Paths and scores do not depend on them."""
    from . import calls

    if watch is None:
        return None
    try:
        told = lights.compare(watch.finish(fps, roster, match_span(periods, fps)), calls.Seen(frames, fps, roster))
    except Exception as e:  # noqa: BLE001
        print(f"  [onepass] Station lights not read: {type(e).__name__}: {e}")
        return None
    odd = "".join(f". {e['team']}: {e['kind']} {e['t0']:.0f}-{e['t1']:.0f} s ({e['why']})" for e in told["events"])
    print(f"  [onepass] Station lights: {len(told['stations'])} of 6 seen{odd}")
    return told


class Scoreboard:
    """Read both alliance scores beside the pass. Keeps only small copies of the score boxes, never whole pictures."""

    def __init__(self, regions, height, read, filters, fps, workers=4):
        self.regions, self.height, self.read, self.filters, self.fps = regions, height, read, filters, fps
        # Every Tesseract process starts a thread per core and spins. Several at once stall each other: 18 minutes a match on two cores.
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # read when a process starts, so it only reaches Tesseract, not this one
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="score")
        self.jobs, self.bars, self.counts = [], None, []  # ``bars``: where the ball counter sits, if there is one
        self.totals = []  # the total score by the ball counter's reader, for the points that are no balls

    def tap(self, index, frame, image):
        if self.bars is not None:
            for side, (x, y, w, h) in self.bars.items():
                self.counts.append((index, side, self.pool.submit(ball_counter.read, image[y:y + h, x:x + w].copy())))
        if index < 10 or index % SCORE_EVERY:
            return
        for side in ("blue", "red"):
            box = self.regions.get(f"{side}_center")
            if box is None:
                continue
            x, y, w, h = box
            roi = image[:self.height][y:y + h, x:x + w]
            if roi.shape[:2] == (h, w) and roi.size:
                roi = roi.copy()
                self.jobs.append((index, frame, side, self.pool.submit(self.read, roi)))
                if self.bars is not None:
                    self.totals.append((index, side, self.pool.submit(ball_counter.read, roi)))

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

    def balls(self, count):
        """[{red, blue}] balls scored so far per analysed picture, or None without a readable counter."""
        if self.bars is None:
            return None
        reads = {side: [None] * count for side in self.bars}
        for index, side, job in self.counts:
            if index < count:
                reads[side][index] = job.result()
        if min(sum(v is not None for v in r) for r in reads.values()) < 0.3 * count:
            return None
        rows = {side: ball_counter.settle(r) for side, r in reads.items()}
        return [{side: int(rows[side][i]) for side in ("red", "blue")} for i in range(count)]

    def gaps(self):
        """{side: [(analysed picture, total minus balls)]} where one picture showed both, or None without a ball counter.

        Not from ``finish`` and ``balls``: those hold old values until new ones are sure, each in its own way."""
        if self.bars is None:
            return None
        counts, out = {(i, side): job for i, side, job in self.counts}, {"red": [], "blue": []}
        for i, side, job in self.totals:
            total, balls = job.result(), counts[i, side].result()
            if total is not None and balls is not None:
                out[side].append((i, total - balls))
        return out

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def run(match, views, video, *, regions, height, read, filters, stopped=lambda: False, progress=None):
    """Perception, scoreboard and solve. ``match`` holds red, blue, fps, ranges and periods."""
    from web.hud_draw import main_thumb

    start = time.monotonic()
    cams, until = cameras(views)
    window = match["ranges"][0][0] / match["fps"], min(match["ranges"][-1][1], until or np.inf) / match["fps"]
    with ThreadPoolExecutor(2) as pool:  # both are processor work, so they run while the models load
        checked, bars = pool.submit(lens_check.refresh, video, cams, window), pool.submit(ball_counter.search, video)
        nets, shooter, compass = models(), shot_network(), heading_network()
        cams, notes, since = checked.result()
        bars = bars.result()
    print(f"  [onepass] Ball counter: {bars}" if bars else "  [onepass] No ball counter in the picture. Using the total score")
    for n, note in notes.items():
        off = "" if note.get("off_m") is None else f" (tags {note['off_m']:.2f} m off" + (f", now {note['now_m']:.2f})" if note.get("now_m") is not None else ")")
        print(f"  [onepass] Camera {n}: {note['action']}{off}. {note['reason']}")
    loaded = time.monotonic()
    board = Scoreboard(regions, height, read, filters, match["fps"])
    board.bars = bars
    moved = {n: int(t * match["fps"]) for n, t in since.items()}
    watch = watch_lights(cams, bars, moved, until)
    refs = watch_referees(cams) if bars else None  # without a ball counter there are no calls to join them with
    ground = carpet.Watch(cams["main"]) if carpet.wanted() else None
    thumbs, first = [], []
    total = sum(b - a + 1 for a, b in match["ranges"]) / max(1, round(match["fps"] / engine.FPS))
    stills = attendance.Stills(cams, int(total))

    def tap(index, frame, image):
        if stopped():
            raise InterruptedError("Stopped by user")
        thumbs.append(main_thumb(image[:height]))
        if len(first) < 2:
            first.append(image.copy())
        board.tap(index, frame, image)
        if watch is not None:
            watch.tap(index, frame, image)
        if refs is not None:
            refs.tap(index, frame, image)
        stills.tap(index, frame, image)
        if ground is not None:
            ground.tap(index, frame, image)
        if progress is not None and index % 50 == 0:
            progress(min(1.0, index / total))

    try:
        seen, _ = engine.observe_fast({**match, "video": video}, cams, nets, until=until, since=moved, tap=tap, shots=shooter, turns=compass)
        watched = time.monotonic()
        balls = board.balls(len(seen["robots"]))
        scores, gaps = board.finish(len(seen["robots"])), board.gaps()
    except BaseException:
        if refs is not None:
            refs.close()
        if ground is not None:
            ground.close()
        raise
    finally:
        board.close()
    read_done = time.monotonic()
    trace, packed = engine.assemble(seen, cams)
    solved = engine.solve(match, trace, packed, seen["panels"], seen["roster"])
    fired = engine.firing(solved, trace, seen, shooter, balls or scores) if shooter is not None else None
    turned = engine.facing(solved, trace, seen) if compass is not None and seen["headings"] is not None else None
    solved_at = time.monotonic()
    told = station_lights(watch, solved["frames"], match["fps"], seen["roster"], match.get("periods") or ())
    lit_at = time.monotonic()
    absent = who_played(nets, stills, cams, seen, solved["frames"], told, match["fps"], match.get("periods") or ())
    counted_at = time.monotonic()
    signs = referee_signals(refs, match["fps"], match.get("periods") or ())
    end = time.monotonic()
    fill_gaps(ground, solved, seen, trace)
    filled_at = time.monotonic()
    timings = {"onepass.models": loaded - start, "onepass.watch": watched - loaded, "onepass.scores": read_done - watched,
               "onepass.solve": solved_at - read_done, "onepass.lights": lit_at - solved_at,
               "onepass.attendance": counted_at - lit_at, "onepass.referees": end - counted_at,
               **({"onepass.carpet": filled_at - end} if ground is not None else {})}
    return {"seen": seen, "trace": trace, "packed": packed, "solved": solved, "scores": scores, "balls": balls, "gaps": gaps, "fired": fired, "turned": turned, "lights": told, "signs": signs, "absent": absent, "thumbs": thumbs,
            "first": first, "main_camera": cams["main"].camera_center, "cameras": cams, "camera_notes": notes, "timings": timings}


def watch_referees(cams):
    """Follows the officials during the pass, or None if that cannot be done. Nothing else depends on it."""
    try:
        return referees.Watch(cams["main"])
    except Exception as e:  # noqa: BLE001 - an extra must never cost a match
        print(f"  [onepass] No referees: {type(e).__name__}: {e}")
        return None


def fill_gaps(ground, solved, seen, trace):
    """Places for robots no detector saw, from bumper colour and empty carpet. Measured places of the main camera stay."""
    if ground is None:
        return
    whole = copy.deepcopy(solved["frames"])
    try:
        done = ground.finish(solved, seen, trace)
    except Exception as e:  # noqa: BLE001 - an extra must never cost a match
        solved["frames"] = whole
        print(f"  [onepass] Gaps not filled: {type(e).__name__}: {e}")
        return
    print(f"  [onepass] Gaps: {len(done)} filled, {sum(d['ticks'][1] - d['ticks'][0] + 1 for d in done) / engine.FPS:.0f} s of robot time. {sum(d['dropped'] for d in done)} corner places dropped over empty carpet")


def referee_signals(refs, fps, periods=()):
    """What the officials signalled, or None."""
    if refs is None:
        return None
    try:
        signs = refs.finish(fps, match_span(periods, fps))
    except Exception as e:  # noqa: BLE001
        print(f"  [onepass] Referees not read: {type(e).__name__}: {e}")
        return None
    print(f"  [onepass] Referees: {refs.seconds:.0f} s of officials in view, {sum(e['kind'] == 'count' for e in signs)} counts, {sum(e['strength'] >= referees.UP for e in signs)} clear signals in all")
    return signs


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


def publish(directory, found, *, job_id, match_key, roster, periods, fps, summary, breakdown=None):
    """Write whole_match.json, the fuel document and the foul calls, and join the paths into replay frames.

    ``breakdown`` is the official result of the match, if it is out.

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
    if found.get("turned"):  # degrees, counter-clockwise from +x, one entry per frame. None where nobody saw the robot.
        paths["boxes"] = {t: {"deg": [None if np.isnan(a) else round(float(np.degrees(a)), 1) for a in h],
                                 "sure": [round(float(c), 2) for c in sure]} for t, (h, sure) in found["turned"].items()}
    # The calibrations this match was really solved with. The stored ones stay as they are.
    paths["cameras"] = {n: {"calibration": c.to_json(), "check": found["camera_notes"][n]} for n, c in found["cameras"].items()}
    target = Path(directory) / FILENAME
    tmp = target.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(paths, allow_nan=False, separators=(",", ":")))
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    if found.get("gaps"):
        calls = fouls.read(found["gaps"], paths["frames"], roster, periods, fps, breakdown, found.get("signs"), found.get("lights"))
        fouls.save(directory, calls)
        info["foul_calls"] = len(calls["calls"])
    if found.get("lights"):
        lights.save(directory, found["lights"])
    if found.get("absent") is not None:
        attendance.save(directory, found["absent"])
    events, fuel = [], None
    if found["fired"] is not None:
        times = np.array([f["frame_num"] for f in paths["frames"]]) / fps
        fired, impossible = credit.able(found["fired"], times, found.get("lights"), found.get("absent"))
        if impossible:
            print("  [onepass] Shots a robot cannot have fired, not counted: " + ", ".join(f"{t} {n['hub']:.0f} at the hub, {n['elsewhere']:.0f} elsewhere" for t, n in impossible.items()))
        fuel = credit.document(fired, paths["frames"], found["scores"], roster, periods, fps, impossible=impossible,
                               ids={"meta": {"replay_id": job_id, "match_key": match_key}}, counter=found.get("balls"))
        save_floor_fuel(Path(directory) / "floor_fuel.json.gz", fuel)
        events = scoring_events(fuel["point_attribution"], paths["frames"], roster, fps)
    return info, build(live, events, paths["frames"], found["trace"], roster, periods, fps), fuel
