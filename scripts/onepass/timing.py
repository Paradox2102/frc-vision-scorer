"""How long does the one-pass engine take per match, and what does each part add?

    python -m scripts.onepass.timing OUT.json REPLAY_ID ... [--repeat 2] [--detector X.pt] [--shots A.pt B.pt]

REPLAY_ID is a finished one-pass job on this machine: its cameras, clock and line-up are reused, so only the engine is timed.
Every setup runs warm and in turn. A run is marked "busy" when another program uses the GPU or the CPU is loaded, and
busy times must not be compared.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

MAC_BUSY = 10  # percent of the GPU's time that another program may use on a Mac


def reading():
    """On a Mac: (now, {(pid, name): seconds of GPU time so far}) for every other program. Elsewhere None: nvidia-smi needs no start."""
    if sys.platform != "darwin":
        return None
    text = subprocess.run(["ioreg", "-r", "-c", "AGXDeviceUserClient", "-d", "1", "-w", "0"], capture_output=True, text=True, check=True).stdout
    used = Counter()
    for client in text.split("+-o ")[1:]:
        who = re.search(r'"IOUserClientCreator" = "pid (\d+), (.*)"', client)
        if who and int(who[1]) != os.getpid():
            used[int(who[1]), who[2]] += sum(map(int, re.findall(r'"accumulatedGPUTime"=(\d+)', client))) / 1e9
    if not used:
        raise RuntimeError("ioreg lists no programs that use the GPU, so this run cannot tell whether the Mac is busy")
    return time.perf_counter(), used


def others(start=None):
    """What else is running: [(MiB, name)] of other GPU programs, and the load per CPU core before we start.

    Every program on a Mac holds some graphics memory, so there it is [(percent of the GPU's time, name)] since ``start``,
    a reading(), or over the next second. The desktop alone takes 7 to 8%, so only more than MAC_BUSY counts."""
    load = round(os.getloadavg()[0] / os.cpu_count(), 2)
    if sys.platform == "darwin":
        if start is None:
            start = reading()
            time.sleep(1)
        (then, before), (now, after) = start, reading()
        shares = [(round(100 * (s - before[who]) / (now - then)), who[1]) for who, s in after.items()]
        return sorted((r for r in shares if r[0] > MAC_BUSY), reverse=True), load
    text = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, check=False).stdout
    rows = [r.split(", ") for r in text.strip().splitlines()]
    return [(int(m), n.rsplit("/", 1)[-1]) for p, m, n in rows if int(p) != os.getpid() and m.isdigit() and int(m) > 400], load


def cameras(whole, summary, key):
    """The cameras a replay was solved with. Replays from before one pass checked its own cameras only name the stored ones."""
    from scripts.onepass.shots_audit import views
    from web.field.calibration import CameraCalibration

    if "cameras" in whole:
        return {n: CameraCalibration.from_json(c["calibration"]) for n, c in whole["cameras"].items()}
    return views(summary, key)


def main():
    from web import app
    from web.field.onepass import engine, heading, shots
    from web.field.onepass.job import Scoreboard, find_scoreboard
    from web.score_ocr_filter import ScoreOcrFilter

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("replays", nargs="+")
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--detector", default="models/onepass/detector.pt")
    p.add_argument("--shots", nargs="*", default=["models/onepass/shots.pt"])
    a = p.parse_args()
    gpu, load = others()
    print("other GPU programs:", gpu or "none", "| load per core:", load, flush=True)
    nets = engine.Models(unified=a.detector, fields=["main", "corners"], cloth_conf=0.3, raw=True)
    setups = [("robots only", None, False, None)] + [(f"+ shots {Path(s).stem}", shots.load(s), False, None) for s in a.shots]
    if a.shots:
        best = setups[-1][1]
        setups += [("+ shots + headings", best, False, heading.load()), ("everything, with scoreboard", best, True, heading.load())]
    rows, warm = [], False
    for rid in a.replays:
        meta = json.loads((Path("web/replays") / rid / "meta.json").read_text())
        whole = json.loads((Path("web/replays") / rid / "whole_match.json").read_text())
        s, key, roster = meta["summary"], whole["summary"]["match_key"], whole["summary"]["whole_match"]["roster"]
        cams = cameras(whole, s, key)
        video = next(f for f in (Path(d) / f"{key}.mp4" for d in ("data/videos", "data/test_footage")) if f.exists())
        fps = app.cv2.VideoCapture(str(video)).get(app.cv2.CAP_PROP_FPS)
        match = {**{c: [t for t, v in roster.items() if v == c] for c in ("red", "blue")}, "fps": fps, "ranges": s["processing_ranges"], "periods": s["periods"], "video": str(video)}
        board, seconds = find_scoreboard(video), sum(b - a_ + 1 for a_, b in s["processing_ranges"]) / fps
        if not warm:
            r = match["ranges"][0]
            engine.observe_fast({**match, "ranges": [[r[0], r[0] + 240]]}, cams, nets, until=None, shots=setups[-1][1], turns=setups[-1][3])
            warm = True
        for turn in range(a.repeat):
            for name, shooter, scores, compass in setups:
                before, mark = others()[0], reading()
                reader = Scoreboard(board, 1080, app.InferenceJob._read_score_box, {c: ScoreOcrFilter() for c in ("blue", "red")}, fps) if scores and board else None
                start = time.perf_counter()
                seen, clock = engine.observe_fast(match, cams, nets, until=None, tap=reader.tap if reader else None, shots=shooter, turns=compass)
                if reader:
                    reader.finish(len(seen["robots"]))
                watched = time.perf_counter()
                trace, packed = engine.assemble(seen, cams)
                solved = engine.solve(match, trace, packed, seen["panels"], seen["roster"])
                solved_at = time.perf_counter()
                if shooter is not None:
                    engine.firing(solved, trace, seen, shooter)
                if compass is not None:
                    engine.facing(solved, trace, seen)
                end = time.perf_counter()
                row = {"match": key, "cameras": len(cams), "fps": round(fps), "match_s": round(seconds), "setup": name, "turn": turn,
                       "watch_s": round(watched - start, 1), "solve_s": round(solved_at - watched, 1), "credit_s": round(end - solved_at, 2),
                       "total_s": round(end - start, 1), "clean": not before and not others(mark)[0],
                       "stages": {k: round(v, 1) for k, v in sorted(clock.spent.items(), key=lambda x: -x[1])}}
                rows.append(row)
                print(json.dumps(row), flush=True)
                a.out.write_text(json.dumps({"others": gpu, "load": load, "rows": rows}, indent=1))
    for key in dict.fromkeys(r["match"] for r in rows):
        for name, *_ in setups:
            t = [r for r in rows if r["match"] == key and r["setup"] == name]
            best = min(r["total_s"] for r in t)
            print(f"{key:16} {t[0]['cameras']} cameras {t[0]['fps']} fps  {name:24} {best:6.1f} s per match, {t[0]['match_s'] / best:4.1f}x real time" + ("" if all(r["clean"] for r in t) else "  BUSY, not comparable"))
    print("median spread between turns:", round(float(np.median([abs(x["total_s"] - y["total_s"]) for x in rows for y in rows if x["match"] == y["match"] and x["setup"] == y["setup"] and x["turn"] < y["turn"]] or [0])), 1), "s")


if __name__ == "__main__":
    main()
