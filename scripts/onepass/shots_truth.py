"""Shots, makes and misses per robot on simulated broadcasts, against the simulator's own record of every ball.

    python -m scripts.onepass.shots_truth PACKS VIDEOS OUT.json [2026arc_qm47 ...] [--save DIR]

The whole one-pass chain runs on the video: robots, numbers, paths, shots, the scoreboard and point credit. Only the camera
positions come from the simulator. Run it on matches the shot network never trained on.
"""

import argparse
import json
import pickle
import time
import zipfile
from pathlib import Path

import numpy as np

HELD = ("2026arc_qm47", "2026joh_qm29", "2026mil_qm40")


def camera(c, size, place):
    from web.field.calibration import CameraCalibration

    k = list(c["k"]) + [0.0] * (3 - len(c["k"]))
    return CameraCalibration(K=np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]]), D=np.array([k[0], k[1], 0, 0, k[2]]),
                             rvec=np.array(c["rvec"], float).reshape(3, 1), tvec=np.array(c["tvec"], float).reshape(3, 1), image_size=tuple(size),
                             crop_region=(*place, *size), field_season="2026-rebuilt-welded", mode="pinhole")


def load(pack):
    with zipfile.ZipFile(pack) as z:
        root = z.namelist()[0].split("/")[0] + "/"
        shots, places, ends = (json.loads(z.read(root + n)) for n in ("scoring_truth.json", "positions_truth.json", "alliance/index.json"))
    e, first = shots["events"], shots["first_source_frame"]
    at = {k: v - first for k, v in e.items()}
    sides = {"red": [shots["teams"][s] for s in ("R1", "R2", "R3")], "blue": [shots["teams"][s] for s in ("B1", "B2", "B3")]}
    match = {**sides, "fps": 30.0, "ranges": [[max(0, at["match_start"]), at["auto_end"]], [at["teleop_start"], at["match_end"]]],
             "periods": [{"label": "auto", "start_frame": max(0, at["match_start"]), "end_frame": at["auto_end"], "start_seconds": 20},
                         {"label": "teleop", "start_frame": at["teleop_start"], "end_frame": at["match_end"], "start_seconds": 140}]}
    cams = {"main": camera(places["camera"], (1920, 540), (0, 160))}
    for c in ends["cameras"]:
        cams["corner_left" if c["place"][0] < 500 else "corner_right"] = camera(c["fitted"], c["size"], c["place"])
    truth = {str(r["team"]): {"alliance": r["alliance"], "shots": r["shots"], "scored": r["scored"], "counted": r["scored_and_counted"], "missed": r["missed"]}
             for r in shots["scoring"]["robots"].values()}
    return shots["match"], match, cams, truth


def main():
    from web import app
    from web.field.onepass import credit, engine
    from web.field.onepass.job import Scoreboard, find_scoreboard, models, shot_network
    from web.score_ocr_filter import ScoreOcrFilter

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packs", type=Path)
    p.add_argument("videos", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("matches", nargs="*", default=list(HELD))
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    nets, shooter, out = models(), shot_network(), {}
    for name in a.matches:
        key, match, cams, truth = load(next(a.packs.glob(f"sim_{name}_training_*.zip")))
        video = next(a.videos.glob(f"sim_{name}_*broadcast_1080p.mp4"))
        import cv2

        last = int(cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FRAME_COUNT)) - 25  # the recording can stop just before the buzzer
        match["ranges"][-1][1] = match["periods"][-1]["end_frame"] = min(match["ranges"][-1][1], last)
        start, board = time.time(), find_scoreboard(video)
        score = Scoreboard(board, 1080, app.InferenceJob._read_score_box, {s: ScoreOcrFilter() for s in ("blue", "red")}, 30.0)
        seen, _ = engine.observe_fast({**match, "video": str(video)}, cams, nets, until=None, tap=score.tap, shots=shooter)
        scores = score.finish(len(seen["robots"]))
        trace, packed = engine.assemble(seen, cams)
        solved = engine.solve(match, trace, packed, seen["panels"], seen["roster"])
        fired = engine.firing(solved, trace, seen, shooter)
        if a.save:
            a.save.mkdir(parents=True, exist_ok=True)
            (a.save / f"{key}.pkl").write_bytes(pickle.dumps({"fired": fired, "frames": solved["frames"], "scores": scores, "roster": seen["roster"], "match": match}))
        doc = credit.document(fired, solved["frames"], scores, seen["roster"], match["periods"], 30.0, ids={"meta": {"match_key": key}})
        points = doc["point_attribution"].get("robots") or {}
        rows = {}
        for team, t in truth.items():
            rate = np.nan_to_num(fired[team][:, 0]) if team in fired else np.zeros(1)
            given = points.get(team) or {}
            rows[team] = {**t, "est_shots": round(float(rate.sum()), 1), "est_points": round(float(next((given[k] for k in ("points", "total", "attributed_points", "hub_points") if k in given), 0)), 1)}
        last = scores[-1]
        out[key] = {"robots": rows, "final_read": last, "final_true": {s: sum(t["counted"] for t in truth.values() if t["alliance"] == s) for s in ("red", "blue")}, "wall_s": round(time.time() - start, 1), "credit_keys": sorted(next(iter(points.values()), {}))[:12]}
        print(key, json.dumps(out[key]), flush=True)
    a.out.write_text(json.dumps(out, indent=1))
    r = [v for m in out.values() for v in m["robots"].values()]
    shots, est, made, given = (np.array([v[k] for v in r], float) for k in ("shots", "est_shots", "counted", "est_points"))
    print(f"shots per robot: true mean {shots.mean():.0f}, typical error {np.median(abs(est - shots)):.1f}, mean error {abs(est - shots).mean():.1f}, total {est.sum():.0f} against {shots.sum():.0f}")
    print(f"points per robot: true mean {made.mean():.0f}, typical error {np.median(abs(given - made)):.1f}, mean error {abs(given - made).mean():.1f}, total {given.sum():.0f} against {made.sum():.0f}")


if __name__ == "__main__":
    main()
