"""Add the foul calls to finished one-pass replays: read both scores off the recording, then look for the cause in the stored paths.

    python -m scripts.onepass.foul_calls REPLAY_ID ... [--replays web/replays] [--offline]

Needs no graphics card. New jobs of the scorer do this by themselves.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

import cv2

from web import tba
from web.field.onepass import ball_counter, fouls
from web.field.onepass.job import SCORE_EVERY, Scoreboard, find_scoreboard
from web.score_ocr_filter import ScoreOcrFilter


def gaps(video, frames):
    """Scoreboard.gaps for a recording, at the pictures the engine analysed. None without a ball counter."""
    bars, regions = ball_counter.search(video), find_scoreboard(video)
    if not bars or not regions:
        return None
    cap = cv2.VideoCapture(str(video))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    board = Scoreboard(regions, height, lambda roi: None, {s: ScoreOcrFilter() for s in ("red", "blue")}, cap.get(cv2.CAP_PROP_FPS))
    board.bars, at = bars, 0
    for i in range(0, len(frames), SCORE_EVERY):
        while at < frames[i]["frame_num"] and cap.grab():
            at += 1
        ok, image = cap.read()
        at += 1
        if not ok:
            break
        board.tap(i, frames[i]["frame_num"], image)
    cap.release()
    out = board.gaps()
    board.close()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ids", nargs="+", metavar="REPLAY_ID")
    p.add_argument("--replays", type=Path, default=Path("web/replays"))
    p.add_argument("--offline", action="store_true", help="do not ask The Blue Alliance for the official result")
    a = p.parse_args()
    for rid in a.ids:
        start, folder = time.monotonic(), a.replays / rid
        whole = json.loads((folder / "whole_match.json").read_text())
        s = whole["summary"]
        key, roster = s["match_key"], s["whole_match"]["roster"]
        video = next((v for v in (Path(d) / f"{key}.mp4" for d in ("data/videos", "data/test_footage")) if v.exists()), None)
        if video is None:
            print(f"{rid} {key}: no recording in data/videos or data/test_footage")
            continue
        found = gaps(video.resolve(), whole["frames"])
        if found is None:
            print(f"{rid} {key}: this picture has no ball counter, so fouls cannot be told from balls")
            continue
        truth = None if a.offline else asyncio.run(tba.get_breakdown(key))
        doc = fouls.read(found, whole["frames"], roster, s["periods"], s["source_fps"], truth)
        fouls.save(folder, doc)
        print(f"{rid} {key}: live {doc['live']}, official {doc['official'] and {c: v['points'] for c, v in doc['official'].items()}}, {time.monotonic() - start:.1f} s")
        for c in doc["calls"]:
            why = f"Likely: {c['cause']['why']} ({c['cause']['rule']})" if c["cause"] else "cause not known"
            print(f"  {c['t']:6.1f} s  {c['alliance']:4} fouled, {c['points']:2} points. {why}" + (f". Taken back at {c['withdrawn']}" if c["withdrawn"] else ""))


if __name__ == "__main__":
    main()
