"""Balls that went in, tenth by tenth, for the packed training matches.

    python -m scripts.onepass.shots_board SITE BOARD.json OFFICIAL.json PACK SIMS OUT.npz

BOARD holds the scores our finished replays read off the picture, OFFICIAL the league's ball counts per part of the match.
The picture says when, the official count says how many. Points for climbing arrive in one jump and are taken out.
"""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from web.field.onepass.shots import flow

PARTS = {"auto": ("auto", 0, 20), "transition": ("teleop", 0, 10), "shift1": ("teleop", 10, 35), "shift2": ("teleop", 35, 60),
         "shift3": ("teleop", 60, 85), "shift4": ("teleop", 85, 110), "endgame": ("teleop", 110, 140), "teleop": ("teleop", 0, 140)}
CLIMBS = (30, 20, 15, 10)


def ladder(frames, values, ratio, first, ticks):
    """[ticks] the alliance's score at every tick, from readings at video frames."""
    out, i0, now = np.zeros(ticks), 0, 0
    for f, v in zip(frames, values, strict=True):
        i = int(np.clip((f / ratio - first) / 3, 0, ticks))
        out[i0:i] = now
        i0, now = i, max(now, v or 0)
    out[i0:] = now
    return out


def balls_only(gain, count):
    """Take climbs out of [ticks] score gains until they agree with the official number of balls."""
    gain = gain.copy()
    while gain.sum() - count > 5:
        over = gain.sum() - count
        size = next((c for c in CLIMBS if c <= over + 4 and gain.max() >= c), None)
        if size is None:
            break
        gain[int(gain.argmax())] -= size
    return gain


def main():
    site, board, official, pack, sims, out = map(Path, sys.argv[1:])
    board, official, store, notes = json.loads(board.read_text()), json.loads(official.read_text()), {}, []
    for file in sorted(pack.glob("2026*.npz")):
        key, event = file.stem, file.stem.split("_")[0]
        if key not in board or key not in official:
            notes.append((key, "no scoreboard or official count"))
            continue
        with zipfile.ZipFile(site / f"{event}.zip") as z:
            meta, tracks = json.loads(z.read(f"{event}/{key}/meta.json")), None
        with np.load(file) as d:
            ticks = d["hub"].shape[1]
            labels = d["hub"]
        first, ev, b = meta["track_frames"][0], meta["events"], board[key]
        teleop = next(p["start_frame"] for p in b["periods"] if p["label"] == "teleop")
        ratio = 2 if teleop / ev["teleop_start"] > 1.5 else 1
        begin = {"auto": (ev["match_start"] - first) / 3, "teleop": (ev["teleop_start"] - first) / 3}
        score = np.stack([ladder(b["frame"], b[s], ratio, first, ticks) for s in ("red", "blue")])
        raw = np.stack([flow(s) for s in score])
        made = np.zeros_like(raw)
        fit = []
        for j, side in enumerate(("red", "blue")):
            for part, count in official[key][side].items():
                base, lo, hi = PARTS[part]
                a, e = (int(np.clip(begin[base] + 10 * v, 0, ticks)) for v in (lo, hi + (4 if part in ("auto", "endgame", "teleop") else 0)))
                gain = balls_only(np.diff(score[j], prepend=0)[a:e], count)
                fit.append((gain.sum(), count))
                if count and gain.sum() > 0:
                    x = flow(np.cumsum(gain), 60)
                    made[j, a:e] += x * count / x.sum()
        fit = np.array(fit)
        store[key + "/raw"], store[key + "/made"] = raw, made.astype(np.float32)
        store[key + "/lost"] = np.array([max(0, c) if s == 0 else 0 for s, c in fit])
        notes.append((key, fit[:, 0].sum(), fit[:, 1].sum(), np.abs(fit[:, 0] - fit[:, 1]).sum(), labels[:3].sum(), labels[3:].sum(), made[0].sum(), made[1].sum()))
    for file in sorted(pack.glob("sim_*.npz")):  # simulated matches log every ball. Read it once a second, like a picture
        with zipfile.ZipFile(next(sims.glob(f"{file.stem}_training_*.zip"))) as z:
            truth = json.loads(z.read(z.namelist()[0].split("/")[0] + "/scoring_truth.json"))
        with np.load(file) as d:
            ticks = d["hub"].shape[1]
        rows = []
        for side in ("red", "blue"):
            score = ladder(*zip(*truth["bar"][f"{side}_fuel"], strict=True), 1, truth["first_source_frame"] + 1, ticks)
            rows.append(flow(score[np.arange(ticks) // 10 * 10]))
        store[file.stem + "/raw"] = np.stack(rows)
    np.savez_compressed(out, **store)
    good = [n for n in notes if len(n) > 2]
    v = np.array([n[1:] for n in good], float)
    print(len(good), "matches,", len(notes) - len(good), "without data", [n for n in notes if len(n) == 2][:6])
    print(f"picture {v[:, 0].sum():.0f} balls, official {v[:, 1].sum():.0f}, differing by {v[:, 2].sum() / v[:, 1].sum():.1%} per part of a match")
    print("worst", sorted(((round(n[3] / max(1, n[2]), 2), n[0]) for n in good), reverse=True)[:8])
    both = np.r_[v[:, 3] / v[:, 5].clip(1), v[:, 4] / v[:, 6].clip(1)]
    print("labelled shots per ball scored, by alliance: 10%/50%/90%", np.percentile(both, [10, 50, 90]).round(2).tolist(), f"below 1: {np.mean(both < 1):.0%}")


if __name__ == "__main__":
    main()
