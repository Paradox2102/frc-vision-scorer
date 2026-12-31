"""Blind review of robot-seconds where shot labels and models disagree.

    python -m scripts.onepass.shots_audit build GOLD_DIR SITE OUT REPLAY_ID ...    strips for reviewers, answers kept apart
    python -m scripts.onepass.shots_audit score GOLD_DIR SITE OUT REPLAY_ID ...    scores on the original and reviewed labels

Every second on which the hand labels, our replay and the public export are not unanimous goes in, whoever it favours, mixed
with seconds on which all agree. Reviewers see pictures and the robot's place, never who said what.
"""

import argparse
import gzip
import json
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np

from scripts.onepass.shots_gold import CUT, score, truth


def ours(rid, gold_dir):
    folder = Path("web/replays") / rid
    meta = json.loads((folder / "meta.json").read_text())
    doc = json.load(gzip.open(folder / "floor_fuel.json.gz", "rt"))
    key = doc["meta"]["match_key"]
    gold = json.loads((gold_dir / f"{key}.json").read_text())
    teams, start, y = truth(gold, meta["frames"][0]["frame_num"], meta["frames"][-1]["frame_num"])
    seconds, expected = np.array([f["frame_num"] for f in meta["frames"]]) / gold["fps"], np.zeros(y.shape)
    for j, team in enumerate(teams):
        for t, rate in zip(seconds, doc["shots"]["hub"].get(team, ()), strict=False):
            if 0 <= (k := int(t) - start) < y.shape[1]:
                expected[j, k] += rate
    return key, gold, teams, start, y, expected > CUT, meta


def public(site, key, teams, start, count):
    """The same grid from the public export: any own-hub launch in the second. None when the match was not published."""
    event = key.split("_")[0]
    with zipfile.ZipFile(site / f"{event}.zip") as z:
        if f"{event}/{key}/meta.json" not in z.namelist():
            return None
        meta, data = (json.loads(z.read(f"{event}/{key}/{n}.json")) for n in ("meta", "frames"))
    ix = {n: i for i, n in enumerate(data["launches"]["fields"])}
    team_of = {slot: str(r["team"]) for slot, r in meta["robots"].items()}
    out = np.zeros((len(teams), count), bool)
    for r in data["launches"]["rows"]:
        team, k = team_of.get(r[ix["slot"]]), int(r[ix["launch_frame"]] / meta["fps"]) - start
        if team in teams and r[ix["target"]] == "own_hub" and 0 <= k < count:
            out[teams.index(team), k] = True
    return out


def build(a):
    rng, items = random.Random(2102), []
    for rid in a.replays:
        key, gold, teams, start, y, mine, meta = ours(rid, a.gold)
        his = public(a.site, key, teams, start, y.shape[1])
        sides = [y == 1, mine] + ([his] if his is not None else [])
        votes, full = np.stack(sides).sum(0), len(sides)
        split = [(key, rid, j, k) for j, k in zip(*np.where((votes > 0) & (votes < full) & (y >= 0)), strict=True)]
        yes, no = ([(key, rid, j, k, "control") for j, k in zip(*np.where((votes == v) & (y >= 0)), strict=True)] for v in (full, 0))
        items += split + rng.sample(yes, 15) + rng.sample(no, 15)
        print(key, "disputed", len(split), "| ours yes, labels no", int(((y == 0) & mine).sum()), "| labels yes, ours no", int(((y == 1) & ~mine).sum()),
              "| public export:", "none" if his is None else score(his, y), "" if his is None else f"both models yes, labels no {int(((y == 0) & mine & his).sum())}")
    rng.shuffle(items)
    if a.count:
        return
    a.out.mkdir(parents=True, exist_ok=True)
    cams, metas, caps = {}, {}, {}
    index = []
    for n, item in enumerate(items):
        key, rid, j, k = item[:4]
        if (a.out / f"{n:04d}.jpg").exists() and rid in metas:
            index.append([key, metas[rid][2][j], int(metas[rid][3] + k), len(item) > 4])
            continue
        if rid not in metas:
            metas[rid] = ours(rid, a.gold)
            caps[rid] = cv2.VideoCapture(str(next(p for p in (Path(d) / f"{key}.mp4" for d in ("data/videos", "data/test_footage")) if p.exists())))
            folder = Path("web/replays") / rid
            doc, whole = json.loads((folder / "meta.json").read_text())["summary"], folder / "whole_match.json"
            cams[rid] = cameras(json.loads(whole.read_text()) if whole.exists() else {}, doc, key)
        _, gold, teams, start, _, _, meta = metas[rid]
        strip = picture(caps[rid], gold["fps"], meta, cams[rid], teams[j], start + k)
        cv2.putText(strip, f"#{n}  team {teams[j]}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(strip, f"#{n}  team {teams[j]}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imwrite(str(a.out / f"{n:04d}.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 88])
        index.append([key, teams[j], int(start + k), len(item) > 4])
    (a.out.parent / f"{a.out.name}_key.json").write_text(json.dumps(index))
    print(len(index), "strips")


def cameras(whole, summary, key):
    """The cameras a replay was solved with, from its whole_match.json. Older replays only name the stored calibrations."""
    from web.field.calibration import CameraCalibration

    if "cameras" in whole:
        return {n: CameraCalibration.from_json(c["calibration"]) for n, c in whole["cameras"].items()}
    return views(summary, key)


def views(summary, key):
    """The stored calibrations an older replay names, {view: calibration with its panel}. Use cameras() for any replay."""
    from scripts.hindsight_panel_archive import layout, load_camera

    out = {}
    for view, crop in layout(Path("web/uploads"), key).items():
        version = summary["calibration_version"] if view == "main" else (summary["corner_calibration"].get(view) or {}).get("version_id")
        if version:
            out[view] = load_camera(key.split("_")[0], view, version, crop, uploads=Path("web/uploads"))
    return out


def picture(cap, fps, meta, cams, team, second, size=250, moments=7):
    """One row per camera, seven moments through the second. The robot stands at the small red mark, air above it."""
    times = second + (np.arange(moments) + 0.5) / moments
    spots = []
    for t in times:
        frame = min(meta["frames"], key=lambda f: abs(f["frame_num"] / fps - t))
        row = next((r for r in frame["robots"] if str(r.get("team_number")) == team), None)
        spots.append(row and row["field_pos"])
    images = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
        images.append(cap.read()[1])
    rows = []
    for view, cam in cams.items():
        x0, y0, w, h = cam.crop_region
        tiles = []
        for image, spot in zip(images, spots, strict=True):
            tile = np.zeros((size, size, 3), np.uint8)
            if image is not None and spot is not None:
                (u, v), (_, top) = cam.field_to_image((*spot[:2], 0.1)), cam.field_to_image((*spot[:2], 2.3))
                reach = max(60.0, min(260.0, abs(v - top)))
                if -40 < u < w + 40 and -40 < v < h + 60:
                    k = size / (1.5 * reach)
                    panel = image[y0:y0 + h, x0:x0 + w]
                    tile = cv2.warpAffine(panel, np.float32([[k, 0, size / 2 - u * k], [0, k, size * 0.84 - v * k]]), (size, size), flags=cv2.INTER_CUBIC)
                    cv2.drawMarker(tile, (size // 2, int(size * 0.84)), (0, 0, 255), cv2.MARKER_TRIANGLE_UP, 12, 2)
            tiles.append(tile)
        if any(t.any() for t in tiles):
            rows.append(cv2.hconcat(tiles))
    return cv2.vconcat(rows) if rows else np.zeros((size, size * moments, 3), np.uint8)


def rescore(a):
    """Scores on the hand labels and on the same labels with every disputed second replaced by the blind verdict."""
    index = json.loads((a.out.parent / f"{a.out.name}_key.json").read_text())
    said = {int(n): v["answer"] for f in sorted(a.out.parent.glob(f"{a.out.name}_[a-z].json")) for n, v in json.loads(f.read_text()).items()}
    missing = sorted(set(range(len(index))) - set(said))
    print("answers", len(said), "of", len(index), "missing", missing[:5])
    grids, control = {}, {"yes": [], "no": []}
    for rid in a.replays:
        key, _, teams, start, y, mine, _ = ours(rid, a.gold)
        grids[key] = {"teams": teams, "start": start, "hand": y, "ours": mine, "public": public(a.site, key, teams, start, y.shape[1])}
        for name in ("strict", "borderline out"):
            grids[key][name] = y.copy()
    tally = {}
    for n, (key, team, second, is_control) in enumerate(index):
        g = grids[key]
        j, k = g["teams"].index(team), second - g["start"]
        if is_control:
            control["yes" if g["hand"][j, k] == 1 else "no"].append(said[n])
            continue
        verdict = {"most": 1, "no": 0, "unsure": -1, "some": 0}[said[n]]
        g["strict"][j, k] = verdict
        g["borderline out"][j, k] = -1 if said[n] == "some" else verdict
        side = ("labels yes" if g["hand"][j, k] == 1 else "labels no") + (", ours yes" if g["ours"][j, k] else ", ours no")
        tally.setdefault((key, side), {}).setdefault(said[n], 0)
        tally[key, side][said[n]] += 1
    for kind, answers in control.items():
        print("control seconds, all sources say", kind, {v: answers.count(v) for v in ("most", "some", "no", "unsure")})
    for (key, side), counts in sorted(tally.items()):
        print(key, side, counts)
    for truth_name in ("hand", "strict", "borderline out"):
        for who in ("ours", "public"):
            rows = {k: score(g[who], g[truth_name]) for k, g in grids.items() if g[who] is not None}
            if who == "ours":
                both = [np.concatenate([g[n].ravel() for g in grids.values()]) for n in (who, truth_name)]
                rows["both"] = score(*both)
            print(f"{truth_name:15} {who:7}", {k: (v["f1"], v["precision"], v["recall"]) for k, v in rows.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["build", "score"])
    p.add_argument("gold", type=Path)
    p.add_argument("site", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("replays", nargs="+")
    p.add_argument("--count", action="store_true", help="Only count the disagreements")
    a = p.parse_args()
    (rescore if a.what == "score" else build)(a)


if __name__ == "__main__":
    main()
