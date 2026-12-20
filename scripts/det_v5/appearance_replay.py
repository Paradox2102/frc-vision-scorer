"""Experimental whole-match S4 voting for unnamed main-camera tracks.

Run on one trace directory containing input.json, trace.json and meta.json.
Only proposes additional numbers after the delivered assignments are frozen.
Uses no labels from ground truth for enrolment or choosing numbers. No writes.
"""

import argparse
import copy
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import score_ground_truth as gt
from scripts.showcase_accuracy import gt_run_metrics
from web.field.ground_truth import video_fingerprint
from web.field.gt_scoring import replay_from_meta, score_match
from web.field.label_fill import GAP_S, TELEPORT_M_S, TELEPORT_MIN_M, team_or_none
from web.field.track_evidence import slot_label_to_id


def extract(trace, video, *, by_detection=False, main_crop=None):
    """Key by frame, slot and track, or by frame and fused index before assignment."""
    """Join by projected point. Fused track IDs differ from camera IDs."""
    import cv2

    from web.students.s4_embedder import S4RobotEmbedder, robot_crop

    net = S4RobotEmbedder()
    if not net._ensure_model():
        raise RuntimeError("S4 checkpoint unavailable")
    cap = cv2.VideoCapture(str(video))
    fn = -1
    keys, crops, vecs = [], [], []

    def flush():
        if crops:
            vecs.extend(net._impl.embed_crops(crops))
            crops.clear()

    try:
        for f in trace:
            if fn >= f["frame"]:
                raise ValueError("Trace must have increasing frame numbers")
            while fn < f["frame"]:
                if not cap.grab():
                    raise ValueError("Video shorter than trace")
                fn += 1
            main = f.get("propagated", {}).get("main", [])
            kept = [r for r in main if r["stage"] == "kept" and r.get("pos")]
            mapping = (
                {i: i for i in range(len(f["fused"]))}
                if by_detection
                else f["det_to_slot"]
            )
            counts = Counter(mapping.values())
            img = None
            for j, sid in mapping.items():
                obs = f["fused"][int(j)]
                if (
                    counts[sid] != 1
                    or not obs.get("has_main_box")
                    or (not by_detection and obs.get("tid") is None)
                ):
                    continue
                possible = [
                    r
                    for r in kept
                    if np.linalg.norm(np.subtract(r["pos"], obs["pos"])) < 0.001
                ]
                box = obs.get("main_box")
                if box is None:
                    if len(possible) != 1:
                        continue
                    box = possible[0]["box"]
                if img is None:
                    success, img = cap.retrieve()
                    if not success:
                        raise ValueError(f"Failed to decode frame {fn}")
                if main_crop is None:
                    panel = img[: int(img.shape[0] * 0.67)]
                else:
                    x, y, w, h = main_crop
                    panel = img[y : y + h, x : x + w]
                crop = robot_crop(panel, box)
                if crop is None:
                    continue
                crops.append(net._deinterlace_crop(crop).copy())
                keys.append([fn, sid] if by_detection else [fn, sid, obs["tid"]])
                if len(crops) >= 128:
                    flush()
        flush()
    finally:
        cap.release()
    if not keys:
        raise ValueError("No unambiguous main-camera boxes in the trace")
    return {"keys": np.asarray(keys), "vectors": np.asarray(vecs)}


def propose(meta, packed, fps):
    keys = packed["keys"]
    vec = packed["vectors"]
    table = {(f, s): (k, tid) for k, (f, s, tid) in enumerate(keys)}
    anchors = defaultdict(list)
    queries = defaultdict(list)
    for i, f in enumerate(meta["frames"]):
        fn = f["frame_num"]
        slots = Counter(r["slot"] for r in f["robots"])
        used = Counter(
            str(r["team_number"]) for r in f["robots"] if r.get("team_number")
        )
        for j, r in enumerate(f["robots"]):
            s = slot_label_to_id(r["slot"])
            if (fn, s) not in table or r["state"] != "visible" or slots[r["slot"]] != 1:
                continue
            k, _ = table[(fn, s)]
            t = team_or_none(r["team_number"])
            side = r["alliance"]
            if t:
                if r.get("confirmed") and used[t] == 1:
                    anchors[side, t].append(k)
            else:
                queries[side].append((k, i, j, used))
    out = []
    for side, q in queries.items():
        teams = sorted(t for a, t in anchors if a == side and len(anchors[a, t]) >= 5)
        if len(teams) != 3:
            continue
        ids = np.array([v[0] for v in q])
        scores = []
        for t in teams:
            g = np.array(anchors[side, t])
            sim = vec[ids] @ vec[g].T
            # Require independent reference times, excluding +/- one second
            sim[abs(keys[ids, 0, None] - keys[g, 0]) < fps] = -1
            _, idx = np.unique(keys[g, 0] // fps, return_index=True)
            peak = np.maximum.reduceat(sim, idx, axis=1)
            if len(idx) < 3:
                scores.append(np.full(len(q), -1.0))
                continue
            scores.append(np.partition(peak, -3, axis=1)[:, -3:].mean(1))
        for (k, i, j, used), row in zip(q, np.array(scores).T):
            rank = np.argsort(row)
            winner = teams[rank[-1]]
            if used[winner] or min(row) < 0:
                continue
            out.append((i, j, k, winner, row[rank[-1]], row[rank[-1]] - row[rank[-2]]))
    return out


def unstable_slots(frames, fps):
    """Do not assign numbers within a second of a physical discontinuity."""
    last = {}
    jumps = defaultdict(list)
    for frame in frames:
        fn = frame["frame_num"]
        rows = frame["robots"]
        count = Counter(r["slot"] for r in rows)
        for row in rows:
            slot = row["slot"]
            pos = row["field_pos"]
            if count[slot] != 1 or not pos:
                jumps[slot].append(fn)
                last.pop(slot, None)
                continue
            if slot in last:
                prev, xy = last[slot]
                dt = (fn - prev) / fps
                if dt <= GAP_S and math.dist(xy, pos) > max(
                    TELEPORT_MIN_M, TELEPORT_M_S * dt
                ):
                    jumps[slot].append(fn)
            last[slot] = (fn, pos)
    return jumps


def apply_votes(meta, packed, proposals, fps, sim, margin, *, guard=False):
    a = copy.deepcopy(meta)
    keys = packed["keys"]
    valid = [v for v in proposals if v[4] >= sim and v[5] >= margin]
    if guard:
        jumps = unstable_slots(meta["frames"], fps)
        valid = [
            v
            for v in valid
            if not any(
                abs(keys[v[2], 0] - fn) <= fps
                for fn in jumps[meta["frames"][v[0]]["robots"][v[1]]["slot"]]
            )
        ]
    counts = Counter((i, t) for i, j, k, t, *_ in valid)
    groups = defaultdict(list)
    for i, j, k, t, *_ in valid:
        groups[keys[k, 1], keys[k, 2]].append((keys[k, 0], t))
    n = 0
    for i, j, k, t, *_ in valid:
        if counts[i, t] != 1:
            continue
        fn, s, tid = keys[k]
        votes = [name for time, name in groups[s, tid] if abs(fn - time) <= fps * 0.5]
        if len(votes) < 3 or len(set(votes)) != 1:
            continue
        a["frames"][i]["robots"][j]["team_number"] = t
        n += 1
    return a, n


def evaluate(folder, video, gt_dir, packed=None):
    def read(name):
        return json.loads((folder / name).read_bytes())

    record = read("input.json")
    mk = record["match"]
    fp = video_fingerprint(video)
    docs = [d for d in gt.list_gt(mk, gt_dir) if d.get("keyframes")]
    if (
        fp != record["fingerprint"]
        or not docs
        or any(d["video"]["fingerprint"] != fp for d in docs)
    ):
        raise ValueError("Video, job and ground truth must match")
    meta = read("meta.json")
    fps = docs[0]["video"]["fps"]
    if packed is None:
        packed = extract(read("trace.json"), video)
    props = propose(meta, packed, fps)
    for sim, margin, guard in [
        (1.1, 1, False),
        (0.70, 0.15, False),
        (0.60, 0.1, False),
        (0.50, 0.05, False),
        (0.70, 0.15, True),
    ]:
        new, n = apply_votes(meta, packed, props, fps, sim, margin, guard=guard)
        rt = replay_from_meta(new, fingerprint=fp, src_fps=fps)
        res = score_match(docs, rt, match_key=mk, eval_step_s=0.25, details=True)
        r = gt_run_metrics(res)
        den = res["headline"]["n_processed"]
        yield {
            "match": mk,
            "gate": sim,
            "margin": margin,
            "guard": guard,
            "added": n,
            "den": den,
            "right": round(den * r["right_team"]),
            "wrong": round(den * r["wrong_team"]),
            "tracked": round(den * r["tracked"]),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument("--gt-dir", type=Path, default=gt.GT_DIR)
    args = p.parse_args()
    print(json.dumps(list(evaluate(args.folder, args.video, args.gt_dir)), indent=2))


if __name__ == "__main__":
    main()
