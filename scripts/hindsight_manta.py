"""Audit all MantaSim robots at exact update frames, including hidden poses.

For use after the primary visible-only report. Never called by the tracker.
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from math import dist
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.hindsight import digest, file_hash, gt, load, private, save
from web.field.hindsight.capture import load_bundle
from web.field.hindsight.fused import position


def pair(robots, observations, radius):
    distance = np.array(
        [[dist(xy, r["field_pos"]) for r in observations] for xy in robots.values()]
    )
    names = list(robots)
    row, col = linear_sum_assignment(np.where(distance <= radius, distance, 1e6))
    return {int(j): names[i] for i, j in zip(row, col) if distance[i, j] <= radius}


def audit(meta, bundle, solution, truth, radius, event=None):
    if truth["video"]["fps"] != meta["fps"]:
        raise ValueError("wrong simulation")
    frames = truth["frames"]
    lineup = {str(t): a for a in ("red", "blue") for t in truth["match"][a]}
    present = {str(r["team"]) for r in frames[0]["truth"]["robots"]}
    if not present or lineup != meta["roster"] or not present <= lineup.keys():
        raise ValueError("wrong simulation roster")
    absent = lineup.keys() - present
    tracks = solution["arms"]
    by_arm = {k: Counter() for k in tracks}
    errors = defaultdict(list)
    encounter = defaultdict(list)
    cases = defaultdict(list)
    for i, record in enumerate(r for r in bundle["update"] if not r["early"]):
        fn = record["frame"]
        source = frames[fn]
        robots = {str(r["team"]): (r["xM"], r["yM"]) for r in source["truth"]["robots"]}
        if (
            source["frame"] != fn
            or robots.keys() != present
            or len(source["truth"]["robots"]) != len(present)
        ):
            raise ValueError("wrong frame or actual roster")
        owners = {}
        for label, arm in tracks.items():
            frame = arm["frames"][i]
            if frame["frame_num"] != fn:
                raise ValueError("changed time mapping")
            rows = [r for r in frame["robots"] if r["field_pos"]]
            matched = pair(robots, rows, radius)
            counts = by_arm[label]
            counts["samples"] += len(robots)
            counts["matched"] += len(matched)
            counts["extras"] += len(rows) - len(matched)
            for j, owner in matched.items():
                errors[label].append(dist(robots[owner], rows[j]["field_pos"]))
            if event and event["start"] <= fn <= event["end"]:
                for owner in event["teams"]:
                    pred = next((rows[j] for j, t in matched.items() if t == owner), {})
                    encounter[label].append(
                        {
                            "frame": fn,
                            "team": owner,
                            "truth": robots[owner],
                            "path": pred.get("slot"),
                            "obs": pred.get("obs"),
                            "label": pred.get("team_number"),
                            "distance": dist(robots[owner], pred["field_pos"])
                            if pred
                            else None,
                        }
                    )
            for j, r in enumerate(rows):
                team = str(r.get("team_number") or "")
                counts["no_show_labels"] += int(team in absent)
                if j in matched:
                    counts[
                        "correct"
                        if team == matched[j]
                        else "wrong"
                        if team
                        else "unnamed"
                    ] += 1
            owners[label] = {rows[j].get("obs"): team for j, team in matched.items()}
        selected = {r["obs"]: r for r in tracks["free"]["frames"][i]["robots"]}
        for d in record["dets"]:
            oid = d["id"]
            xy = position(meta["summary"], fn, d["pos"])
            error = min(dist(xy, pos) for pos in robots.values())
            case = {
                "frame": fn,
                "obs": oid,
                "xy": xy,
                "distance": error,
                "track": d["track_id"],
                "assigned": oid not in record["unassigned"],
                "tracker_prob": d.get("tracker_prob"),
            }
            if oid in record["unassigned"] and oid in owners["free"]:
                team = owners["free"][oid]
                if selected[oid]["team_number"] == team:
                    cases["recovery"].append(
                        dict(
                            case,
                            team=team,
                            path=selected[oid]["slot"],
                            newly_matched=team not in owners["forward"].values(),
                        )
                    )
            if error > radius and oid not in selected:
                cases["false_rejected"].append(case)
    if event and not encounter:
        raise ValueError("selected event outside processed ranges")
    return {
        "arms": by_arm,
        "cases": cases,
        "encounter": encounter,
        "distance_m": {
            k: {"median": float(np.median(v)), "p95": float(np.percentile(v, 95))}
            for k, v in errors.items()
        },
    }


def verify_truth(truth, docs):
    """Reject another seed, even one with the same teams and frame rate."""
    frames = truth["frames"]
    teams = {str(r["team"]) for r in frames[0]["truth"]["robots"]}
    if teams != {d["team"] for d in docs} or not teams:
        raise ValueError("mismatched ground truth teams")
    for doc in docs:
        if len(frames) != doc["video"]["frame_count"] or not doc["keyframes"]:
            raise ValueError("mismatched ground truth length")
        for k in doc["keyframes"]:
            f = frames[k["frame"]]
            robot = next(
                (r for r in f["truth"]["robots"] if str(r["team"]) == doc["team"]), None
            )
            if (
                robot is None
                or f["frame"] != k["frame"]
                or [round(robot[c], 4) for c in ("xM", "yM")] != k["field_xy"]
            ):
                raise ValueError("mismatched ground truth trajectory")


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True, type=private)
    ap.add_argument("--run", required=True, type=private)
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument(
        "--events", type=Path, help="Selected intervals from hindsight_events"
    )
    ap.add_argument("--gt-dir", type=Path, default=gt.GT_DIR)
    ap.add_argument("--out", required=True, type=private)
    args = ap.parse_args()
    meta, bundle = load_bundle(args.bundle)
    solution = load(args.run / "solution.json")
    report = load(args.run / "report.json")
    docs = gt.list_gt(meta["match"], args.gt_dir)
    if (
        report["solution"] != digest(solution)
        or report["match"] != meta["match"]
        or report["manifest"] != file_hash(args.bundle / "manifest.json")
        or report["truth"] != digest(docs)
        or report["source"] != "simulation"
    ):
        raise ValueError("mismatched result")
    truth = json.loads(args.truth.read_bytes())
    verify_truth(truth, docs)
    event = None
    if args.events:
        selection = json.loads(args.events.read_bytes())
        if (
            selection["seed"] != truth["seed"]
            or selection["fps"] != truth["video"]["fps"]
            or any(
                selection["match"][a] != truth["match"][a]
                for a in ("red", "blue", "qual")
            )
        ):
            raise ValueError("event from another simulation")
        event = selection["events"][0]
    result = {
        str(r): audit(meta, bundle, solution, truth, r, event) for r in (1.0, 0.5)
    }
    save(args.out, {"truth": digest(truth), "event": event, "results": result})
    for radius, stats in result.items():
        print(radius, stats["arms"], {k: len(v) for k, v in stats["cases"].items()})


if __name__ == "__main__":
    main()
