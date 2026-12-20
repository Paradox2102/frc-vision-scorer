"""Post-solve, paired B diagnostics. Team identity never participates in distance pairing."""

import itertools
from bisect import bisect_left
from collections import Counter, defaultdict
from math import dist

from .evaluate import outcome, score
from .fused import measured, position


def streaks(samples, team, fps):
    last = None
    n = Counter()
    runs = Counter()
    gap = False
    previous_path = None
    for s in samples:
        if s["state"] != "visible" or not s["processed"]:
            last = None
            gap = True
            runs.clear()
            continue
        if last and (s["rf"] - last["rf"]) / fps > 0.4:
            last = None
            runs.clear()
            gap = True
        if last and last["slot"]:
            if not s["slot"]:
                n["breaks"] += 1
            elif s["slot"] != last["slot"]:
                n["switches"] += 1
        if s["slot"]:
            if gap and previous_path is not None:
                n["returns"] += 1
                if previous_path == s["slot"]:
                    n["same_path_returns"] += 1
            previous_path = s["slot"]
            gap = False
        for state in ("wrong", "missing"):
            runs[state] = runs[state] + 1 if outcome(team, s) == state else 0
            key = f"longest_{state}_s"
            n[key] = max(n[key], runs[state] * 0.25)
        last = s
    return n


def nearest(frames, t):
    i = bisect_left(frames, t)
    return min(frames[max(0, i - 1) : i + 1], key=lambda x: abs(x - t))


def diagnose(rec, xy, summary, radius, assigned):
    """Nearest-update upper bounds. A missing projected point cannot distinguish
    a missed mask from a bad projection without additional image evidence."""

    def near(stage):
        return [
            d["id"]
            for d in rec[stage]
            if dist(xy, position(summary, rec["frame"], d["pos"])) <= radius
        ]

    raw, fused, merged = map(near, ("raw", "fusion", "dets"))
    if merged:
        if not assigned.intersection(merged):
            return "rejected", merged
        return "assigned_near_unmatched", merged
    if fused:
        return "id_merge", fused
    if raw:
        return "fusion", raw
    if not rec["raw"]:
        return "no_camera_observation", []
    return "unknown_detection_or_projection", []


def comparison(meta, bundle, arms, docs, period, radius):
    packet = {
        "evaluation": docs,
        "fps": meta["fps"],
        "fingerprint": meta["fingerprint"],
        "roster": meta["roster"],
    }
    scores = {
        k: score(packet, meta["match"], v, period, radius) for k, v in arms.items()
    }
    base = scores["delivered"]

    def keys(s):
        return [
            (r["team"], q["frame"], q["rf"], q["state"], q["processed"])
            for r in s["robots"]
            for q in r["samples"]
        ]

    expected = keys(base)
    if not expected or any(
        keys(s) != expected or s["warnings"] for s in scores.values()
    ):
        raise ValueError("unpaired samples or alignment warning")
    updates = {r["frame"]: r for r in bundle["update"] if not r["early"]}
    frames = sorted(updates)
    rows = {
        k: {(f["frame_num"], r["slot"]): r for f in v["frames"] for r in f["robots"]}
        for k, v in arms.items()
    }
    xy = {
        (str(doc["team"]), int(k["frame"])): k["field_xy"]
        for doc in docs
        for k in doc["keyframes"]
        if k.get("field_xy")
    }
    transitions = defaultdict(Counter)
    totals = defaultdict(Counter)
    teams = defaultdict(dict)
    nearby = defaultdict(set)
    for (t, _), row in rows["free"].items():
        nearby[t].add(row["obs"])
    episodes = []
    failures = defaultdict(Counter)
    cases = []
    for label, res in scores.items():
        for robot in res["robots"]:
            team = robot["team"]
            path = streaks(robot["samples"], team, meta["fps"])
            for k, n in path.items():
                if k.startswith("longest"):
                    totals[label][k] = max(totals[label][k], n)
                else:
                    totals[label][k] += n
            teams[team][label] = {
                "visible": robot["visible"],
                "estimated": robot["estimated"],
                "path": path,
            }
        assignments = defaultdict(list)
        for robot in res["robots"]:
            for sample in robot["samples"]:
                if (
                    sample["state"] == "visible"
                    and sample["processed"]
                    and sample["slot"]
                ):
                    assignments[sample["slot"]].append((sample["rf"], robot["team"]))
        # A path that moves from one annotated robot to another between
        # successive near-time matches, independent of its predicted name.
        for entries in assignments.values():
            entries.sort()
            totals[label]["incorrect_continuations"] += sum(
                t1 != t2 and 0 < (f2 - f1) / meta["fps"] <= 0.4
                for (f1, t1), (f2, t2) in itertools.pairwise(entries)
            )
    for index, robot in enumerate(base["robots"]):
        team = robot["team"]
        run = []
        for j, q in enumerate(robot["samples"]):
            if not q["processed"] or q["state"] != "visible":
                run = []
                continue
            samples = {k: s["robots"][index]["samples"][j] for k, s in scores.items()}
            states = {k: outcome(team, s) for k, s in samples.items()}
            for k, v in states.items():
                transitions[k][states["delivered"] + "->" + v] += 1
            if states["free"] == "wrong" and states["delivered"] != "wrong":
                if run and (q["rf"] - run[-1]) / meta["fps"] > 0.4:
                    run = []
                run.append(q["rf"])
                if len(run) == 8:
                    episodes.append({"team": team, "start": run[0]})
            else:
                run = []
            fn = nearest(frames, q["rf"])
            rec = updates[fn]
            ids = {
                k: rows[k].get((fn, s["slot"]), {}).get("obs")
                for k, s in samples.items()
            }
            if (
                all(v == "right" for v in states.values())
                and ids["free"] not in rec["unassigned"]
            ):
                continue
            point = xy[team, q["frame"]]
            reasons = {}
            for k, v in states.items():
                if v == "right":
                    continue
                if v == "missing":
                    selected = {
                        r["id"]
                        for i, r in enumerate(rec["dets"])
                        if i in measured(rec)
                    }
                    if k == "free":
                        selected = nearby[fn]
                    reason, candidates = diagnose(
                        rec, point, meta["summary"], radius, selected
                    )
                else:
                    reason, candidates = (
                        ("wrong_name" if v == "wrong" else "absent_name"),
                        [],
                    )
                reasons[k] = (reason, candidates)
                failures[k][reason] += 1
            cases.append(
                {
                    "team": team,
                    "frame": q["frame"],
                    "nearest": fn,
                    "xy": point,
                    "states": states,
                    "reasons": reasons,
                    "ids": ids,
                    "distances": {k: s["dist"] for k, s in samples.items()},
                    "recovered": bool(
                        ids["free"] in rec["unassigned"] and states["free"] == "right"
                    ),
                }
            )
    return {
        "headlines": {k: s["headline"] for k, s in scores.items()},
        "transitions": transitions,
        "teams": teams,
        "paths": totals,
        "new_wrong": episodes,
        "failures": failures,
        "cases": cases,
    }


def evaluate(meta, bundle, arms, docs):
    return {
        f"{period}-{radius}": comparison(meta, bundle, arms, docs, period, radius)
        for period in ("full", "auto")
        for radius in (1.0, 0.5)
    }


def paired_transitions(base, candidate, fps):
    """Count newly wrong streaks independently for each arm on the paired grid."""
    result = Counter()
    teams = {}
    episodes = []
    if candidate["warnings"] or base["warnings"]:
        raise ValueError("alignment warning")
    for a, b in zip(base["robots"], candidate["robots"], strict=True):
        team = a["team"]
        if team != b["team"]:
            raise ValueError("unpaired team")
        counts = teams[team] = Counter()
        run = []
        for before, after in zip(a["samples"], b["samples"], strict=True):
            if any(before[k] != after[k] for k in ("frame", "rf", "state", "processed")):
                raise ValueError("unpaired grid")
            if before["state"] != "visible" or not before["processed"]:
                run = []
                continue
            x, y = outcome(team, before), outcome(team, after)
            counts[x+"->"+y] += 1
            if x != "wrong" and y == "wrong":
                if run and (after["rf"] - run[-1])/fps > .4:
                    run = []
                run.append(after["rf"])
                if len(run) == 8:
                    episodes.append([team, run[0]])
            else:
                run = []
        result.update(counts)
    return dict(transitions=result, by_team=teams, new_wrong=episodes)
