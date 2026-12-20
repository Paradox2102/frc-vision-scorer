"""Score detached bumper observations and matched hindsight ablations on MantaSim."""

import argparse
import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from itertools import pairwise
from pathlib import Path
from time import monotonic

from scripts import hindsight as h
from scripts.hindsight_fused import validate
from scripts.hindsight_manta import pair, verify_truth
from scripts.hindsight_weave import markings
from web.field.calibration import CameraCalibration
from web.field.hindsight import capture, fused_score, panel_paths, panels
from web.field.hindsight.evaluate import outcome, score

LABELS = panels.Policy(infer_last=True, suppress=True)
POINTS = replace(LABELS, recover=True)
FULL = replace(POINTS, bridge=True)
ARMS = {
    "known": panels.Policy(known_only=True),
    "main": panels.Policy(main_only=True),
    "direct": panels.Policy(spread=False),
    "spread": panels.Policy(),
    "third": panels.Policy(infer_last=True),
    "labels": LABELS,
    "past": replace(POINTS, past_only=True),
    "points": POINTS,
    "no_third": replace(FULL, infer_last=False),
    "full": FULL,
}


def cameras(folder, match):
    event = match.split("_")[0]
    out = {}
    for view in ("main", "corner_left", "corner_right"):
        files = list(folder.glob(f"calibration_{event}_{view}__*.json"))
        if len(files) != 1:
            raise ValueError("supply exactly one calibration per camera")
        out[view] = CameraCalibration.from_json(
            json.loads(files[0].read_bytes())["calibration"]
        )
    return out


def check(meta):
    summary = meta["summary"]
    windows = summary.get("window_labels") or {}
    timing = summary.get("timings") or {}
    if (
        not meta["complete"]
        or Counter(meta["roster"].values()) != {"red": 3, "blue": 3}
        or summary.get("reader_failed")
        or not windows.get("windows")
        or windows.get("request_errors")
        or windows.get("deadline_partial")
        or (windows.get("student") or {}).get("fallback")
        or summary.get("tracking_backend_used") != "sam3"
        or meta["config"].get("tracking_backend") != "sam3"
        or not summary.get("calibration_version")
        or summary.get("timer_gate_fallback")
        or not meta["reader"].get("s1")
        or timing.get("jev.errors")
        or timing.get("jev.quota_errors")
        or not (timing.get("sam3_tracking") or timing.get("sam_views_wall"))
    ):
        raise ValueError("degraded capture")


def solve(meta, bundle, projected):
    delivered = bundle["delivered"][0]
    arms = {"delivered": {"frames": delivered, "summary": meta["summary"]}}
    decisions, seconds = {}, {}
    for name, policy in ARMS.items():
        start = monotonic()
        arms[name], decisions[name] = panels.reconstruct(
            meta, bundle, projected, policy
        )
        seconds[name] = monotonic() - start
    start = monotonic()
    arms["wall"], decisions["wall"] = panel_paths.replace_boundary(
        meta, bundle["update"], arms["full"], projected
    )
    seconds["wall"] = monotonic() - start
    start = monotonic()
    arms["joined"], decisions["joined"] = panel_paths.link(
        meta, bundle["update"], arms["wall"]
    )
    seconds["joined"] = monotonic() - start
    start = monotonic()
    arms["motion"], decisions["motion"] = panel_paths.motion(
        meta, bundle["update"], arms["full"]
    )
    seconds["motion"] = monotonic() - start
    # Exploratory combination, chosen after the individual arms were scored.
    start = monotonic()
    arms["combined"], decisions["combined"] = panel_paths.motion(
        meta, bundle["update"], arms["wall"]
    )
    seconds["combined"] = monotonic() - start
    return {"arms": arms, "decisions": decisions}, seconds


def exact(arm, docs):
    """Include hidden competitors before assigning distances. Count extras only here."""
    counts = Counter()
    added = defaultdict(Counter)
    for frame in arm["frames"]:
        t = frame["frame_num"]
        poses = {doc["team"]: doc["keyframes"][t]["field_xy"] for doc in docs}
        visible = {d["team"] for d in docs if d["keyframes"][t]["state"] == "visible"}
        rows = [r for r in frame["robots"] if r.get("field_pos")]
        assigned = pair(poses, rows, 1.0)
        counts.update(
            samples=len(poses), matched=len(assigned), extras=len(rows) - len(assigned)
        )
        for j, r in enumerate(rows):
            if not r["slot"].startswith("panel/"):
                continue
            owner = assigned.get(j)
            key = "estimate" if r["estimated"] else "measured"
            group = added[key]
            if not owner:
                group["extra"] += 1
            else:
                prefix = "visible" if owner in visible else "hidden"
                group[
                    prefix + ("_right" if owner == r.get("team_number") else "_wrong")
                ] += 1
    return {"totals": counts, "added": added}


def compare(base, trial, fps):
    paired = fused_score.paired_transitions(base, trial, fps)
    paths = {}
    assigned = defaultdict(list)
    changes = []
    for a, b in zip(base["robots"], trial["robots"], strict=True):
        team = b["team"]
        paths[team] = fused_score.streaks(b["samples"], team, fps)
        for s, q in zip(a["samples"], b["samples"], strict=True):
            if q["state"] != "visible" or not q["processed"]:
                continue
            if q["slot"]:
                assigned[q["slot"]].append((q["rf"], team))
            old, new = outcome(team, s), outcome(team, q)
            if old != new:
                changes.append(
                    [
                        team,
                        q["rf"],
                        old,
                        new,
                        s["slot"],
                        q["slot"],
                        s["team"],
                        q["team"],
                    ]
                )
    incorrect = sum(
        a != b and 0 < (v - u) / fps <= 0.4
        for times in assigned.values()
        for (u, a), (v, b) in pairwise(sorted(times))
    )
    if (
        not paired["transitions"]
        or sum(paired["transitions"].values()) != trial["headline"]["n_processed"]
    ):
        raise ValueError("incomplete visible grid")
    return {
        **paired,
        "headline": trial["headline"],
        "estimated": trial["aggregate"]["estimated"],
        "longest": max(p["longest_wrong_s"] for p in paths.values()),
        "gap": max(p["longest_missing_s"] for p in paths.values()),
        "paths": paths,
        "incorrect_continuations": incorrect,
        "changes": changes,
    }


def run(args):
    dest = h.private(args.out)
    dest.mkdir(parents=True)
    meta, bundle = capture.load_bundle(args.bundle)
    check(meta)
    fidelity = capture.verify(meta, bundle)
    packet = h.load(args.packet)
    projected = panels.projection(
        meta, bundle, packet, cameras(args.layout_dir, meta["match"])
    )
    result, seconds = solve(meta, bundle, projected)
    if h.digest(result) != h.digest(solve(meta, bundle, projected)[0]):
        raise ValueError("nonrepeatable reconstruction")
    candidate = dest / "candidate.json"
    h.save(
        candidate,
        {
            "version": 1,
            "manifest": h.file_hash(args.bundle / "manifest.json"),
            "policy": h.file_hash(Path(panels.__file__)),
            "paths": h.file_hash(Path(panel_paths.__file__)),
            "study": h.file_hash(Path(__file__)),
            "packet": h.digest(packet),
            "settings": {k: asdict(v) for k, v in ARMS.items()},
            **result,
        },
    )
    # No simulation data, annotations or face masks enter the solver.
    saved = h.file_hash(candidate)
    arms = result["arms"]
    docs = h.gt.list_gt(meta["match"], args.gt_dir)
    if validate(meta, arms["delivered"]["frames"], docs) != "simulation":
        raise ValueError("expected MantaSim truth")
    truth = json.loads(args.simulation.read_bytes())
    verify_truth(truth, docs)
    audit = markings(truth, stress=args.stress)
    if truth["video"]["fps"] != meta["fps"] or len(truth["frames"]) != packet["frames"]:
        raise ValueError("input clocks differ")
    evaluation = {
        "evaluation": docs,
        "fps": meta["fps"],
        "fingerprint": meta["fingerprint"],
        "roster": meta["roster"],
    }
    report = {
        "match": meta["match"],
        "candidate": saved,
        "truth": h.digest(docs),
        "simulation": h.file_hash(args.simulation),
        "markings": audit,
        "fidelity": fidelity,
        "seconds": seconds,
        "reasons": {
            k: Counter(d.get("reason", "handoff") for d in rows)
            for k, rows in result["decisions"].items()
        },
        "exact": {
            name: exact(arms[name], docs)
            for name in ("delivered", "points", "full", "wall")
        },
        "scores": {},
    }
    for period in ("full", "auto"):
        for radius in (1.0, 0.5):
            group = report["scores"][f"{period}-{radius}"] = {}
            baseline = score(
                evaluation, meta["match"], arms["delivered"], period, radius
            )
            for name, arm in arms.items():
                current = (
                    baseline
                    if name == "delivered"
                    else score(evaluation, meta["match"], arm, period, radius)
                )
                group[name] = compare(baseline, current, meta["fps"])
    h.save(dest / "report.json", report)
    print(meta["match"], audit["group"], fidelity, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("bundle", "packet", "out"):
        parser.add_argument("--" + k, required=True, type=h.private)
    for k in ("layout-dir", "gt-dir", "simulation"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument(
        "--stress",
        action="store_true",
        help="Segregate older, unverified or nonconforming renders",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
