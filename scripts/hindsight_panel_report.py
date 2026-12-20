"""Combine paired simulations within one condition. Keep repeat spread and pooled counts."""

import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from scripts import hindsight as h
from web.field.hindsight.evaluate import outcome, score


def measures(arm):
    counts = Counter()
    for pair, value in arm["transitions"].items():
        counts[pair.split("->")[1]] += value
    head = arm["headline"]
    if sum(counts.values()) != head["n_processed"] or not counts:
        raise ValueError("unpaired visible denominator")
    return {
        **{
            k + "_s": counts[k] * 0.25 for k in ("right", "wrong", "missing", "unknown")
        },
        "excluded_s": (head["n"] - head["n_processed"]) * 0.25,
        "correct_pct": 100 * counts["right"] / head["n_processed"],
        "coverage": head["coverage"],
        "p90_m": head["err"]["p90"],
        "wrong_robot": head["label_on_wrong_robot"],
        "switches": head["slot_switches"],
        "incorrect_continuations": arm["incorrect_continuations"],
        **{
            key: sum(p.get(key, 0) for p in arm["paths"].values())
            for key in ("breaks", "returns", "same_path_returns")
        },
        "adjacent_switches": sum(p.get("switches", 0) for p in arm["paths"].values()),
    }


def aggregate(reports):
    matches = defaultdict(list)
    for r in reports:
        matches[r["match"]].append(r)
    if len({r["markings"]["group"] for r in reports}) != 1:
        raise ValueError("supply a single evaluation group")
    for repeat in matches.values():
        if len({(r["truth"], r["simulation"]) for r in repeat}) != 1:
            raise ValueError("different simulation or evaluation data in repeats")
    return aggregate_scores(matches, reports[0]["markings"]["group"])


def aggregate_scores(matches, group):
    """Average reruns within a recording before averaging across recordings."""
    first = next(iter(matches.values()))[0]
    scores = {}
    for grid, arms in first["scores"].items():
        scores[grid] = {}
        for key in arms:
            metrics = {}
            worst, episodes, gap = 0, 0, 0
            pooled = Counter()
            spread = []
            for match, repeat in matches.items():
                rows = []
                for r in repeat:
                    arm = r["scores"][grid][key]
                    rows.append(measures(arm))
                    worst = max(worst, arm["longest"])
                    gap = max(gap, arm["gap"])
                    episodes += len(arm["new_wrong"])
                    pooled.update(arm["transitions"])
                pct = [m["correct_pct"] for m in rows]
                spread.append(max(pct) - min(pct))
                metrics[match] = {k: mean(m[k] for m in rows) for k in rows[0]}
            scores[grid][key] = {
                "by_match": metrics,
                "pooled_transitions": pooled,
                "mean": {k: mean(m[k] for m in metrics.values()) for k in rows[0]},
                "max_repeat_spread_pp": max(spread),
                "worst_wrong_s": worst,
                "worst_gap_s": gap,
                "new_episodes": episodes,
            }
    return {
        "group": group,
        "runs": {k: len(v) for k, v in matches.items()},
        "scores": scores,
    }


def by_visibility(report, candidate, gt_dir):
    """Rescore the frozen candidate on an identical grid, then stratify by view."""
    docs = h.gt.list_gt(report["match"], gt_dir)
    if not docs or h.digest(docs) != report["truth"]:
        raise ValueError("different evaluation documents")
    folder = h.private(docs[0]["source"]["sim_dir"])
    if h.file_hash(folder / "truth-1080p30.json") != report["simulation"]:
        raise ValueError("different simulation")
    image = h.load(folder / "image-truth-1080p30.json")
    video = docs[0]["video"]
    packet = {
        "evaluation": docs,
        "fps": video["fps"],
        "fingerprint": video["fingerprint"],
        "roster": {d["team"]: d["alliance"] for d in docs},
    }
    if len(image["frames"]) != video["frame_count"] or sorted(
        map(str, image["teams"])
    ) != sorted(packet["roster"]):
        raise ValueError("incomplete image truth")
    result = {}
    for name, arm in candidate["arms"].items():
        scores = score(packet, report["match"], arm, "full", 1.0)
        if (
            scores["warnings"]
            or scores["headline"] != report["scores"]["full-1.0"][name]["headline"]
        ):
            raise ValueError("different score grid")
        groups = result[name] = defaultdict(Counter)
        for row in scores["robots"]:
            team = row["team"]
            i = image["teams"].index(int(team))
            masks = report["markings"]["masks"]
            for sample in row["samples"]:
                if not sample["processed"] or sample["state"] != "visible":
                    continue
                t = sample["frame"]
                frame = image["frames"][t]
                cams = frame["cams"]
                if (
                    frame["frame"] != t
                    or max(c[i]["visible"] for c in cams.values()) < 0.5
                ):
                    raise ValueError("shifted visibility data")
                k = outcome(team, sample)
                groups["main" if cams["main"][i]["visible"] >= 0.5 else "corner_only"][
                    k
                ] += 1
                if masks:
                    groups[f"{sum(masks[team])}_numbered"][k] += 1
    return result


def combine(folders, gt_dir=None):
    reports, manifests = [], set()
    visibility = {}
    implementation, packets = set(), defaultdict(set)
    for folder in folders:
        r = h.load(folder / "report.json")
        path = folder / "candidate.json"
        if h.file_hash(path) != r["candidate"]:
            raise ValueError("changed candidate")
        candidate = h.load(path)
        if gt_dir is not None:
            visibility[candidate["manifest"]] = by_visibility(r, candidate, gt_dir)
        manifests.add(candidate["manifest"])
        packets[r["match"]].add(candidate["packet"])
        implementation.add(tuple(candidate[k] for k in ("policy", "paths", "study")))
        reports.append(r)
    if (
        len(implementation) != 1
        or any(len(p) != 1 for p in packets.values())
        or len(reports) != len(manifests)
    ):
        raise ValueError(
            "incompatible policies, changed panel reads or duplicate capture"
        )
    return {
        **aggregate(reports),
        "manifests": sorted(manifests),
        "visibility": visibility,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=h.private)
    parser.add_argument(
        "--gt-dir",
        type=Path,
        help="Also stratify by camera coverage and numbered faces",
    )
    parser.add_argument("--out", type=h.private, required=True)
    args = parser.parse_args()
    h.save(args.out, combine(args.runs, args.gt_dir))


if __name__ == "__main__":
    main()
