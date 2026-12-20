"""Post-solve diagnostics only. Never imported by graph construction or optimization."""

import itertools
from bisect import bisect_left
from collections import Counter, defaultdict

from web.field.gt_scoring import replay_from_meta, score_match


def score(packet, match, meta, period, radius):
    rt = replay_from_meta(meta, fingerprint=packet["fingerprint"], src_fps=packet["fps"])
    return score_match(
        packet["evaluation"],
        rt,
        match_radius_m=radius,
        period=period,
        eval_step_s=0.25,
        force=False,
        details=True,
        roster=packet["roster"],
        match_key=match,
    )


def signature(result):
    return [
        (robot["team"], s["frame"], s["rf"], s["state"], s["processed"], s["slot"], s["dist"])
        for robot in result["robots"]
        for s in robot["samples"]
    ]


def outcome(team, sample):
    if not sample["processed"]:
        return "excluded"
    if sample["slot"] is None:
        return "missing"
    if not sample["team"]:
        return "unknown"
    return "right" if sample["team"] == team else "wrong"


def assigned_rows(meta, frozen):
    # Match replay_from_meta's ordinalization and pipeline_at's nearest
    # side convention. Never look up a saved slot without source time.
    parts = {tuple(key): f["id"] for f in frozen["fragments"] for key in f["rows"]}
    lookup, frames = {}, []
    for frame in meta["frames"]:
        t = frame["frame_num"]
        frames.append(t)
        seen = Counter()
        for j, r in enumerate(frame["robots"]):
            if r.get("field_pos") is None:
                continue
            slot = r["slot"]
            seen[slot] += 1
            label = slot if seen[slot] == 1 else f"{slot}#{seen[slot]}"
            lookup[t, label] = parts[t, j]

    def nearest(s):
        k = bisect_left(frames, s["rf"])
        for t in sorted(frames[max(0, k - 1) : k + 1], key=lambda t: abs(t - s["rf"])):
            if (t, s["slot"]) in lookup:
                return lookup[t, s["slot"]]
        raise ValueError("no assigned row")

    return nearest


def paths(base, packet, frozen, solution):
    """Reachability at adjacent visible matches, including intervening unsampled fragments."""
    nearest = assigned_rows(packet["meta"], frozen)
    children = defaultdict(set)
    for edge in frozen["links"]:
        children[edge["left"]].add(edge["right"])
    owners = {
        seg["fragment"]: pid for pid, path in solution["paths"].items() for seg in path["intervals"]
    }
    counts = Counter()
    occupied = defaultdict(list)
    for robot in base["robots"]:
        last = None
        for s in robot["samples"]:
            if s["state"] != "visible" or s["slot"] is None:
                continue
            j = nearest(s)
            if j in owners:
                occupied[owners[j]].append((s["rf"], robot["team"]))
            if last is not None:
                old, i = last
                same = j in owners and owners.get(i) == owners[j]
                if (s["rf"] - old["rf"]) / packet["fps"] > 0.4:
                    counts["after_gap_same" if same else "after_gap_break"] += 1
                else:
                    if not same:
                        counts["breaks"] += 1
                    if old["slot"] != s["slot"]:
                        counts["slot_changes"] += 1
                    if i != j:
                        counts["transitions"] += 1
                        reached, stack = {i}, [i]
                        while stack:
                            for k in children[stack.pop()]:
                                if k <= j and k not in reached:
                                    reached.add(k)
                                    stack.append(k)
                        if j not in reached:
                            counts["pruned"] += 1
                        elif same:
                            counts["retained"] += 1
                        else:
                            counts["available_lost"] += 1
            last = s, j
    for track in occupied.values():
        pairs = sorted(track)
        counts["changed_gt"] += sum(
            t != u and (b - a) / packet["fps"] <= 0.4 for (a, t), (b, u) in itertools.pairwise(pairs)
        )
    return dict(counts)


def paired(results, packet, frozen):
    base = results["baseline"]
    for arm in results.values():
        if (
            signature(base) != signature(arm)
            or base["headline"]["coverage"] != arm["headline"]["coverage"]
        ):
            raise ValueError("unpaired samples, times or geometry")
    nearest = assigned_rows(packet["meta"], frozen)
    changes, runs, teams = Counter(), [], {}
    for robots in zip(*(res["robots"] for res in results.values()), strict=True):
        team = robots[0]["team"]
        teams[team] = {}
        for label, robot in zip(results, robots):
            visible = robot["visible"]
            teams[team][label] = {
                "visible": visible,
                "estimated": robot["estimated"],
                "identity": robot["identity"],
                "longest_wrong_s": 0.0,
            }
        last = None
        current, streak = None, Counter()
        for samples in zip(*(robot["samples"] for robot in robots), strict=True):
            s = samples[0]
            if s["state"] != "visible":
                continue
            states = [outcome(team, a) for a in samples]
            key = "/".join(states)
            changes[key] += 1
            gap = last is None or (s["rf"] - last) / packet["fps"] > 0.4
            if gap:
                streak.clear()
            for label, state in zip(results, states):
                streak[label] = streak[label] + 1 if state == "wrong" else 0
                row = teams[team][label]
                row["longest_wrong_s"] = max(row["longest_wrong_s"], streak[label] * 0.25)
            if gap or current is None or current["states"] != states:
                current = {
                    "team": team,
                    "states": states,
                    "start": s["rf"],
                    "samples": 0,
                    "fragments": [],
                }
                runs.append(current)
            current["end"] = last = s["rf"]
            current["samples"] += 1
            if s["slot"] is not None:
                part = nearest(s)
                if part not in current["fragments"]:
                    current["fragments"].append(part)
    pooled = {}
    for label, res in results.items():
        rows = [t[label] for t in teams.values()]
        counts = {
            k: sum(r["visible"][k] for r in rows)
            for k in ("n_correct", "n_wrong", "n_unlabeled", "n_matched", "n_processed")
        }
        counts["n_missing"] = counts["n_processed"] - counts["n_matched"]
        pooled[label] = {
            "visible": res["headline"],
            "estimated": res["aggregate"]["estimated"],
            "identity": res["identity"],
            "counts": counts,
            "longest_wrong_s": max(r["longest_wrong_s"] for r in rows),
        }
    transitions = Counter()
    for key, n in changes.items():
        a, _, c = key.split("/")
        transitions[a + "->" + c] += n
    return {
        "pooled": pooled,
        "teams": teams,
        "transitions": dict(transitions),
        "outcomes": dict(changes),
        "intervals": [r for r in runs if len(set(r["states"])) > 1],
    }
