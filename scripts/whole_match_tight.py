"""Detached gap fills bounded by an original number and a distinct tight crop."""

from collections import Counter, defaultdict
from math import dist

import numpy as np

from scripts.whole_match_crops import retryable
from scripts.whole_match_digits import permitted
from scripts.whole_match_projection import reconcile
from web.field.hindsight.participation import MAX_SPEED, POSITION_TOLERANCE, anchors
from web.field.hindsight.weighted import PAIR_WINDOW_S, links
from web.field.hindsight.whole_match import observations


def kind(raw, retry, roster):
    t = raw["team"]
    if t not in roster or raw["color"] != roster[t] or raw["confidence"] < 0.5:
        return None
    if raw["text"] == t and raw["p"] >= 0.95:
        return "original"
    if retry and retryable(raw) and raw["text"] not in roster:
        q = retry["tight"]
        if (
            q["text"] == q["team"] == t
            and q["p"] >= 0.95
            and retry["native"]["text"] not in roster.keys() - {t}
            and retry["native"]["team"] in (None, t)
        ):
            return "tight"
    return None


def recover(base, meta, trace, roster, fps, projected, packet, variants):
    retry = {x["ref"]: x for x in variants}
    stats = Counter()
    grid = [f["frame_num"] for f in base["frames"]]
    clock = np.asarray(grid) / fps
    periods = np.searchsorted(
        [b for _, b in base["summary"]["processing_ranges"]], grid
    )
    nodes = []
    offsets = [0]
    for f, frame, update in zip(grid, meta["frames"], trace, strict=True):
        if frame["frame_num"] != f or update["frame"] != f:
            raise ValueError("Grid mismatch")
        nodes.extend(
            observations(
                frame,
                update,
                meta["summary"]["output_center_push"],
                projected.get(f, []),
            )
        )
        offsets.append(len(nodes))
    ix = np.repeat(np.arange(len(grid)), np.diff(offsets))
    before, after = links(nodes, offsets, clock, periods)
    _, _, blocked = anchors(nodes, offsets, roster)
    by_team = defaultdict(set)
    by_node = defaultdict(set)
    starts = []
    originals = defaultdict(list)
    for j, n in enumerate(nodes):
        i = ix[j]
        for r in n.reads:
            raw = packet["reads"][r["ref"]]
            if raw["frame"] != grid[i]:
                raise ValueError("Off-grid read")
            for t in (raw["text"], raw["team"], r["team"]):
                if t in roster:
                    by_team[i, t].add(j)
                    by_node[j].add(t)
            k = kind(raw, retry.get(r["ref"]), roster)
            if not k:
                continue
            stats[k] += 1
            d = dist(n.xy, r["xy"])
            if (
                not n.source.startswith("fused/")
                or d > POSITION_TOLERANCE
                or any(
                    h != j and dist(nodes[h].xy, r["xy"]) < d + 0.30
                    for h in range(offsets[i], offsets[i + 1])
                )
            ):
                continue
            if k == "original":
                originals[j].append(r)
            else:
                starts.append((j, r))
            stats[k + "_localized"] += 1

    def clear(j, t):
        i = ix[j]
        n = nodes[j]
        return (
            n.source.startswith("fused/")
            and trace[i]["fused"][int(n.source.split("/")[1])]["color"] == roster[t]
            and permitted(base, t, grid[i])
            and i not in blocked[t]
            and not by_node[j] - {t}
            and not by_team[i, t] - {j}
            and all(r["color"] == roster[t] for r in n.reads)
            and all(
                (
                    q["source"] == n.source
                    or dist(q["field_pos"], n.xy) <= POSITION_TOLERANCE
                )
                == (q["team_number"] == t)
                for q in base["frames"][i]["robots"]
            )
        )

    offers = defaultdict(dict)
    for j, r in starts:
        t = packet["reads"][r["ref"]]["team"]
        if not clear(j, t):
            continue
        stats["tight_clear"] += 1
        for edges in (before, after):
            chain = [j]
            h = edges.get(j)
            while h is not None:
                dt = abs(clock[ix[h]] - clock[ix[j]])
                if dt > PAIR_WINDOW_S + 1e-8 or not clear(h, t):
                    break
                chain.append(h)
                support = next(
                    (
                        s
                        for s in originals[h]
                        if s["team"] == t
                        and (r["view"], r.get("epoch")) == (s["view"], s.get("epoch"))
                        and dist(r["xy"], s["xy"])
                        <= POSITION_TOLERANCE + MAX_SPEED * dt
                    ),
                    None,
                )
                if support:
                    stats["supported_pairs"] += 1
                    evidence = {
                        "tight_ref": r["ref"],
                        "original_ref": support["ref"],
                        "tight_frame": grid[ix[j]],
                        "original_frame": grid[ix[h]],
                        "view": r["view"],
                        "span_s": float(dt),
                    }
                    for k in chain:
                        f = grid[ix[k]]
                        if any(
                            q["team_number"] == t
                            for q in base["frames"][ix[k]]["robots"]
                        ):
                            continue
                        group = offers[f, t]
                        if k not in group or group[k]["span_s"] > dt:
                            group[k] = evidence
                    break
                h = edges.get(h)
    proposals = {}
    for (f, t), group in offers.items():
        if len(group) != 1:
            stats["competing"] += 1
            continue
        j, evidence = next(iter(group.items()))
        proposals[f, t] = {
            "team_number": t,
            "alliance": roster[t],
            "field_pos": list(nodes[j].xy),
            "source": nodes[j].source,
            "state": "visible",
            "direct": False,
            "recovery": True,
            "slot": f"tight/{t}/{f}",
            "tight_evidence": evidence,
        }
    result = reconcile(base, proposals, fps)
    result["tight"] = {**stats, **result["projection"]}
    result["projection"] = base["projection"]
    return result
