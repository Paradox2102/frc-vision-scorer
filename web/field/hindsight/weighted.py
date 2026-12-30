"""Recover local measurements from independent reads, before finalizing offline paths."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from math import dist

import numpy as np

from .participation import MAX_SPEED, POSITION_TOLERANCE, anchors

MAX_AGE = 4.0
PAIR_WINDOW_S = 1.2
AGE_PENALTY_PER_S = 0.12
MIN_SCORE = 0.55
MARGIN = 0.18


@dataclass(frozen=True)
class Evidence:
    score: float
    anchor: int
    age: float
    motion_cost: float


def links(nodes, offsets, clock, periods):
    """Adjacent mutual nearest neighbors only. Never jump a missing frame or fork."""
    before, after = {}, {}
    for i in range(1, len(clock)):
        dt = clock[i] - clock[i - 1]
        if dt > 0.20 + 1e-8 or periods[i] != periods[i - 1]:
            continue
        lo, mid, hi = offsets[i - 1 : i + 2]
        limit = 0.20 + MAX_SPEED * dt

        def nearest(j, others, limit=limit):
            distances = sorted((dist(nodes[j].xy, nodes[h].xy), h) for h in others)
            if (
                not distances
                or distances[0][0] > limit
                or (len(distances) > 1 and distances[1][0] - distances[0][0] < 0.30)
            ):
                return None
            return distances[0][1]

        for j in range(lo, mid):
            h = nearest(j, range(mid, hi))
            if h is not None and nearest(h, range(lo, mid)) == j:
                after[j] = h
                before[h] = j
    return before, after


def seeds(points, nodes, clock, periods, conflicts):
    """Only original exact reads may seed. Require local repetition after confirmation."""
    usable = {}
    for left, right in pairwise(points):
        i, j = left.frame, right.frame
        dt = clock[j] - clock[i]
        if (
            periods[i] != periods[j]
            or dt > PAIR_WINDOW_S + 1e-8
            or any(h in conflicts for h in range(i, j + 1))
            or left.read["view"] != right.read["view"]
            or left.read.get("epoch") != right.read.get("epoch")
            or dist(left.xy, right.xy) > POSITION_TOLERANCE + MAX_SPEED * dt
            or dist(nodes[left.node].xy, nodes[right.node].xy)
            > POSITION_TOLERANCE + MAX_SPEED * dt
        ):
            continue
        usable[left.node] = left
        usable[right.node] = right
    return usable


def sweep(
    edges, order, nodes, ix, clock, seeds_by_node, blocked, team, side, appearance
):
    """Carry a reference to a raw read, never a newly inferred identity or score."""
    support = {}
    for j in order:
        i = ix[j]
        if i in blocked:
            continue
        if j in seeds_by_node:
            support[j] = Evidence(1.0, j, 0.0, 0.0)
            continue
        prev = edges.get(j)
        if prev not in support:
            continue
        n = nodes[j]
        if (
            (
                not n.source.startswith("fused/")
                and not any(
                    r["team"] == team and r["confidence"] >= 0.5 for r in n.reads
                )
            )
            or n.color not in (side, "unknown", None)
            or any(r["team"] and r["team"] != team for r in n.reads)
        ):
            continue
        origin = support[prev].anchor
        dt = abs(clock[i] - clock[ix[origin]])
        if dt > MAX_AGE:
            continue
        # Fraction of the allowed travel budget used by this chain.
        step = abs(clock[i] - clock[ix[prev]])
        cost = support[prev].motion_cost + dist(n.xy, nodes[prev].xy) / (
            0.2 + MAX_SPEED * step
        )
        motion = cost / abs(i - ix[origin])
        digit = any(r["team"] == team for r in n.reads)
        score = (
            0.93
            - AGE_PENALTY_PER_S * dt
            - 0.24 * motion
            + 0.36 * appearance[j]
            + 0.12 * digit
            - 0.12 * (n.color != side)
        )
        support[j] = Evidence(float(score), origin, float(dt), cost)
    return support


def recover(result, nodes, offsets, fn, fps, ranges, roster, appearance, audit):
    """Freeze conservative measurements, then compete for empty team/frame cells."""
    votes, _, conflicts = anchors(nodes, offsets, roster)
    clock = fn / fps
    periods = np.searchsorted([b for _, b in ranges], fn)
    ix = np.repeat(np.arange(len(fn)), np.diff(offsets))
    before, after = links(nodes, offsets, clock, periods)
    proposals = defaultdict(list)
    audit["mode"] = "weighted"
    audit["weighted_version"] = 2
    audit["pair_window_s"] = PAIR_WINDOW_S
    audit["age_penalty_per_s"] = AGE_PENALTY_PER_S
    for k, (team, side) in enumerate(roster.items()):
        stats = audit["teams"][team]
        stats["recovered"] = 0
        if stats["state"] != "moving":
            continue
        blocked = conflicts[team].copy()
        for interval in stats["intervals"]:
            if interval["state"] == "stationary":
                blocked.update(
                    range(
                        fn.searchsorted(interval["start"]),
                        fn.searchsorted(interval["end"], side="right"),
                    )
                )
        seed = seeds(votes[team], nodes, clock, periods, blocked)
        stats["local_seed_frames"] = len(seed)
        # A direct vote elsewhere on the image breaks a competing chain.
        locked = {point.frame: point.node for point in votes[team]}
        # Frozen outputs only veto conflicting measurements. They never vote.
        selected = []
        for j, node in enumerate(nodes):
            i = ix[j]
            if locked.get(i, j) != j:
                continue
            if any(
                (row["team_number"] == team)
                != (dist(node.xy, row["field_pos"]) <= POSITION_TOLERANCE)
                for row in result[i]["robots"]
            ):
                continue
            selected.append(j)

        fwd = sweep(
            before,
            selected,
            nodes,
            ix,
            clock,
            seed,
            blocked,
            team,
            side,
            appearance[:, k],
        )
        rev = sweep(
            after,
            reversed(selected),
            nodes,
            ix,
            clock,
            seed,
            blocked,
            team,
            side,
            appearance[:, k],
        )
        for j in fwd.keys() | rev.keys():
            i = ix[j]
            if any(
                r["team_number"] == team
                or dist(r["field_pos"], nodes[j].xy) <= POSITION_TOLERANCE
                for r in result[i]["robots"]
            ):
                continue
            evidence = [d[j] for d in (fwd, rev) if j in d]
            winner = max(evidence, key=lambda e: e.score)
            origins = {e.anchor for e in evidence}
            score = winner.score + 0.2 * (len(origins) > 1)
            if score < MIN_SCORE - MARGIN:
                continue
            proposals[i].append(
                (score, team, j, [seed[x] for x in sorted(origins)], winner.age)
            )
    accepted = {}
    # Local competition cannot displace any conservative assignment.
    for i, options in sorted(proposals.items()):
        for score, team, j, refs, age in options:
            if score < MIN_SCORE or any(
                (other != team or h != j)
                and (s > score - MARGIN or h == j)
                and (
                    other == team
                    or dist(nodes[h].xy, nodes[j].xy) <= POSITION_TOLERANCE
                )
                for s, other, h, _, _ in options
            ):
                continue
            accepted[i, team] = j, score, refs, age
    # A meeting of two chains must not teleport, even if both ends have digits.
    # Check the original proposals symmetrically so iteration order cannot decide.
    last = {}
    for (i, team), (j, score, refs, age) in accepted.items():
        if not reachable(i, team, nodes[j].xy, clock, periods, nodes, result, accepted):
            continue
        stats = audit["teams"][team]
        stats["recovered"] += 1
        previous = last.get(team)
        if previous and previous[0] == i - 1 and before.get(j) == previous[1]:
            slot = previous[2]
        else:
            slot = f"weighted/{team}/{int(fn[i])}"
        last[team] = i, j, slot
        result[i]["robots"].append(
            {
                "slot": slot,
                "alliance": roster[team],
                "field_pos": list(nodes[j].xy),
                "team_number": team,
                "state": "visible",
                "source": nodes[j].source,
                "direct": any(r.node == j for r in refs),
                "evidence": {
                    "score": round(score, 4),
                    "age_s": round(age, 4),
                    "refs": [r.read["ref"] for r in refs],
                    "frames": [int(fn[r.frame]) for r in refs],
                },
            }
        )


def reachable(i, team, xy, clock, periods, nodes, result, accepted):
    for step in (-1, 1):
        h = i + step
        while 0 <= h < len(clock) and periods[h] == periods[i]:
            dt = abs(clock[h] - clock[i])
            if dt > 0.4 + 1e-8:
                break
            candidate = accepted.get((h, team))
            if candidate:
                other = nodes[candidate[0]].xy
            else:
                other = next(
                    (
                        r["field_pos"]
                        for r in result[h]["robots"]
                        if r["team_number"] == team
                    ),
                    None,
                )
            if (
                other is not None
                and dist(xy, other) > POSITION_TOLERANCE + MAX_SPEED * dt
            ):
                return False
            h += step
    return True
