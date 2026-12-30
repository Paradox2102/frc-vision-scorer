"""Independent identity and motion support for detached whole-match paths."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from math import dist

import numpy as np

VERSION = 2
MAX_CONTINUOUS_S = 4.0
MAX_SEPARATION_S = 1.5
MAX_BRIDGE_S = 0.6
MAX_SPEED = 5.0
POSITION_TOLERANCE = 0.45


@dataclass(frozen=True)
class Anchor:
    frame: int  # index into the replay, not the broadcast frame number
    node: int
    read: dict

    @property
    def xy(self):
        return self.read["xy"]


def anchors(nodes, offsets, roster):
    """At most one independent vote per team per frame. Never consume slot labels."""
    votes = {t: [] for t in roster}
    rejected = {t: Counter() for t in roster}
    conflicts = {t: set() for t in roster}
    for i, (a, b) in enumerate(pairwise(offsets)):
        by_team = defaultdict(list)
        for j in range(a, b):
            n = nodes[j]
            for r in n.reads:
                team = r["team"]
                if team not in roster:
                    continue
                if not r["exact"]:
                    rejected[team]["corrected"] += 1
                elif r["confidence"] < 0.5 or r["p"] < 0.8:
                    rejected[team]["weak"] += 1
                else:
                    by_team[team].append(Anchor(i, j, r))
        for team, candidates in by_team.items():
            best = max(
                candidates,
                key=lambda x: (
                    x.read["view"] == "main",
                    x.read["p"],
                    x.read["confidence"],
                ),
            )
            node = nodes[best.node]
            if (
                node.color not in (roster[team], "unknown", None)
                or any(
                    x.node != best.node
                    or x.read["color"] != roster[team]
                    or dist(x.xy, node.xy) > POSITION_TOLERANCE
                    for x in candidates
                )
                or any(r["exact"] and r["team"] != team for r in node.reads)
                or any(
                    dist(x.xy, best.xy) < POSITION_TOLERANCE
                    for other, rows in by_team.items()
                    if other != team
                    for x in rows
                )
            ):
                conflicts[team].add(i)
                rejected[team]["contested_frames"] += 1
            else:
                votes[team].append(best)
    return votes, rejected, conflicts


def classify(run, clock, nodes):
    """Require sustained separation in one camera epoch, never just two endpoints."""
    if len(run) < 4 or clock[run[-1].frame] - clock[run[0].frame] < 0.3 - 1e-8:
        return "unknown", "too_few_independent_reads"
    extent = np.linalg.norm(np.ptp([p.xy for p in run], axis=0))
    if (
        extent <= 0.45
        and clock[run[-1].frame] - clock[run[0].frame] >= 1 - 1e-8
        and np.linalg.norm(np.ptp([nodes[p.node].xy for p in run], axis=0)) <= 0.45
    ):
        return "stationary", "compact_observations"
    if extent < 0.8 - 1e-8:
        return "unknown", "ambiguous_motion"
    views = defaultdict(list)
    for point in run:
        views[point.read["view"], point.read.get("epoch")].append(point)
    for points in views.values():
        # Compare two disjoint pairs. A single bad box cannot establish motion.
        for j in range(3, len(points)):
            later = points[j - 1 : j + 1]
            for k in range(1, j - 1):
                earlier = points[k - 1 : k + 1]
                if all(dist(x.xy, y.xy) >= 0.8 - 1e-8 for x in earlier for y in later):
                    return "moving", "sustained_displacement"
    return "unknown", "ambiguous_motion"


def compatible(node, team, side):
    return (
        node.color in (side, "unknown", None)
        and not any(r["team"] and r["team"] != team for r in node.reads)
        and (not node.team or node.team == team)
    )


def continuous_chain(left, right, team, side, nodes, offsets, clock):
    """Walk fused measurements in both directions. Every step must be unique."""

    def follow(start, stop, step):
        path = [start.node]
        for i in range(start.frame + step, stop.frame + step, step):
            dt = abs(clock[i] - clock[i - step])
            if dt > 0.2 + 1e-8:
                return []
            previous = nodes[path[-1]]
            nearby = [
                j
                for j in range(offsets[i], offsets[i + 1])
                if dist(nodes[j].xy, previous.xy) <= 0.25 + MAX_SPEED * dt
            ]
            if len(nearby) != 1:
                return []
            j = nearby[0]
            if i != stop.frame and (
                not nodes[j].source.startswith("fused/")
                or not compatible(nodes[j], team, side)
            ):
                return []
            path.append(j)
        return path

    forward = follow(left, right, 1)
    if forward and forward == follow(right, left, -1)[::-1]:
        return forward[1:-1]
    return []


def split_runs(points, clock, periods, conflicts, chains):
    run = []
    for point in points:
        if run:
            last = run[-1]
            a, b = last.frame, point.frame
            dt = clock[b] - clock[a]
            if (
                periods[a] != periods[b]
                or (
                    point.read["view"] == last.read["view"]
                    and point.read.get("epoch") != last.read.get("epoch")
                )
                or (dt > MAX_SEPARATION_S and a not in chains)
                or dist(last.xy, point.xy) > POSITION_TOLERANCE + MAX_SPEED * dt
                or any(i in conflicts for i in range(a + 1, b))
            ):
                yield run
                run = []
        run.append(point)
    if run:
        yield run


def assess(nodes, offsets, fn, fps, ranges, roster):
    """Return eligible node/team pairs, local support intervals and an audit trail."""
    votes, rejected, conflicts = anchors(nodes, offsets, roster)
    clock = fn / fps
    periods = np.searchsorted([b for _, b in ranges], fn)
    eligible = np.zeros((len(nodes), len(roster)), dtype=bool)
    direct = np.zeros_like(eligible)
    segments = np.full((len(fn), len(roster)), -1, dtype=int)
    report = {}
    for k, (team, side) in enumerate(roster.items()):
        intervals = []
        reasons = rejected[team]
        chains = {}
        for left, right in pairwise(votes[team]):
            dt = clock[right.frame] - clock[left.frame]
            if MAX_BRIDGE_S < dt <= MAX_CONTINUOUS_S:
                chain = continuous_chain(left, right, team, side, nodes, offsets, clock)
                if chain:
                    chains[left.frame] = chain
        for run in split_runs(votes[team], clock, periods, conflicts[team], chains):
            state, reason = classify(run, clock, nodes)
            if state == "unknown":
                reasons[reason] += len(run)
                continue
            segment = len(intervals)
            intervals.append(
                {
                    "state": state,
                    "reason": reason,
                    "start": int(fn[run[0].frame]),
                    "end": int(fn[run[-1].frame]),
                    "refs": [p.read["ref"] for p in run],
                    "anchor_frames": [int(fn[p.frame]) for p in run],
                    "extent_m": float(
                        np.linalg.norm(np.ptp([p.xy for p in run], axis=0))
                    ),
                }
            )
            for point in run:
                eligible[point.node, k] = direct[point.node, k] = True
                segments[point.frame, k] = segment
            if state == "stationary":
                continue  # never turn a nearby passing detection into a moving path
            for left, right in pairwise(run):
                a, b = left.frame, right.frame
                dt = clock[b] - clock[a]
                if dt > MAX_BRIDGE_S + 1e-8:
                    if a in chains:
                        eligible[chains[a], k] = True
                        segments[a + 1 : b, k] = segment
                    continue
                for i in range(a + 1, b):
                    f = (clock[i] - clock[a]) / dt
                    expected = (1 - f) * np.asarray(left.xy) + f * np.asarray(right.xy)
                    near = [
                        j
                        for j in range(offsets[i], offsets[i + 1])
                        if dist(nodes[j].xy, expected) <= POSITION_TOLERANCE
                    ]
                    if len(near) > 1:
                        continue
                    if near:
                        n = nodes[near[0]]
                        if not compatible(n, team, side):
                            continue
                        eligible[near[0], k] = True
                    segments[i, k] = segment
        states = Counter(r["state"] for r in intervals)
        state = (
            "moving" if states["moving"] else "stationary" if intervals else "unknown"
        )
        report[team] = {
            "state": state,
            "reason": (
                "no_independent_reads"
                if not votes[team]
                else "insufficient_motion_evidence"
                if not intervals
                else "supported_intervals"
            ),
            "anchor_frames": len(votes[team]),
            "rejected": dict(reasons),
            "intervals": intervals,
        }
    # If two paths depend on the same anonymous detection, neither may claim it.
    for j in np.flatnonzero(eligible.sum(axis=1) > 1):
        i = offsets.searchsorted(j, side="right") - 1
        segments[i, eligible[j] & ~direct[j]] = -1
        eligible[j] = direct[j]
    return eligible, direct, segments, {"version": VERSION, "teams": report}
