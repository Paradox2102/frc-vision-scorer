"""Exact path cover with names. Compact form eliminates births and deaths algebraically."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import isfinite
from time import monotonic

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .evidence import Config, Fragment, Link, Read, reachable


@dataclass
class Problem:
    fragments: list[Fragment]
    links: list[Link]
    reads: list[Read]
    roster: tuple[str, ...]
    cfg: Config
    fixed: bool = False

    def __post_init__(self):
        if any(not f.rows for f in self.fragments) or len(set(self.roster)) != len(self.roster):
            raise ValueError("empty fragment or duplicate roster")
        self.fragments = sorted(self.fragments, key=lambda f: (f.first.key, f.id))
        self.links = sorted(self.links)
        self.roster = tuple(sorted(self.roster))
        self.reads = sorted(self.reads, key=lambda r: (r.ref, r.fragment, r.team))
        by_id = {f.id: f for f in self.fragments}
        keys = [r.key for f in self.fragments for r in f.rows]
        if (
            not by_id
            or not self.roster
            or len(by_id) != len(self.fragments)
            or len(set(keys)) != len(keys)
            or len({(l.left, l.right) for l in self.links}) != len(self.links)
        ):
            raise ValueError("missing or duplicate input")
        for edge in self.links:
            if (
                edge.left not in by_id
                or edge.right not in by_id
                or not isfinite(edge.cost)
                or not reachable(by_id[edge.left].last, by_id[edge.right].first, self.cfg)
            ):
                raise ValueError("impossible link")
        for r in self.reads:
            if (
                r.team not in self.roster
                or r.fragment not in by_id
                or not isfinite(r.weight)
                or r.weight <= 0
            ):
                raise ValueError("invalid read")


def weights(problem):
    # A repeated crop/reference is a single vote. Scale a burst as a unit.
    unique, total = {}, defaultdict(float)
    for r in problem.reads:
        if r.ref in unique:
            if unique[r.ref] != r:
                raise ValueError("inconsistent repeated read")
            continue
        unique[r.ref] = r
        total[r.burst] += r.weight
    result = defaultdict(float)
    for r in unique.values():
        result[r.fragment, r.team] += r.weight * min(1, problem.cfg.burst_cap / total[r.burst])
    return result


def domains(problem, compact):
    # A path with no matching read can always be renamed anonymous at no
    # cost. Retain every name reachable in either direction from a read.
    names = {f.id: set() for f in problem.fragments}
    if not compact:
        return {i: set(problem.roster) for i in names}
    for r in problem.reads:
        names[r.fragment].add(r.team)
    successors = defaultdict(list)
    for e in problem.links:
        successors[e.left].append(e.right)
    future = {i: set(values) for i, values in names.items()}
    for i, past in names.items():
        for j in successors[i]:
            names[j].update(past)
    for i in reversed(future):
        for j in successors[i]:
            future[i].update(future[j])
        names[i].update(future[i])
    return names


class Model:
    def __init__(self, problem, *, compact=True, deadline=None):
        cfg = problem.cfg
        self.deadline = deadline if deadline is not None else monotonic() + cfg.budget_s
        self.index, costs = {}, []
        triples, lower, upper = [], [], []

        def var(key, cost):
            self.index[key] = len(costs)
            costs.append(cost)
            return len(costs) - 1

        def constraint(cols, lo, hi, subtract=None):
            triples.extend((len(lower), col, 1.0) for col in cols)
            if subtract is not None:
                triples.append((len(lower), subtract, -1.0))
            lower.append(lo)
            upper.append(hi)

        names, scores = domains(problem, compact), weights(problem)
        x, drop, active, resources = {}, {}, defaultdict(set), defaultdict(set)
        both = cfg.birth + cfg.death
        for f in problem.fragments:
            i = f.id
            loss = sum(scores[i, k] for k in problem.roster)
            drop[i] = var(("drop", i), loss + cfg.discard * len(f.rows))
            if problem.fixed:
                constraint([drop[i]], 0, 0)
            labels = [None, *sorted(names[i])]
            for k in labels:
                x[i, k] = var(("team", i, k), loss - scores[i, k] + (both if compact else 0))
            constraint([drop[i], *(x[i, k] for k in labels)], 1, 1)
            for r in f.rows:
                active[r.sample.frame].add(i)
                for mask in r.raw:
                    resources[mask].add(i)

        incoming, outgoing = defaultdict(list), defaultdict(list)
        for e in problem.links:
            i, j = e.left, e.right
            for k in [None, *sorted(names[i] & names[j])]:
                z = var(("link", i, j, k), e.cost - (both if compact else 0))
                outgoing[i, k].append(z)
                incoming[j, k].append(z)
        for (i, k), xi in x.items():
            for terms, kind, price in (
                (incoming[i, k], "birth", cfg.birth),
                (outgoing[i, k], "death", cfg.death),
            ):
                if compact:
                    # birth = x - sum(in), death = x - sum(out)
                    if terms:
                        constraint(terms, -1, 0, xi)
                else:
                    constraint([*terms, var((kind, i, k), price)], 0, 0, xi)

        unique_frames = sorted({tuple(sorted(group)) for group in active.values()})
        for group in unique_frames:
            if len(group) > 6:
                constraint([drop[i] for i in group], len(group) - 6, len(group))
        for group in resources.values():
            if len(group) > 1:
                constraint([drop[i] for i in sorted(group)], len(group) - 1, len(group))
        # Even a birth cannot let one team teleport. Test every pair of
        # endpoints across a break, not just edges present in the graph.
        for a, b in combinations(problem.fragments, 2):
            if not reachable(a.last, b.first, cfg):
                for k in sorted(names[a.id] & names[b.id]):
                    constraint([x[a.id, k], x[b.id, k]], 0, 1)

        row, col, val = zip(*triples)
        matrix = coo_matrix((val, (row, col)), shape=(len(lower), len(costs))).tocsr()
        self.cost = np.asarray(costs)
        # Exact partition of the variable/constraint incidence graph. Includes
        # shared masks, simultaneous capacity and impossible rebirths.
        n = len(costs)
        incidence = coo_matrix(
            (np.ones(len(col)), (col, np.asarray(row) + n)), shape=(n + len(lower),) * 2
        )
        count, labels = connected_components(incidence, directed=False)
        self.part = labels[:n]
        self.blocks = []
        for p in range(count):
            cols = np.flatnonzero(self.part == p)
            rows = np.flatnonzero(labels[n:] == p)
            sub = LinearConstraint(
                matrix[rows][:, cols], np.asarray(lower)[rows], np.asarray(upper)[rows]
            )
            self.blocks.append((cols, sub))
        self.calls = 0

    def solve(self, forbidden=(), base=None, *, objective=None):
        """Re-optimize only blocks touching a forbidden column. All others are independent."""
        sol = np.zeros(len(self.cost)) if base is None else base.copy()
        ub = np.ones(len(sol))
        ub[list(forbidden)] = 0
        parts = range(len(self.blocks)) if base is None else sorted(set(self.part[list(forbidden)]))
        for p in parts:
            cols, sub = self.blocks[p]
            remaining = self.deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("match budget exhausted")
            result = milp(
                (self.cost if objective is None else objective)[cols],
                integrality=1,
                bounds=Bounds(0, ub[cols]),
                constraints=sub,
                options={"time_limit": remaining, "mip_rel_gap": 0},
            )
            self.calls += 1
            if not result.success:
                raise RuntimeError(f"incomplete MILP ({result.status}): {result.message}")
            sol[cols] = np.rint(result.x)
        return sol
