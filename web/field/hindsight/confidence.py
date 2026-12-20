"""Objective sensitivities. They are not posterior probabilities."""

from collections import defaultdict
from dataclasses import dataclass

from .solver import Model


@dataclass
class Solution:
    names: dict
    links: set
    dropped: set
    trace: dict
    cost: float
    calls: int


def resolve(problem, *, compact=True, deadline=None):
    if not problem.reads:
        raise ValueError("missing evidence")
    model = Model(problem, compact=compact, deadline=deadline)
    best = model.solve()
    cost = float(model.cost @ best)
    cols = list(model.index)
    trace, proposed = {}, {}
    links, dropped = set(), set()
    link_cols = defaultdict(list)
    for col, key in enumerate(cols):
        if key[0] == "link":
            link_cols[key[1:3]].append(col)
        if not best[col]:
            continue
        if key[0] == "drop":
            dropped.add(key[1])
        if key[0] == "team":
            proposed[key[1]] = key[2]

    def test(name, forbidden, threshold):
        alt = model.solve(forbidden, best)
        gap = round(float(model.cost @ (alt - best)), 7)
        if gap < -1e-5:
            raise RuntimeError("counterfactual improves optimum")
        keep = gap > threshold
        trace[name] = {
            "margin": gap,
            "alternative_cost": cost + gap,
            "reason": "supported" if keep else "tie" if gap == 0 else "weak",
            "changes": [cols[i] for i in (alt != best).nonzero()[0] if alt[i]],
        }
        return keep

    for (i, j), indices in link_cols.items():
        if any(best[c] for c in indices) and test(f"link:{i}:{j}", indices, problem.cfg.link_margin):
            links.add((i, j))

    # Without a surviving path to a direct observation, an apparent margin
    # may only reflect competition from another team or an unresolved fork.
    roots = {f.id: f.id for f in problem.fragments}
    parent = {j: i for i, j in links}
    for j in roots:
        if j in parent:
            roots[j] = roots[parent[j]]
    support = defaultdict(list)
    for r in problem.reads:
        if proposed.get(r.fragment) == r.team:
            support[roots[r.fragment], r.team].append(r.ref)
    names = {}
    for i, root in roots.items():
        key, k = f"team:{i}", proposed.get(i)
        refs = support[root, k]
        names[i] = None
        if k is None or not refs:
            trace[key] = {"reason": "discard" if i in dropped else "no supported read"}
        elif test(key, [model.index["team", i, k]], problem.cfg.team_margin):
            names[i] = k
        trace[key].update(proposed=k, evidence=refs)
    return Solution(names, links, dropped, trace, cost, model.calls)
