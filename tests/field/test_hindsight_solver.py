"""A name must change the actual continuation, without naming the other robot."""

import random

import pytest

from web.field.hindsight.confidence import resolve
from web.field.hindsight.evidence import (
    Config,
    Fragment,
    Link,
    Observation,
    Read,
    Sample,
)
from web.field.hindsight.solver import Problem


def fragment(key, slot, start, end, x, y, *, raw=()):
    return Fragment(
        key,
        tuple(
            Observation(Sample(t * 10, 10, t, None), key, slot, (x, y), raw=raw)
            for t in range(start, end + 1)
        ),
        ("fixture",),
    )


def crossing(seed, mirror, end, late, unreachable=False):
    rng = random.Random(seed)
    a, b = rng.sample(["B2", "R1", "anonymous", "7"], 2)
    sign = -1 if mirror else 1
    fs = [
        fragment(0, a, 0, 2, 0, 1),
        fragment(1, b, 0, 2, 0, -1),
        fragment(2, a, 3, end, -sign, 0),
        fragment(3, b, 3, end, 15 if unreachable else sign, 0),
    ]
    edges = [Link(i, j, 0.4) for i in (0, 1) for j in (2, 3) if not (unreachable and j == 3)]
    reads = [Read(0, "A", 5, "p", "p", 0, 10)]
    if late:
        reads.append(Read(3, "A", 4, "r", "r", 60, 60))
    rng.shuffle(fs)
    rng.shuffle(edges)
    return Problem(fs, edges, reads, ("A", "B", "C"), Config(birth=1, death=1))


@pytest.mark.parametrize("seed,mirror", [(7, False), (42, True)])
def test_future_read_changes_path(seed, mirror):
    for end in (5, 6):  # Prefix and full length with the decisive observation masked
        case = crossing(seed, mirror, end, False)
        assert len(case.links) == 4
        result = resolve(case)
        assert result.names == {0: "A", 1: None, 2: None, 3: None}
        assert not result.links
    result = resolve(crossing(seed, mirror, 6, True))
    assert result.links == {(0, 3), (1, 2)}
    assert result.names == {0: "A", 1: None, 2: None, 3: "A"}
    assert result.trace["link:0:3"]["margin"] > 0
    blocked = resolve(crossing(seed, mirror, 6, True, unreachable=True))
    assert (0, 3) not in blocked.links
    assert blocked.names[3] is None


def test_brute_force_and_compact_match():
    from itertools import product

    from web.field.hindsight.solver import Model

    # A complete enumeration with drops, independent births, and no overlapping names.
    p = crossing(3, True, 6, True)
    optimum = float("inf")
    for labels in product(["drop", None, *p.roster], repeat=4):
        if any(labels[i] in p.roster and labels[i] == labels[j] for i, j in ((0, 1), (2, 3))):
            continue
        cost = sum(
            p.cfg.discard * len(f.rows) if labels[f.id] == "drop" else p.cfg.birth + p.cfg.death
            for f in p.fragments
        )
        cost += sum(r.weight for r in p.reads if labels[r.fragment] != r.team)
        for bits in product([0, 1], repeat=len(p.links)):
            edges = [e for e, used in zip(p.links, bits) if used]
            if len({e.left for e in edges}) != len(edges) or len({e.right for e in edges}) != len(
                edges
            ):
                continue
            if all(labels[e.left] != "drop" and labels[e.left] == labels[e.right] for e in edges):
                optimum = min(optimum, cost + sum(e.cost - p.cfg.birth - p.cfg.death for e in edges))
    for compact in (True, False):
        model = Model(p, compact=compact)
        assert model.cost @ model.solve() == pytest.approx(optimum)
        assert resolve(p, compact=compact).links == {(0, 3), (1, 2)}


def test_mask_capacity_and_no_teleport_after_rebirth():
    fs = [fragment(i, str(i), 0, 0, i, 0, raw=("mask",) if i < 2 else ()) for i in range(8)]
    fs.append(fragment(8, "B1", 1, 1, 14, 0))
    reads = [Read(0, "A", 5, "a", "a", 0, 0), Read(8, "A", 3, "b", "b", 10, 10)]
    solution = resolve(Problem(fs, [], reads, ("A", "B"), Config()))
    assert len(solution.dropped) == 2 and 1 in solution.dropped
    assert solution.names[0] == "A" and solution.names[8] is None
    assert "B" not in solution.names.values()


def test_independent_support_beats_one_conflict_and_bursts_are_bounded():
    from web.field.hindsight.solver import weights

    fs = [fragment(0, "R3", 0, 5, 1, 0)]
    a = Read(0, "A", 3, "a", "a", 0, 0)
    b = Read(0, "A", 3, "b", "b", 50, 50)
    conflicting = [Read(0, "C", 4, f"crop{j}", "one", 20, 20) for j in range(8)]
    p = Problem(fs, [], [a, b, b, *conflicting], ("C", "A"), Config())
    assert weights(p)[0, "C"] == 5
    assert weights(p)[0, "A"] == 6
    assert resolve(p).names == {0: "A"}
    tied = Problem(fs, [], [a, Read(0, "C", 3, "c", "c", 50, 50)], p.roster, p.cfg)
    assert resolve(tied).names == {0: None}


def test_disappearance_and_unmeasured_gap():
    from web.field.hindsight.project import project

    p = crossing(3, True, 6, True)
    # Use the actual saved row ordinals, even when the provisional slot is reused.
    from dataclasses import replace

    meta = {"frames": [{"frame_num": i * 10, "robots": []} for i in range(7)], "summary": {"fps": 10}}
    fs = []
    for f in p.fragments:
        rows = []
        for r in f.rows:
            robots = meta["frames"][r.sample.index]["robots"]
            rows.append(replace(r, ordinal=len(robots)))
            robots.append({"slot": r.slot, "field_pos": list(r.xy), "team_number": "old"})
        fs.append(replace(f, rows=tuple(rows)))
    shadow, solution = project(meta, fs, resolve(p))
    assert solution["paths"]["p0"]["gaps"] == [{"after": 20, "before": 30, "reason": "no linked row"}]
    assert shadow["frames"][3]["robots"][1]["team_number"] == "A"
    assert meta["frames"][3]["robots"][1]["team_number"] == "old"
    assert len(shadow["frames"]) == 7
    assert sum(len(f["robots"]) for f in shadow["frames"]) == 14


def test_no_fallback_on_failure(monkeypatch):
    from types import SimpleNamespace

    from web.field.hindsight import solver

    p = crossing(3, True, 6, True)
    with pytest.raises(TimeoutError):
        resolve(p, deadline=0)
    monkeypatch.setattr(
        solver,
        "milp",
        lambda *args, **kwargs: SimpleNamespace(success=False, status=2, message="infeasible"),
    )
    with pytest.raises(RuntimeError, match="infeasible"):
        resolve(p)
    p.reads = []
    with pytest.raises(ValueError, match="missing evidence"):
        resolve(p)
