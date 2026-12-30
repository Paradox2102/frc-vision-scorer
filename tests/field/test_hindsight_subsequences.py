from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.whole_match_subsequences import distributed, propose, trim


def trial(indices=(0, 1, 7, 8), veto=None):
    patch = np.random.default_rng(14).integers(0, 256, (64, 64), dtype=np.uint8)
    grid = list(range(0, 54, 6))
    team = "1234"
    gate = {"teams": {team: {"state": "moving", "intervals": []}}}
    base = {
        "frames": [{"frame_num": f, "robots": []} for f in grid],
        "participation": gate,
        "recovery": {"trial_participation": gate},
    }
    frames = {
        i: SimpleNamespace(
            frame=f,
            xy=(2, 3),
            box=[0, 0, 90, 90],
            source="fused/0",
            color="blue",
            patch=patch,
            crowded=False,
        )
        for i, f in enumerate(grid)
    }
    after = {i: i + 1 for i in [0, 1, 2, 5, 6, 7]}
    claims = defaultdict(set)
    votes = {team: {i: {"node": i, "p": 0.99, "frame": grid[i]} for i in indices}}
    if veto == "crowded":
        frames[2].crowded = True
    if veto == "claim":
        claims[2].add("5678")
    if veto == "unknown":
        gate["teams"][team]["state"] = "unknown"
    if veto == "weak":
        votes[team][0]["p"] = 0.80
    if veto == "movement":
        frames[2].xy = (2.38, 3)
    if veto == "occupied":
        base["frames"][2]["robots"].append(
            {"team_number": "5678", "field_pos": (2, 3), "source": "fused/0"}
        )
    if veto == "appearance":
        frames[2].patch = 255 - patch
    env = (
        frames,
        after,
        {v: k for k, v in after.items()},
        grid,
        base,
        claims,
        defaultdict(set),
        {},
        60,
        {team: "blue"},
    )
    rows, _ = propose(votes, env, {}, 5.0, 0.95, True)
    return {f for f, t in rows}


def test_split():
    assert trial() == {12, 18, 30, 36}
    assert trial((0, 1, 7)) == {12, 18}
    assert not trial((1, 7))
    assert not trial(veto="unknown")


@pytest.mark.parametrize(
    "reason", ["claim", "crowded", "weak", "movement", "occupied", "appearance"]
)
def test_stop(reason):
    assert trial(veto=reason) == {30, 36}


def test_trim_conflict():
    rows = {
        (f, "t"): [{"slot": "a", "direction": 1, "similarity": 0.7}]
        for f in [6, 12, 18]
    }
    rows[18, "t"].append({"slot": "b", "direction": -1, "similarity": 0.9})
    assert set(trim(rows, {(12, "t")})) == {(6, "t"), (18, "t")}


def test_no_texture():
    a = np.zeros((64, 64), np.uint8)
    assert not distributed(a, a)
