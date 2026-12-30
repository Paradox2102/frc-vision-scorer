from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.whole_match_continuity import assess, check


def sample():
    patch = np.random.default_rng(3).integers(0, 255, (64, 64), dtype=np.uint8)
    frames = {
        i: SimpleNamespace(
            frame=i * 6,
            xy=(1, 2),
            box=[0, 0, 80, 80],
            source="fused/0",
            color="blue",
            patch=patch,
            crowded=False,
        )
        for i in range(3)
    }
    gate = {"teams": {"1234": {"state": "moving", "intervals": []}}}
    base = {
        "frames": [{"robots": []} for _ in frames],
        "participation": gate,
        "recovery": {"trial_participation": gate},
    }
    return {
        "t": "1234",
        "left": (0, {"node": 0}),
        "right": (2, {"node": 2}),
        "after": {0: 1, 1: 2},
        "frames": frames,
        "grid": [0, 6, 12],
        "base": base,
        "claims": defaultdict(set, {0: {"1234"}, 2: {"1234"}}),
        "owners": defaultdict(set),
        "conflicts": {},
        "fps": 60,
        "roster": {"1234": "blue"},
    }


def test_only_intervening_measurement():
    args = sample()
    assert check(**args) == ("stable", [args["frames"][1]])
    args["frames"][2].xy = (1.6, 2)
    args["frames"][1].xy = (1.3, 2)
    assert check(**args)[0] == "short"
    assert assess(list(args["frames"].values()), 2) == "duration"


@pytest.mark.parametrize(
    "case",
    [
        "lost",
        "gap",
        "texture",
        "appearance",
        "crossing",
        "duplicate",
        "conflict",
        "unknown",
        "occupied",
        "stationary",
        "color",
        "swapped",
    ],
)
def test_continuity_veto(case):
    a = sample()
    x = a["frames"][1]
    if case == "lost":
        a["after"].clear()
    if case == "gap":
        a["grid"][2] = 18
    if case == "texture":
        x.patch = np.zeros_like(x.patch)
    if case == "appearance":
        x.patch = 255 - x.patch
    if case == "crossing":
        x.crowded = True
    if case == "duplicate":
        a["owners"][1, "1234"].add(7)
    if case == "conflict":
        a["claims"][1].add("4567")
    if case == "unknown":
        a["base"]["participation"]["teams"]["1234"]["state"] = "unknown"
    if case == "occupied":
        a["base"]["frames"][1]["robots"].append(
            {"team_number": "4567", "field_pos": x.xy, "source": x.source}
        )
    if case == "stationary":
        a["base"]["participation"]["teams"]["1234"]["intervals"] = [
            {"state": "stationary", "start": 6, "end": 6}
        ]
    if case == "color":
        x.color = "red"
    if case == "swapped":
        a["right"][1]["node"] = 9
    assert check(**a)[1] == []
