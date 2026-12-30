"""Independent digit pooling on guarded, frozen observations."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.whole_match_digits import consensus, load_tokens, recover


def digits(text, target="123"):
    p = np.zeros((len(text) + 1, 11))
    for i, ch in enumerate(text):
        if ch == target[i]:
            p[i, int(ch) + 1] = 1
        else:
            p[i, int(ch) + 1] = 0.55
            p[i, int(target[i]) + 1] = 0.45
    p[-1, 0] = 1
    return text, p


def test_complementary_digits_and_confident_dissent():
    rows = [(i, *digits(s)) for i, s in enumerate(("923", "143", "125"))]
    assert consensus(rows)[0] == "123"
    assert consensus([rows[0], rows[0], rows[2]]) is None
    assert consensus(rows[:2]) is None
    assert consensus([*rows, (3, *digits("12"))]) is None
    rows[0][2][0, [10, 2]] = [0.99, 0.01]
    assert consensus(rows) is None


def scenario():
    teams = {
        "123": {
            "state": "moving",
            "additional_measurements": 0,
            "measured": 0,
            "intervals": [],
        }
    }
    frames = [{"frame_num": i, "robots": []} for i in range(3)]
    base = {
        "frames": frames,
        "summary": {"processing_ranges": [[0, 2]]},
        "participation": {"teams": teams},
        "recovery": {"trial_participation": {"teams": deepcopy(teams)}},
    }
    meta = {"summary": {"output_center_push": {}}, "frames": deepcopy(frames)}
    trace = [
        {
            "frame": i,
            "fused": [{"color": "blue", "pos": [i * 0.15, 1]}],
            "det_to_slot": {},
        }
        for i in range(3)
    ]
    projected = {
        i: [
            {
                "ref": i,
                "xy": [i * 0.15, 1],
                "color": "blue",
                "view": "main",
                "confidence": 0.9,
                "exact": False,
                "team": None,
                "p": 0.7,
            }
        ]
        for i in range(3)
    }
    packet = {"reads": [{"text": s} for s in ("923", "143", "125")]}
    tokens = {i: digits(r["text"]) for i, r in enumerate(packet["reads"])}
    return base, meta, trace, {"123": "blue"}, 10, projected, packet, tokens


def test_only_voting_fused_measurements_can_be_added():
    args = scenario()
    before = deepcopy(args[0])
    result = recover(*args)
    assert args[0] == before
    assert result["digits"]["added"] == 3
    assert result["digits"]["no_exact_windows"] == 1
    for f in result["frames"]:
        (row,) = f["robots"]
        assert row["state"] == "visible" and row["source"] == "fused/0"
        assert not row["direct"] and row["digit_evidence"]["frames"] == [0, 1, 2]


@pytest.mark.parametrize(
    "case",
    [
        "unknown",
        "stationary",
        "pause",
        "conflict",
        "crossing",
        "period",
        "missing",
        "duplicate",
        "epoch",
        "wrong_color",
        "other_owner",
        "teleport",
    ],
)
def test_cannot_bypass_barriers(case):
    args = scenario()
    base, _meta, trace, _, _, projected, _packet, _tokens = args
    if case == "unknown":
        base["participation"]["teams"]["123"]["state"] = "unknown"
    if case == "stationary":
        base["recovery"]["trial_participation"]["teams"]["123"]["state"] = "stationary"
    if case == "pause":
        base["participation"]["teams"]["123"]["intervals"] = [
            {"state": "stationary", "start": 1, "end": 1}
        ]
    if case == "conflict":
        projected[1][0]["team"] = "999"
    if case == "crossing":
        trace[1]["fused"].append({"color": "blue", "pos": [0.21, 1]})
    if case == "period":
        base["summary"]["processing_ranges"] = [[0, 1], [2, 2]]
    if case == "missing":
        trace[1]["fused"] = []
    if case == "duplicate":
        projected[1] = []
        projected[0].append(dict(projected[0][0], view="left"))
    if case == "epoch":
        projected[1][0]["epoch"] = "new"
    if case == "wrong_color":
        trace[1]["fused"][0]["color"] = "red"
    if case == "other_owner":
        base["frames"][1]["robots"].append(
            {"team_number": "999", "field_pos": [0.15, 1], "source": "fused/0"}
        )
    if case == "teleport":
        trace[1]["fused"][0]["pos"] = projected[1][0]["xy"] = [5, 1]
    assert recover(*args)["digits"]["added"] == 0


def test_stale_scan(tmp_path):
    path = tmp_path / "old.npz"
    np.savez(path, scan="before")
    with pytest.raises(ValueError, match="Different scan"):
        load_tokens(path, "after", {})
