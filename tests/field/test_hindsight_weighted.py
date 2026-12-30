"""Synthetic raw measurements and digit reads. No saved footage or models."""

import copy

import numpy as np
import pytest

from web.field.hindsight.participation_paths import solve

ROSTER = {str(i): "blue" if i <= 3 else "red" for i in range(1, 7)}


def fixture(start=0, n=50):
    frames = [{"frame_num": t, "robots": []} for t in range(n)]
    meta = {
        "summary": {
            "fps": 10,
            "periods": [],
            "processing_ranges": [[0, n - 1]],
            "output_center_push": {},
        },
        "frames": frames,
    }
    trace = [
        {
            "frame": t,
            "det_to_slot": {},
            "fused": [{"pos": [1 + 0.2 * t, 1], "color": "blue"}],
        }
        for t in range(n)
    ]
    return meta, trace, reads(trace, start, "1")


def reads(trace, start, team):
    return {
        t: [
            {
                "team": team,
                "color": "blue",
                "view": "main",
                "exact": True,
                "p": 0.98,
                "confidence": 0.98,
                "ref": t,
                "xy": trace[t]["fused"][0]["pos"],
            }
        ]
        for t in (start, start + 1, start + 5, start + 6)
    }


def run(meta, trace, panels, packed=None, mode="weighted"):
    result = solve(meta, trace, ROSTER, 10, packed, panels, mode=mode)
    return {f["frame_num"]: f["robots"][0] for f in result["frames"] if f["robots"]}


def test_bidirectional_recovery_decay_and_unchanged_comparator():
    m, t, p = fixture(10)
    original = copy.deepcopy((m, t, p))
    base = run(m, t, p, mode="conservative")
    weighted = run(m, t, p)
    assert original == (m, t, p)
    assert all(weighted[i] == r for i, r in base.items())
    assert set(base) == set(range(10, 17))
    assert weighted[0]["evidence"]["frames"] == [10]
    assert weighted[17]["evidence"]["frames"] == [16]
    assert weighted[17]["evidence"]["score"] > weighted[24]["evidence"]["score"]
    assert weighted[17]["slot"] == weighted[24]["slot"]
    assert 49 not in weighted
    assert all(r["state"] == "visible" for r in weighted.values())


@pytest.mark.parametrize(
    "change", ["gap", "fork", "color", "digits", "period", "speed"]
)
def test_support_cannot_cross_a_barrier(change):
    m, t, p = fixture()
    if change == "gap":
        t[10]["fused"] = []
    if change == "fork":
        t[10]["fused"].append({"pos": [2.95, 1], "color": "blue"})
    if change == "color":
        t[10]["fused"][0]["color"] = "red"
    if change == "digits":
        p[10] = reads(t, 10, "2")[10]
    if change == "period":
        m["summary"]["processing_ranges"] = [[0, 9], [10, 49]]
    if change == "speed":
        t[10]["fused"][0]["pos"] = [11, 1]
    result = run(m, t, p)
    assert 8 in result and max(result) < 10


def test_contested_chain_cannot_transfer_between_two_confirmed_teams():
    m, t, p = fixture()
    p.update(reads(t, 16, "2"))
    r = run(m, t, p)
    assert r[6]["team_number"] == "1" and r[16]["team_number"] == "2"
    assert not set(range(7, 16)).intersection(r)


def test_appearance_inherited_labels_and_corrected_reads_cannot_start_a_path():
    m, t, p = fixture()
    for i, u in enumerate(t):
        u["det_to_slot"] = {"0": 0}
        m["frames"][i]["robots"] = [
            {
                "slot": "B1",
                "team_number": "1",
                "confirmed": True,
                "field_pos": u["fused"][0]["pos"],
                "alliance": "blue",
                "state": "visible",
            }
        ]
    for group in p.values():
        group[0]["exact"] = False
    packed = {"keys": [[i, 0] for i in range(len(t))], "vectors": np.ones((len(t), 1))}
    assert not run(m, t, p, packed)


def test_stationary_cannot_extend_onto_a_passing_robot():
    m, t, _ = fixture()
    for i in range(11):
        t[i]["fused"][0]["pos"] = [1, 1]
    p = reads(t, 0, "1")
    p[10] = reads(t, 10, "1")[10]
    assert set(run(m, t, p)) == set(p)


def test_unsupported_mode_fails_closed():
    with pytest.raises(ValueError, match="participation mode"):
        run(*fixture(), mode="typo")


def test_gallery_can_strengthen_but_never_refresh_a_local_reference():
    m, t, p = fixture(n=70)
    p.update(reads(t, 10, "1"))
    p.update(reads(t, 20, "1"))
    packed = {"keys": [[i, 0] for i in range(len(t))], "vectors": np.ones((len(t), 1))}
    plain = run(m, t, p)
    supported = run(m, t, p, packed)
    assert 53 not in plain
    assert supported[53]["evidence"]["frames"] == [26]
    assert supported[53]["evidence"]["age_s"] == pytest.approx(2.7)
    assert 67 not in supported


def test_conflicting_same_frame_exact_reads_break_a_chain():
    m, t, p = fixture()
    p[10] = reads(t, 10, "1")[10] + reads(t, 10, "2")[10]
    assert max(run(m, t, p)) == 9


@pytest.mark.parametrize("gap,expected", [(12, True), (13, False)])
def test_later_pair_window_only_after_independent_confirmation(gap, expected):
    m, t, p = fixture(n=73)
    later = {i: reads(t, i, "1")[i] for i in (52, 52 + gap)}
    assert not run(m, t, later)
    result = run(m, t, {**p, **later})
    assert (52 in result) == expected
    if expected:
        assert result[52]["direct"]
        assert result[53]["evidence"]["frames"] == [52, 64]


def test_slower_decay_still_expires_without_fresh_reads():
    m, t, p = fixture(n=60)
    rows = run(m, t, p)
    # Two seconds past the last read. The old 0.16/s decay fell below 0.55.
    assert rows[26]["evidence"]["score"] == pytest.approx(
        0.93 - 0.12 * 2 - 0.24 * (0.2 / 0.7), abs=0.0001
    )
    assert 33 not in rows
