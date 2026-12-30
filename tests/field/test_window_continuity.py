from web.field.identity_continuity import recover
from web.field.label_fill import apply_label_fill
from web.field.window_labels import (
    RANK_CONTINUITY,
    RANK_DIGITS,
    apply_labels,
    window_segments,
)


def sample():
    frames = [
        {
            "t": i / 10,
            "frame_num": i * 6,
            "robots": [{"slot": "B1", "state": "visible", "field_pos": [i / 10, 1]}],
        }
        for i in range(8)
    ]
    labels = {(i, "B1"): ("100", RANK_DIGITS, 0.95, 2) for i in [6, 7]}
    return frames, labels


def test_bridge_lone_spike_and_yield_coasting_claim():
    frames, lab = sample()
    frames[5]["robots"][0]["field_pos"] = [4, 3]
    frames[3]["robots"].append({"slot": "R2", "state": "coasting", "field_pos": [5, 5]})
    lab[3, "R2"] = ("100", 0, 0.1, 5)
    stats = recover(frames, lab, 60)
    assert stats["coasting_replaced"] == 1
    assert lab[3, "R2"] is None
    assert lab[3, "B1"][1] == RANK_CONTINUITY
    assert not lab.get((5, "B1"))
    apply_labels(frames, lab, roster_alliance={"100": "red"})
    assert frames[3]["robots"][0]["alliance"] == "red"
    assert frames[3]["robots"][0]["confirmed"] is False
    assert any(
        s["source"] == "window_continuity"
        for seq in window_segments(frames, lab).values()
        for s in seq
    )


def test_no_override_or_duplicate_or_ambiguous_assignment():
    for state, rank in [("coasting", 2), ("visible", 0)]:
        frames, lab = sample()
        frames[4]["robots"].append({"slot": "R1", "state": state, "field_pos": [5, 1]})
        lab[4, "R1"] = ("100", rank, 0.9, 2)
        recover(frames, lab, 60)
        assert not lab.get((4, "B1")) and lab[4, "R1"][0] == "100"
    frames, lab = sample()
    lab[0, "B1"] = lab[1, "B1"] = ("200", RANK_DIGITS, 0.95, 2)
    assert recover(frames, lab, 60)["recovered"] == 0


def test_stop_at_crossing_or_jump_and_no_cascading():
    frames, lab = sample()
    frames[4]["robots"].append(
        {"slot": "R3", "state": "coasting", "field_pos": [0.5, 1]}
    )
    recover(frames, lab, 60)
    assert lab[5, "B1"][0] == "100" and not lab.get((4, "B1"))
    assert recover(frames, lab, 60)["recovered"] == 0
    frames, lab = sample()
    for f in frames[:6]:
        f["robots"][0]["field_pos"] = [9, 5]
    assert recover(frames, lab, 60)["recovered"] == 0


def test_bracketed_fill_cannot_recreate_duplicate_across_alliances():
    frames, _ = sample()
    for i in [0, 2]:
        frames[i]["robots"][0].update(team_number="100", alliance="red")
    frames[1]["robots"][0]["alliance"] = "blue"
    frames[1]["robots"].append({"team_number": "100", "slot": "R2", "alliance": "red"})
    assert apply_label_fill(frames, "bracketed", unique_teams=True)[0] == []


def test_short_occlusion_only_labels_visible_reentry():
    for step in (1, -1):
        frames, _ = sample()
        frames[2]["robots"] = []
        frames[3]["robots"][0]["state"] = "coasting"
        if step < 0:
            frames.reverse()
            for i, frame in enumerate(frames):
                frame["frame_num"] = i * 6
        lab = {
            (i, "B1"): ("100", RANK_DIGITS, 0.95, 2)
            for i in ([0, 1] if step > 0 else [6, 7])
        }
        assert recover(frames, lab, 60)["recovered"] == 0
        stats = recover(frames, lab, 60, bridge_occlusions=True)
        assert stats["after_occlusion"] == 4
        assert {i for i, _ in lab} == (
            {0, 1, 4, 5, 6, 7} if step > 0 else {0, 1, 2, 3, 6, 7}
        )


def test_occlusion_rejects_crossings_conflicts_and_impossible_motion():
    for issue in ["crossing", "conflict", "jump", "too_long", "duplicate", "lone"]:
        frames, lab = sample()
        frames[5]["robots"][0]["state"] = "coasting"
        if issue == "crossing":
            frames[5]["robots"].append(
                {"slot": "R1", "state": "visible", "field_pos": [0.5, 1]}
            )
        elif issue == "conflict":
            lab[5, "B1"] = ("200", RANK_DIGITS, 0.95, 2)
        elif issue == "jump":
            frames[4]["robots"][0]["field_pos"] = [8, 1]
        elif issue == "too_long":
            for f in frames[6:]:
                f["frame_num"] += 60
        elif issue == "duplicate":
            frames[5]["robots"] *= 2
        elif issue == "lone":
            frames[3]["robots"] = []
        assert recover(frames, lab, 60, bridge_occlusions=True)["recovered"] == 0
