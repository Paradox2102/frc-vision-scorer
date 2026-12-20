"""Guard the offline diagnostics against extrapolation and identity leakage."""

import numpy as np

from scripts.det_v5.appearance_replay import apply_votes, main_boxes, propose
from scripts.det_v5.path_audit import anchors, estimate
from scripts.det_v5.tag_refit import errors


def robot(team, slot="B1", state="visible"):
    return {
        "team_number": team,
        "slot": slot,
        "field_pos": [0.0, 0.0],
        "alliance": "blue",
        "confirmed": team is not None,
        "state": state,
    }


def test_gap_requires_reachable_brackets_in_one_processed_interval():
    idx = ([0, 120], {0: np.zeros(2), 120: np.array([3, 4])})
    ranges = [(0, 120)]
    sec, pos = estimate(idx, 60, 10, ranges)
    assert sec == 12
    np.testing.assert_allclose(pos, [1.5, 2.0])
    for frame in (-1, 0, 120, 121):
        assert estimate(idx, frame, 10, ranges) is None
    assert estimate(idx, 60, 10, [(0, 40), (50, 120)]) is None
    assert estimate(idx, 60, 9, ranges) is None
    assert estimate(idx, 60, 200, ranges) is None


def test_duplicate_or_coasting_team_breaks_bracket():
    for middle in ([robot("7"), robot("7", "B2")], [robot("7", state="coasting")]):
        frames = [
            {"frame_num": i, "robots": rows}
            for i, rows in enumerate(([robot("7")], middle, [robot("7")]))
        ]
        index = anchors(frames)["7"]
        assert estimate(index, 0.5, 10, [(0, 2)]) is None


def test_future_s4_evidence_is_frozen_and_cannot_duplicate_a_team():
    frames = []
    keys = []
    vecs = []
    for fn in [0, 1, 2, 3, 20, 30, 40, 50, 60]:
        rows = (
            [robot(None)]
            if fn < 20
            else [robot(str(j + 1), f"B{j + 1}") for j in range(3)]
        )
        for i in range(len(rows)):
            keys.append([fn, i, 19 + i])
            vecs.append(np.eye(3)[i])
        if fn == 3:
            rows.append(robot("1", "B2"))
        frames.append({"frame_num": fn, "robots": rows})
    meta = {"frames": frames}
    packed = {"keys": np.array(keys), "vectors": np.array(vecs)}
    proposals = propose(meta, packed, 10)
    assert len(proposals) == 3
    voted, n = apply_votes(meta, packed, proposals, 10, 0.7, 0.15)
    assert n == 3
    assert voted["frames"][0]["robots"][0]["team_number"] == "1"
    assert frames[0]["robots"][0]["team_number"] is None
    assert voted["frames"][3]["robots"][0]["team_number"] is None
    assert apply_votes(meta, packed, proposals[:2], 10, 0.7, 0.15)[1] == 0
    for frame in frames[4:]:
        frame["robots"][2]["confirmed"] = False
    assert not propose(meta, packed, 10)


def test_corner_rms_is_distinct_from_tag_centre_error():
    class Geometry:
        def tag_corners_3d(self, tag):
            return np.zeros((4, 3))

        def field_to_image(self, point):
            return point[:2]

    g = Geometry()
    stats = errors(g, g, [(7, np.array([[3, 4], [-3, 4], [-3, -4], [3, -4]]))])
    assert stats["corner_rms_px"] == 5
    assert stats["median_centre_px"] == 0


def test_appearance_guard_suppresses_votes_near_teleport():
    frames = [{"frame_num": i, "robots": [robot(None)]} for i in range(4)]
    frames[0]["robots"][0]["field_pos"] = [0, 2]
    packed = {"keys": np.array([[i, 0, 3] for i in range(4)])}
    votes = [(i, 0, i, "7", 0.98, 0.2) for i in range(1, 4)]
    args = ({"frames": frames}, packed, votes, 10, 0.7, 0.15)
    assert apply_votes(*args)[1] == 3
    assert apply_votes(*args, guard=True)[1] == 0


def test_main_boxes_only_use_kept_main_observations():
    row = {"pos": [3, 4], "box": [10, 20, 90, 100]}
    raw = {"main": [row, {"pos": [3, 4]}], "corner_left": [row]}
    assert main_boxes({"raw": raw}) == [row]
    assert main_boxes({"raw": {"corner_left": [row]}}) == []
    kept = {**row, "stage": "kept"}
    legacy = {"main": [kept, {**row, "stage": "excluded_area"}]}
    assert main_boxes({"propagated": legacy, "raw": raw}) == [kept]
