import copy

import numpy as np
import pytest

from web.field.hindsight.whole_match import (
    Observation,
    gallery,
    observations,
    optimize,
    solve,
)

ROSTER = {str(i): "blue" if i < 4 else "red" for i in range(1, 7)}


def fixture():
    frames = []
    trace = []
    for t in range(11):
        rows = []
        fused = []
        mapping = {}
        if t != 4:
            xy = [1 + t * 0.1, 1.0]
            fused.append({"pos": xy, "color": "blue", "has_main_box": True})
            # Only the end of the track got a slot and a number.
            if t >= 8:
                mapping = {"0": 0}
                rows.append(
                    {
                        "slot": "B1",
                        "team_number": "1",
                        "confirmed": True,
                        "field_pos": xy,
                        "alliance": "blue",
                        "state": "visible",
                    }
                )
        frames.append({"frame_num": t, "robots": rows})
        trace.append({"frame": t, "det_to_slot": mapping, "fused": fused})
    return {
        "summary": {
            "fps": 10,
            "periods": [],
            "processing_ranges": [[0, 10]],
            "output_center_push": {},
        },
        "frames": frames,
    }, trace


def test_future_read_recovers_unassigned_detection_and_keeps_estimate_distinct():
    meta, trace = fixture()
    original = copy.deepcopy((meta, trace))
    result = solve(meta, trace, ROSTER, 10)
    assert original == (meta, trace)
    rows = [f["robots"] for f in result["frames"]]
    assert all(len(r) == 1 and r[0]["team_number"] == "1" for r in rows)
    assert rows[0][0]["source"] == "fused/0"
    assert rows[4][0]["state"] == "estimated"
    assert rows[4][0]["field_pos"] == pytest.approx([1.4, 1])
    assert rows[4][0]["source"] is None
    assert not solve(meta, trace, ROSTER, 10, gap=0.15)["frames"][4]["robots"]


def test_no_motion_across_periods_or_names_from_roster_alone():
    meta, trace = fixture()
    meta["summary"]["processing_ranges"] = [[0, 4], [5, 10]]
    assert not solve(meta, trace, ROSTER, 10)["frames"][4]["robots"]
    for f in meta["frames"]:
        f["robots"] = []
    assert not any(f["robots"] for f in solve(meta, trace, ROSTER, 10)["frames"])


def test_conflicting_paths_have_one_owner_and_replan():
    # Each team independently wants the same node. One can use a nearby substitute.
    times = np.repeat(np.arange(10) * 0.1, 2)
    xy = np.tile([[0.0, 0.0], [0.5, 0.0]], (10, 1))
    scores = np.tile([[2.0, 2.0], [-10.0, 1.8]], (10, 1))
    result = optimize(times, xy, np.arange(0, 21, 2), scores)
    assert result.sum(1).max() == 1
    assert result[::2, 0].all() and result[1::2, 1].all()


def test_gallery_excludes_nearby_frames_and_requires_three_reference_bins():
    nodes = [Observation((0, 0), "fused/0", "blue", "1", True) for _ in range(5)]
    vec = np.array([[1.0, 0.0]] * 5)
    sim = gallery(nodes, np.array([0, 0.2, 2, 3, 4]), np.arange(5), vec, ["1", "2"])
    assert sim[0, 0] > 0 and not sim[:, 1].any()
    # All references now come from the same burst.
    assert not gallery(nodes, np.arange(5) * 0.1, np.arange(5), vec, ["1"]).any()


def test_duplicate_assignment_cannot_seed_gallery():
    meta, trace = fixture()
    update = trace[-1]
    update["fused"].append(update["fused"][0])
    update["det_to_slot"]["1"] = 0
    assert not any(n.team for n in observations(meta["frames"][-1], update, {}, []))


def test_clock_review_and_misaligned_features_rejected():
    meta, trace = fixture()
    with pytest.raises(ValueError, match="clock"):
        solve(meta, trace[:-1], ROSTER, 10)
    with pytest.raises(ValueError, match="embedding"):
        solve(meta, trace, ROSTER, 10, {"keys": [[4, 0]], "vectors": [[1.0]]})
    meta["frames"][-1]["robots"][0]["reviewed"] = True
    with pytest.raises(ValueError, match="unreviewed"):
        solve(meta, trace, ROSTER, 10)
