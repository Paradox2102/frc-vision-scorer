"""Display interpolation must preserve gaps in the solver output."""

from scripts.whole_match_overlay import at


def test_overlay_interpolates_connected_slot_and_flags_estimates():
    left = {"slot": "path/7/0", "field_pos": [1, 2], "state": "visible"}
    right = dict(left, field_pos=[2, 4], state="estimated")
    frames = [{"robots": [left]}, {"robots": [right]}]
    assert at(frames, [12, 18], 12, 6) == [left]
    assert at(frames, [12, 18], 15, 6) == [dict(right, field_pos=[1.5, 3])]
    assert at(frames, [12, 18], 18, 6) == [right]
    assert left["state"] == "visible"


def test_overlay_never_connects_a_gap_or_different_segments():
    row = {"slot": "path/7/0", "field_pos": [1, 2], "state": "visible"}
    frames = [{"robots": [row]}, {"robots": [row]}]
    for t in [0, 10, 24]:
        assert at(frames, [6, 18], t, 6) == []
    frames[1]["robots"] = [dict(row, slot="path/7/1")]
    assert at(frames, [6, 12], 9, 6) == []
    frames[1]["robots"] = []
    assert at(frames, [6, 12], 9, 6) == []


def test_draw_refit_but_never_a_dropped_or_inactive_corner():
    from scripts.whole_match_overlay import display_version

    corner = {"version_id": "new", "status": "adopted", "gaps": [[5, 7]]}
    assert display_version(corner, 4) == "new"
    assert display_version(corner, 5) is None
    assert display_version(corner, 8, cutoff=8) is None
    assert display_version(dict(corner, status="dropped"), 4) is None
