"""Corner reads are detached evidence on the original source clock."""

from types import SimpleNamespace

import pytest

from scripts import whole_match as wm
from scripts.hindsight_panel_archive import camera_version
from scripts.hindsight_panels import CORNER_SEARCH, add_corner_reads
from web.field.hindsight.whole_match import recover_corners
from web.field.hindsight.participation_paths import remove_overlapping_estimates


def test_refits_use_the_active_segment_or_abstain():
    before = {"from_frame": 0, "until_frame": 4, "version_id": "a", "status": "kept"}
    after = {"from_frame": 4, "until_frame": 9, "version_id": "b", "status": "adopted"}
    # The top-level outcome describes only the last segment.
    corner = {"status": "adopted", "segments": [before, after], "gaps": [[6, 7]]}
    assert camera_version(corner, 2) == "a"
    assert camera_version(corner, 5) == "b"
    assert camera_version(corner, 5, include_refits=False) is None
    for t in (4, 6, 7, 10):
        assert camera_version(corner, t) is None
    assert camera_version(corner, 8, cutoff=8) is None
    assert camera_version(dict(corner, status="rejected"), 2) is None
    for status in ("dropped", "failed_kept", "rejected", None):
        after["status"] = status
        assert camera_version(corner, 5) is None
    assert camera_version({"status": "adopted"}, 5) is None


def packet():
    return {
        "version": 1,
        "views": {v: [0, 0, 100, 80] for v in ("main", "corner_left", "corner_right")},
        "video": "hash",
        "weights": ["weights"],
        "fps": 30,
        "step": 3,
        "frames": 12,
        "roster": {"red": ["5"], "blue": []},
        "reads": [],
    }


def test_projection_uses_each_saved_pose_and_preserves_packet_indices(monkeypatch):
    src = packet()
    src["reads"] = [
        {
            "frame": t,
            "view": view,
            "team": "5",
            "color": "red",
            "text": "5",
            "confidence": 0.9,
            "p": 1,
            "box": [1, 2, 30, 24],
        }
        for t, view in [
            (6, "corner_left"),
            (3, "corner_right"),
            (6, "main"),
            (0, "corner_left"),
        ]
    ]
    poses = [
        {"from_frame": 0, "until_frame": 2, "version_id": "a", "status": "kept"},
        {"from_frame": 6, "until_frame": 9, "version_id": "b", "status": "adopted"},
    ]
    summary = {
        "fps": 10,
        "calibration_version": "main",
        "corner_calibration": {
            "corner_left": {"segments": poses},
            "corner_right": {"status": "dropped"},
        },
    }
    meta = {"summary": summary, "frames": [{"frame_num": t} for t in (0, 3, 6)]}

    def load(event, view, version, crop, *, uploads):
        x = {"main": 1, "a": 2, "b": 3}[version]
        return SimpleNamespace(crop_region=crop, image_to_field=lambda pt, z: (x, 1))

    monkeypatch.setattr(wm, "layout", lambda *_: src["views"])
    monkeypatch.setattr(wm.h, "file_hash", lambda _: src["video"])
    monkeypatch.setattr(wm, "load_camera", load)
    result = wm.project("2026test_qm1", meta, src, {"5": "red"}, None, None, 30)
    assert 3 not in result
    assert result[0][0]["xy"] == (2, 1)
    assert [(r["ref"], r["xy"]) for r in result[6]] == [(0, (3, 1)), (2, (1, 1))]


def test_supplement_rejects_stale_inputs_and_cannot_duplicate_a_standard_box():
    src = packet()
    strong = {"view": "corner_left", "box": [2, 2, 50, 25], "confidence": 0.7}
    src["reads"] = [strong]
    small = dict(strong, box=[1, 2, 50, 13])
    weak = dict(strong, confidence=0.1)
    extra = dict(
        src,
        version=2,
        corner_search=CORNER_SEARCH,
        views={k: v for k, v in src["views"].items() if k != "main"},
        reads=[strong, small, weak],
    )
    assert add_corner_reads(src, extra)["reads"] == [strong, small, weak]
    assert src["reads"] == [strong]
    for field in (
        "version",
        "video",
        "weights",
        "fps",
        "step",
        "frames",
        "views",
        "roster",
        "corner_search",
    ):
        with pytest.raises(ValueError):
            add_corner_reads(src, dict(extra, **{field: None}))
    with pytest.raises(ValueError, match="search limits"):
        add_corner_reads(src, dict(extra, reads=[dict(small, confidence=0.001)]))
    with pytest.raises(ValueError, match="corner panel"):
        add_corner_reads(src, dict(extra, reads=[dict(small, view="main")]))


def test_weak_decodes_require_two_other_reachable_frames_in_one_view_and_period():
    r = {
        "team": "5",
        "view": "corner_left",
        "epoch": "a",
        "exact": False,
        "ref": 4,
        "xy": (2, 3),
        "confidence": 0.15,
    }

    def match(q, ranges=((0, 12),)):
        rows = {0: [r, r], 3: [r], 6: [q]}
        return recover_corners(rows, 4, 30, ranges)[3]

    assert match(r) == [r]
    for q in (
        dict(r, team="4"),
        dict(r, view="corner_right"),
        dict(r, epoch="b"),
        dict(r, xy=(5, 3)),
    ):
        assert not match(q)
    assert not match(r, ((0, 3), (6, 12)))
    strong = dict(r, ref=0, team=None)
    exact = dict(r, exact=True)
    assert recover_corners({0: [exact, r]}, 4, 30, [(0, 12)])[0] == [exact]
    assert recover_corners({0: [exact, strong]}, 4, 30, [(0, 12)])[0] == [strong]
    assert not recover_corners({0: [dict(r, team=None)]}, 4, 30, [(0, 12)])[0]


def test_estimate_only_yields_to_a_nearby_measured_exact_match():
    seen = {"state": "visible", "team_number": "5", "field_pos": (2, 3)}
    ghost = {"state": "estimated", "team_number": "6", "field_pos": (2.2, 3)}
    far = dict(ghost, team_number="7", field_pos=(3, 3))
    frame = {"robots": [seen, ghost, far]}
    read = {"team": "5", "exact": True, "xy": (2, 3.2)}
    for q in (dict(read, team="6"), dict(read, exact=False), dict(read, xy=(2, 5))):
        remove_overlapping_estimates(frame, [q])
        assert frame["robots"] == [seen, ghost, far]
    remove_overlapping_estimates(frame, [read])
    assert frame["robots"] == [seen, far]
