"""Detector coverage may provide positions without providing new names."""

from math import nextafter
from types import SimpleNamespace

import pytest

from scripts.hindsight_panels import COVERAGE_SEARCH, coverage_packet
from web.field.hindsight import coverage as c
from web.field.hindsight.panels import project_frames


def read(t, **changes):
    return {
        "frame": t,
        "view": "main",
        "epoch": "a",
        "confidence": 0.7,
        "team": "5",
        "color": "red",
        "exact": True,
        "xy": (2, 3),
        "ref": t,
        "box": [10, 10, 30, 30],
        "text": "5",
        "p": 1,
        **changes,
    }


def body(t, **changes):
    return read(
        t, body=[10, 10, 30, 30], team=None, exact=False, color="unknown", **changes
    )


def test_scan_grid_can_restart_at_different_offsets_without_retiming():
    base = {
        "video": "hash",
        "weights": ["a", "b"],
        "views": {"main": [0, 0, 40, 40]},
        "version": 1,
        "frames": 12,
        "step": 3,
        "roster": {"red": ["5"], "blue": []},
        "fps": 59.716,
        "reads": [],
    }
    times = [1, 4, 9]
    extra = dict(
        base,
        version=3,
        sampled_frames=times,
        coverage_search=COVERAGE_SEARCH,
        robot_weights="model",
        reads=[read(1), dict(body(4), body=True), read(9)],
    )
    camera = SimpleNamespace(
        crop_region=base["views"]["main"],
        image_to_field=lambda pt, z: (pt[0] / 10, pt[1] / 10),
    )
    meta = {
        "fps": nextafter(base["fps"], 60),
        "skip": 3,
        "video_sha256": "hash",
        "roster": {"5": "red"},
    }

    def project(packet):
        return project_frames(
            meta, [{"frame_num": t} for t in times], packet, {"main": camera}
        )

    projected = project(coverage_packet(base, extra, times))
    assert list(projected) == times
    assert projected[1][0]["xy"] == (2, 2)
    assert projected[4][0]["xy"] == (2, 2.8)
    assert projected[4][0]["body"] == [10, 10, 30, 30]
    assert projected[4][0]["team"] is None
    with pytest.raises(ValueError, match="invalid panel observation"):
        project(dict(base, reads=[read(1)]))
    with pytest.raises(ValueError, match="panel inputs"):
        project(dict(base, fps=59.717))
    for key, value in [
        ("version", 1),
        ("video", "other"),
        ("weights", []),
        ("views", {}),
        ("step", 6),
        ("sampled_frames", [0, 3, 9]),
        ("roster", {}),
        ("coverage_search", {}),
        ("fps", 60),
        ("frames", 10),
        ("robot_weights", None),
        ("reads", [read(3)]),
        ("reads", [read(4, body=True)]),
        ("reads", [read(4, confidence=0.009)]),
        ("reads", [read(4, box=[1, 1, 4, 8])]),
    ]:
        with pytest.raises(ValueError):
            coverage_packet(base, dict(extra, **{key: value}), times)


def test_weak_box_needs_two_other_frames_and_consistent_support():
    row = read(3, team=None, exact=False)

    def check(q, period=(0, 10)):
        return c.supported_bumper(
            row, 3, period, 30, {0: [read(0)] * 2, 3: [read(3)], 6: [q]}
        )

    assert check(read(6))
    assert not check(read(6), (0, 3))
    for change in (
        {"color": "blue"},
        {"team": "6"},
        {"view": "other"},
        {"epoch": "b"},
        {"xy": (4, 4)},
    ):
        assert not check(read(6, **change))


def test_chain_cannot_change_camera_or_jump_or_vote_twice_per_image():
    def chains(last):
        return list(
            c.body_chains([0, 3, 6], {0: [body(0)] * 2, 3: [body(3)], 6: [last]}, 30)
        )

    assert list(map(len, chains(body(6)))) == [3]
    for q in (
        body(6, epoch="b"),
        body(6, view="corner_left"),
        body(6, xy=(4, 5)),
        dict(body(6), body=[25, 25, 40, 40]),
    ):
        assert sorted(map(len, chains(q))) == [1, 2]
    assert len(list(c.body_chains([0, 15], {0: [body(0)], 15: [body(15)]}, 30))) == 2


def test_body_support_rejects_conflicts_and_cannot_cross_a_gap_between_periods():
    chain = [(t, body(t)) for t in (6, 9, 12)]
    before = {0: [read(0)], 3: [read(3)]}
    assert c.anchor(chain, before, (0, 12), 30) == "5"
    assert c.anchor(chain, before, (6, 12), 30) is None
    assert c.anchor(chain, {3: [read(3)] * 2}, (0, 12), 30) is None
    inside = {6: [read(6)], 9: [read(9)]}
    assert c.anchor(chain, inside, (0, 12), 30) == "5"
    assert c.anchor(chain, {**inside, 12: [read(12, team="6")]}, (0, 12), 30) is None
    assert c.anchor(chain[:2], inside, (0, 12), 30) is None
    low = [(t, dict(q, confidence=0.1)) for t, q in chain]
    assert c.anchor(low, inside, (0, 12), 30) is None


def test_recovery_only_adds_fresh_measurements_and_preserves_native_priority():
    times = [0, 3, 6, 9, 12, 15, 18]
    meta = {
        "frames": [{"frame_num": t, "robots": []} for t in times],
        "summary": {"processing_ranges": [[0, 18]], "output_center_push": {}},
    }
    trace = [{"frame": t, "fused": [], "det_to_slot": {}} for t in times]
    trace[-1]["fused"].append({"pos": (2, 3), "color": "red"})
    native = {0: [read(0)], 3: [read(3)]}
    extra = {
        0: [read(0, confidence=0.99)],
        6: [read(6, team=None, exact=False)],
        9: [body(9)],
        12: [body(12)],
        18: [body(18)],
    }
    rows = c.recover_coverage(meta, trace, {"5": "red"}, 30, native, extra, 100)
    assert rows[0] == [read(0)] and native[0] == [read(0)]
    assert rows[15] == rows[18] == []
    for t in (6, 9, 12):
        (q,) = rows[t]
        assert q["ref"] == 100 + t and q["color"] == "red"
        assert q["team"] is None and not q["exact"]
    assert extra[9][0]["color"] == "unknown"


def test_a_nonexact_accepted_read_already_accounts_for_the_body():
    times = [0, 3, 6]
    meta = {
        "frames": [{"frame_num": t, "robots": []} for t in times],
        "summary": {"processing_ranges": [[0, 6]], "output_center_push": {}},
    }
    trace = [{"frame": t, "fused": [], "det_to_slot": {}} for t in times]
    native = {0: [read(0)], 3: [read(3)], 6: [read(6, exact=False, xy=(2, 3.8))]}
    rows = c.recover_coverage(
        meta, trace, {"5": "red"}, 30, native, {t: [body(t)] for t in times}, 100
    )
    assert rows == native
