"""Detached camera, crop and geometry recovery invariants."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts import whole_match_crops as crops
from scripts import whole_match_geometry as geo
from scripts.hindsight_panel_archive import camera_version
from web.field.hindsight.whole_match import Observation


def test_epoch_gap_and_immutable_capture():
    original = {
        "summary": {"corner_calibration": {"corner_right": {"status": "dropped"}}}
    }
    segments = [
        {"from_frame": a, "until_frame": b, "version_id": s, "status": "adopted"}
        for a, b, s in [(2, 7, "a"), (11, 15, "b")]
    ]
    doc = {
        "match": "m",
        "video": "video",
        "cameras": {"corner_right": {"segments": segments}},
    }
    updated = geo.with_epochs(original, doc, "m", "video")
    view = updated["summary"]["corner_calibration"]["corner_right"]
    assert [camera_version(view, i) for i in (1, 2, 7, 8, 10, 11, 15, 16)] == [
        None,
        "a",
        "a",
        None,
        None,
        "b",
        "b",
        None,
    ]
    assert original["summary"]["corner_calibration"]["corner_right"] == {
        "status": "dropped"
    }
    with pytest.raises(ValueError):
        geo.with_epochs(original, doc, "m", "other")
    segments[1]["from_frame"] = 7
    with pytest.raises(ValueError):
        geo.with_epochs(original, doc, "m", "video")


@pytest.mark.parametrize(
    "failure", ["none", "color", "fork", "reversed", "near", "far", "weak", "digit"]
)
def test_association_uses_view_ray_and_rejects_distractors(failure):
    camera = SimpleNamespace(camera_center=(0.0, 0.0, 1.0))
    node = Observation((2.0, 0.0), "fused/0", "red")
    nodes = [node]
    read = {
        "xy": (1.4, 0.0),
        "exact": True,
        "confidence": 0.9,
        "p": 0.95,
        "color": "red",
        "team": "12",
    }
    if failure == "color":
        node.color = "blue"
    if failure == "fork":
        nodes.append(Observation((1.5, 0.7), "fused/1", "red"))
    if failure == "reversed":
        camera.camera_center = (5.0, 0.0, 1.0)
    if failure == "near":
        read["xy"] = (1.7, 0.0)
    if failure == "far":
        read["xy"] = (1.0, 0.0)
    if failure == "weak":
        read["exact"] = False
    if failure == "digit":
        node.reads.append({"team": "34"})
    point, _ = geo.corrected_point(read, node, nodes, camera, 0.35)
    if failure == "none":
        assert point == pytest.approx((1.75, 0.0))
    else:
        assert point is None


def test_retry_protects_existing_exact_and_requires_two_alternatives():
    x = {"text": "18", "team": "12", "p": 0.89, "confidence": 0.77}
    q = {"text": "12", "team": "12", "p": 0.98}
    packet = {"reads": [x]}
    trial = {"ref": 0, "tight": q, "native": dict(q, p=0.96)}
    result = crops.adapted(packet, [trial])
    assert result["reads"] == [dict(x, text="12", p=0.96)] and x["text"] == "18"
    for bad in [dict(q, p=0.94), dict(q, text="13"), dict(q, team="13")]:
        assert crops.choose(x, q, bad) == x
    assert not crops.retryable(dict(x, text="12"))
    assert not crops.retryable(dict(x, team=None))
    with pytest.raises(ValueError):
        crops.adapted(packet, [trial, trial])


def fake():
    return {
        "summary": {"processing_ranges": [[0, 3]]},
        "participation": {
            "teams": {
                t: {"state": "moving", "intervals": [], "measured": 0}
                for t in ("12", "34")
            }
        },
        "frames": [{"frame_num": i, "robots": []} for i in range(4)],
    }


def robot(t, x):
    return {
        "team_number": t,
        "slot": t,
        "state": "visible",
        "source": "fused/" + t,
        "field_pos": [x, 3.0],
    }


@pytest.mark.parametrize(
    "reason",
    [
        "ok",
        "unknown",
        "stationary",
        "occupied",
        "collision",
        "conflicting",
        "gap",
        "estimated",
        "restored",
    ],
)
def test_frozen_overlay(reason):
    base = fake()
    base["frames"][0]["robots"] = [robot("12", 1.0)]
    trial = deepcopy(base)
    trial["frames"][0]["robots"][0]["field_pos"] = [7.0, 1.0]
    row = robot("12", 1.1)
    trial["frames"][1]["robots"] = [row]
    if reason == "unknown":
        base["participation"]["teams"]["12"]["state"] = "unknown"
    if reason == "stationary":
        trial["participation"]["teams"]["12"]["intervals"] = [
            {"state": "stationary", "start": 1, "end": 2}
        ]
    if reason == "occupied":
        base["frames"][1]["robots"] = [dict(robot("34", 3.0), source=row["source"])]
    if reason == "collision":
        base["frames"][1]["robots"] = [robot("34", 1.4)]
    if reason == "conflicting":
        trial["frames"][1]["robots"].append(robot("34", 1.4))
    if reason == "gap":
        row["field_pos"] = [6.0, 3.0]
    if reason == "estimated":
        row["state"] = "estimated"
    if reason == "restored":
        row["source"] = "panel/0"
    original = deepcopy(base)
    result = geo.guarded(base, trial, 10, ["right"], {"reads": [{"view": "right"}]})
    assert result["recovery"]["added"] == int(reason == "ok")
    assert original == base and base["frames"][0] == result["frames"][0]
