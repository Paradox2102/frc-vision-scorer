"""Whole-match positions, identities, scoring and video share a source clock."""

import gzip
import json

import pytest

from web.field.final_label_remap import FinalLabels, remap_launch_timeline
from web.field.hindsight.delivery import build, remap_draw
from web.scouting.export import match_row
from web.scouting.loader import build_match

ROSTER = {"9": "red", "7": "red", "5": "red", "44": "blue", "11": "blue", "22": "blue"}
PERIODS = [dict(label="auto", start_frame=30, end_frame=230, true_start_frame=30,
                start_seconds=20, end_seconds=0)]


def inputs():
    # The first robot wasn't assigned a live track until the second frame.
    # Then the live tracker gave it both the wrong slot and the wrong name.
    old = dict(slot="B1", team_number="44", field_pos=[2, 3], alliance="blue",
               confirmed=True, state="visible", det_conf=0.96)
    robot = dict(slot="path/11/0", team_number="11", field_pos=[2, 3],
                 alliance="blue", state="visible", source="fused/0")
    frames, paths, trace = [], [], []
    for i, fn in enumerate(range(30, 34)):
        frames.append(dict(frame_num=fn, robots=[old] if i else []))
        row = dict(robot, state="estimated", source=None) if i == 2 else robot
        paths.append(dict(frame_num=fn, robots=[row] if i != 3 else []))
        trace.append(dict(frame=fn, fused=[dict(pos=[1.3, 3])],
                          det_to_slot={"0": 0} if i == 1 else {}))
    events = [dict(frame_num=i, slot="B1", alliance="blue", team_number="44")
              for i in (1, 3)]
    return frames, events, paths, trace, ROSTER, PERIODS, 10


def test_join_removes_stale_rows_and_reassigns_credits_and_review():
    delivery = build(*inputs())
    r, = delivery.frames[1]["robots"]
    assert (r["slot"], r["tracking_slot"], r["path_segment"]) == ("B2", "B1", "path/11/0")
    assert r["det_conf"] == 0.96 and not r["confirmed"]
    assert [f["robots"][0]["scores"] for f in delivery.frames[:3]] == [0, 1, 1]
    assert delivery.frames[3]["robots"] == []
    ev, missing = delivery.events
    assert (ev["slot"], ev["team_number"], ev["frame_num"]) == ("B2", "11", 31)
    assert missing["team_number"] is None and missing["slot"] is None
    assert [r["scores"] for r in delivery.robots] == [0, 1, 0, 0, 0, 0]
    assert [s["source"] for s in delivery.segments[1]] == ["whole_match", "whole_match_estimated"]
    crop = dict(frame=31, tracking_slot="B1", quality=1.0)
    assert delivery.review_crops({77: [crop, dict(crop, frame=33)]}) == {1: [crop]}
    assert [p["frame_num"] for p in delivery.auto["B2"]] == [30, 31, 32]


def test_ball_and_launch_remap_use_solved_name_and_raw_detector_position():
    delivery = build(*inputs())
    labels = FinalLabels(delivery.fuel_frames, 10, ROSTER, solved=True)
    assert labels.resolve("44", 3.1, 1.3, 3, "blue") == "11"
    assert labels.resolve("44", 3.1, 7, 3, "blue") == "B?"
    assert labels.resolve("9", 3.1, 1.3, 3, "red") == "R?"
    state = dict(robot="44", x=1.3, y=3, alliance="blue")
    tl = [(0.1, {"44": state, "22": dict(state, x=1.5), "9": dict(state, x=7)})]
    assert remap_launch_timeline(tl, [3.1], labels) == ([(0.1, {"11": state})], 1)
    assert state["robot"] == "11"
    assert tl[0][1]["22"]["robot"] == tl[0][1]["9"]["robot"] == "B?"


def test_export_includes_recovered_points_and_ignores_live_auto_votes():
    delivery = build(*inputs())
    summary = dict(path_source="whole_match", periods=PERIODS,
                   autonomous_paths={"B2": [dict(frame_num=31, field_pos=[13, 1])]})
    lineup = {"alliances": {"red": [9, 7, 5], "blue": [44, 11, 22]}}
    md, error = build_match("2026cur", "2026cur_qm8", {"id": "test"},
                            dict(frames=delivery.frames, summary=summary), False, lineup, 2026)
    assert md, error
    assert [s.frame_num for s in md.teams[11].auto_path] == [30, 31, 32]
    export = match_row(md, None)
    assert export["path_source"] == "whole_match"
    rows = {r["team_number"]: r["path"] for r in export["robots"]}
    assert rows[11]["frame"] == [30, 31, 32] and rows[11]["x"] == [2, 2, 2]
    assert rows[44]["n_points"] == 0


def test_remap_draw_keeps_box_and_mask_together_and_rebuilds_radar(tmp_path):
    path = tmp_path / "draw.jsonl.gz"
    frames = build(*inputs()).frames
    entry = dict(slot="B1", slot_id=0, score=1, box=[2, 3, 11, 22], mask_poly=[[2, 3]])
    def record(fn):
        with gzip.open(path, "wt") as f:
            for i in (1, 3):
                f.write(json.dumps(dict(i=i, frame_num=fn+i, main=[entry], corners={"left": [entry]})) + "\n")

    record(30)
    remap_draw(tmp_path, frames)
    with gzip.open(path) as f:
        first, last = map(json.loads, f)
    assert first["main"] == first["corners"]["left"]
    assert first["main"][0] == dict(entry, slot="B2", slot_id=1, score=1, alliance="blue")
    assert first["radar"][0]["pos"] == [2, 3]
    assert last["main"] == last["radar"] == []
    record(33)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="disagree"):
        remap_draw(tmp_path, frames)
    assert path.read_bytes() == before
    args = inputs()
    args[3][0]["frame"] += 1
    with pytest.raises(ValueError, match="clocks"):
        build(*args)
