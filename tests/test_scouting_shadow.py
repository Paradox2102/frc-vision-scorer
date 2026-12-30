"""Synthetic receipts and frame data. No model, database or video access."""

from copy import deepcopy

import pytest

from scripts.scouting_shadow import compare, totals, verify_stage


def fixture():
    roster = {"red": ["1", "2", "3"], "blue": ["4", "5", "6"]}
    teams = {t: side for side in roster for t in roster[side]}
    summary = {
        "periods": [
            {
                "label": "auto",
                "start_frame": 0,
                "true_start_frame": 0,
                "end_frame": 200,
                "start_seconds": 20,
                "end_seconds": 0,
            }
        ],
        "processing_ranges": [[0, 199]],
        "fps": 10,
    }
    manifest = {
        "schema": "hindsight.capture.1",
        "match": "2026test_qm1",
        "id": "local",
        "skip": 1,
        "fps": 10,
        "roster": teams,
        "summary": deepcopy(summary),
    }
    meta = {"summary": deepcopy(summary), "frames": []}
    obj = {
        "participation": {
            "version": 2,
            "teams": {t: {"state": "moving" if t == "4" else "unknown"} for t in teams},
        },
        "summary": summary,
        "frames": [],
    }
    anchors = {"4": {}}
    for i in range(200):
        robot = {
            "team_number": "4",
            "field_pos": [1 + i * 0.06, 2],
            "alliance": "blue",
            "state": "visible",
            "source": "fused/0",
            "slot": "path/4/0",
        }
        meta["frames"].append(
            {"frame_num": i, "robots": [dict(robot, confirmed=False, slot="B1")]}
        )
        obj["frames"].append({"frame_num": i, "robots": [robot]})
        if i % 10 == 0 or i == 199:
            anchors["4"][str(i)] = {"frame": i, "origin": 0, "p": 0.99}
    return manifest["match"], meta, manifest, roster, obj, anchors


def test_supported_motion_without_mutation():
    data = fixture()
    saved = deepcopy(data)
    out = compare(*data)
    assert data == saved
    assert out["before"]["4"]["evidence"]["observed_s"] == 0
    assert out["after"]["4"]["evidence"]["observed_s"] > 19
    assert totals([out])["new_inactivity"] == 0
    assert out["after"]["5"]["phases"]["auto"]["performance"] is None


@pytest.mark.parametrize(
    "fault",
    [
        "team",
        "clock",
        "grid",
        "roster",
        "unknown",
        "quality",
        "version",
        "anchor",
        "match",
        "fps",
    ],
)
def test_reject(fault):
    data = fixture()
    _, meta, manifest, roster, obj, anchors = data
    if fault == "team":
        obj["frames"][1]["robots"] *= 2
    if fault == "clock":
        meta["summary"]["periods"][0]["end_frame"] += 1
    if fault == "grid":
        obj["frames"][1]["frame_num"] += 1
    if fault == "roster":
        roster["blue"][0] = "7"
    if fault == "unknown":
        obj["participation"]["teams"]["4"]["state"] = "unknown"
    if fault == "quality":
        anchors["4"]["0"]["p"] = 0.45
    if fault == "version":
        obj["participation"]["version"] = 1
    if fault == "anchor":
        anchors["4"]["0"]["frame"] = 1
    if fault == "match":
        manifest["match"] = "2026other_qm1"
    if fault == "fps":
        manifest["fps"] = 30
    with pytest.raises(ValueError):
        compare(*data)


@pytest.mark.parametrize(
    "fault",
    [
        "gap",
        "estimate",
        "switch",
        "jump",
        "conflict",
        "other_body",
        "baseline_owner",
        "single",
    ],
)
def test_breaks_do_not_bridge(fault):
    data = fixture()
    _, meta, _, _, obj, anchors = data
    anchors["4"] = {k: v for k, v in anchors["4"].items() if int(k) <= 10}
    rows = obj["frames"][5]["robots"]
    if fault == "gap":
        rows.clear()
    if fault == "estimate":
        rows[0]["state"] = "estimated"
    if fault == "switch":
        rows[0]["slot"] = "path/4/5"
    if fault == "jump":
        rows[0]["field_pos"] = [9, 1]
    if fault == "conflict":
        anchors["5"] = {"5": {"frame": 5, "origin": 0, "p": 0.99}}
    if fault == "other_body":
        anchors["4"]["5"] = {"frame": 5, "origin": 1, "p": 0.99}
    if fault == "baseline_owner":
        meta["frames"][5]["robots"][0].update(team_number="5", confirmed=True)
    if fault == "single":
        del anchors["4"]["10"]
    assert compare(*data)["after"]["4"]["evidence"]["measured_s"] == 0


def test_stationary_alert_is_visible_and_old_measurements_win():
    data = fixture()
    for i, f in enumerate(data[4]["frames"]):
        f["robots"][0]["field_pos"] = [1 + i % 3 * 0.01, 2]
    data[4]["participation"]["teams"]["4"]["state"] = "stationary"
    assert totals([compare(*data)])["new_inactivity"] == 1
    for f in data[1]["frames"]:
        f["robots"][0]["confirmed"] = True
    out = compare(*data)
    assert out["before"] == out["after"]


def test_missing_or_stale_receipt_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_stage(tmp_path, "a", lambda _: {})
    (tmp_path / "receipt-stage.json").write_text(
        '{"identity":"a","files":{"paths":"old"}}'
    )
    with pytest.raises(ValueError):
        verify_stage(tmp_path, "a", lambda _: {"paths": "new"})
    with pytest.raises(ValueError):
        verify_stage(tmp_path, "b", lambda _: {"paths": "old"})


def paired_fixture():
    data = fixture()
    match, meta, manifest, _, obj, _ = data
    manifest["fingerprint"] = "fixture"
    for summary in [meta["summary"], obj["summary"], manifest["summary"]]:
        summary["periods"].append(
            {
                "label": "teleop",
                "start_frame": 200,
                "end_frame": 1600,
                "start_seconds": 140,
                "end_seconds": 0,
                "true_start_frame": 200,
            }
        )
        summary.update(processing_ranges=[[0, 1600]], frame_count=1601)
    for src in (meta, obj):
        src["frames"].extend({"frame_num": i, "robots": []} for i in range(200, 1601))
    docs = [
        {
            "team": "4",
            "match_key": match,
            "alliance": "blue",
            "video": {"fingerprint": "fixture", "fps": 10},
            "match_t0_frame": 0,
            "keyframes": [
                {"frame": i, "state": "visible", "field_xy": [1 + i * 0.06, 2]}
                for i in range(200)
            ],
        }
    ]
    return data, docs


def test_paired_evaluation_keeps_same_denominator_and_catches_wrong_team():
    data, docs = paired_fixture()
    out = compare(*data, docs=docs)["strict_truth"]
    arms = out["arms"]
    assert len({r["samples"] for r in arms.values()}) == 1
    assert arms["measured"]["right"] == 0 and arms["shadow_speed"]["right"] > 50
    assert arms["shadow_speed"]["new_wrong"] == []
    assert arms["shadow_speed"]["teams"]["4"]["first_named"][1] == "4"
    assert arms["shadow_speed"]["teams"]["4"]["last_named"][1] == "4"
    docs[0]["team"] = "5"
    arms = compare(*data, docs=docs)["strict_truth"]["arms"]
    assert arms["shadow"]["wrong"] > 50
    assert len(arms["shadow"]["new_wrong"]) == arms["shadow"]["wrong"]


@pytest.mark.parametrize("fault", ["source", "fps", "clock", "alliance", "simulation"])
def test_strict_human_pairing_rejects_mismatch(fault):
    data, docs = paired_fixture()
    if fault == "source":
        docs[0]["video"]["fingerprint"] = "other"
    if fault == "fps":
        docs[0]["video"]["fps"] = 9.9
    if fault == "clock":
        docs[0]["match_t0_frame"] = 1
    if fault == "alliance":
        docs[0]["alliance"] = "red"
    if fault == "simulation":
        docs[0]["source"] = {"kind": "manta_sim_truth"}
    with pytest.raises(ValueError):
        compare(*data, docs=docs)


def diagnostic_fixture():
    data, docs = paired_fixture()
    info = {
        "fingerprint": "fixture",
        "fps": 10,
        "width": 1920,
        "height": 1080,
        "frame_count": 1601,
    }
    docs[0].update(
        event_key="2026test",
        video={**info, "name": "original.mp4", "fingerprint": "other"},
    )
    for key in docs[0]["keyframes"]:
        key["uv"] = [0.4, 0.5]
    return data, docs, info


def test_clock_diagnostic_never_counts_as_strict_evidence():
    data, docs, info = diagnostic_fixture()
    with pytest.raises(ValueError):
        compare(*data, docs=docs)
    with pytest.raises(ValueError):
        compare(*data, docs=docs, diagnostic=(docs, info))
    out = compare(*data, diagnostic=(docs, info))
    assert out["strict_truth"] is None
    result = out["clock_diagnostic"]
    assert result["mode"] == "exploratory_clock_only"
    assert "fingerprint" in result["strict_rejection"]
    assert len({a["samples"] for a in result["arms"].values()}) == 1
    assert result["arms"]["shadow_speed"]["right"] > 50


@pytest.mark.parametrize(
    "field,value",
    [
        ("fps", 11),
        ("frame_count", 1600),
        ("width", 720),
        ("fingerprint", "fixture"),
        ("match_t0_frame", 1),
        ("alliance", "red"),
        ("match_key", "2026test_qm2"),
        ("source", {"kind": "manta_sim_truth"}),
    ],
)
def test_clock_diagnostic_rejects_unpaired_sources(field, value):
    data, docs, info = diagnostic_fixture()
    target = docs[0]["video"] if field in info else docs[0]
    target[field] = value
    with pytest.raises(ValueError):
        compare(*data, diagnostic=(docs, info))


def test_cloud_export_checks_delivered_grid_finalization_and_sidecar():
    from scripts.scouting_capture import validate_export

    match, meta, m, roster, *_ = fixture()
    job = {"status": "done", "wall_final_s": 12}
    args = [{"match": match}, m, job, roster, meta["frames"], meta["frames"]]
    teams, grid = validate_export(*args)
    assert teams == roster and grid[0] == 0
    for i, replacement in [
        (2, {"status": "done"}),
        (3, {"red": roster["blue"], "blue": roster["red"]}),
        (5, meta["frames"][1:]),
    ]:
        bad = args.copy()
        bad[i] = replacement
        with pytest.raises(ValueError):
            validate_export(*bad)


def test_main_panel_solver_coordinates_match_saved_json():
    import numpy as np

    data = fixture()
    expected = compare(*data)
    for frame in data[4]["frames"]:
        robot = frame["robots"][0]
        robot["field_pos"] = [np.float64(x) for x in robot["field_pos"]]
    result = compare(*data)
    assert (
        result["after"]["4"]["added_frames"] == result["selection"]["bracketed"] == 200
    )
    assert expected == result
