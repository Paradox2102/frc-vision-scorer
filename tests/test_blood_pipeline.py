"""Integration tests for the scorer ABI that need no model weights or server."""

import asyncio
import ctypes
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from web import native
from web.field.fuel_launch import extract_volleys
from web.field.hindsight.whole_match import optimize
from web.field.score_attribution import _summarize_ball_window
from web.field.smoother import rts_smooth_segment


def test_abi_layout_and_rejection_are_observable():
    assert ctypes.sizeof(native.Query) == 104
    assert ctypes.sizeof(native.Decision) == 24
    native.begin()
    with pytest.raises(RuntimeError, match="Blood schedule"):
        native.call("schedule", [0, 0, 3], 4)
    assert native.schedule([(5, 9)], 2) == [5, 7, 9]
    assert native.report() == {
        "name": "blood",
        "sha256": hashlib.sha256(native.LIBRARY.read_bytes()).hexdigest(),
        "calls": {"schedule": 1, "errors": 1},
    }


def test_interleaved_jobs_have_distinct_counters():
    async def run(n):
        native.begin()
        for _ in range(n):
            await asyncio.sleep(0)
            await asyncio.to_thread(native.schedule, [(0, 5)], 2)
        return native.report()["calls"]

    async def together():
        return await asyncio.gather(run(3), run(7))

    assert asyncio.run(together()) == [{"schedule": 3}, {"schedule": 7}]


def test_control_requests_respect_queue_and_terminal_states():
    job = SimpleNamespace(status="queued", _stopped=False, _paused=False)
    assert native.job_action(job, acquired=False) == 3
    assert native.job_action(job, acquired=False, connected=False) == 4
    assert native.job_action(job, 1) == 1 and job._paused
    assert native.job_action(job, 2) == 0 and not job._paused
    assert native.job_action(job, 3) == 2 and job._stopped
    job.status = "completed"
    assert native.job_action(job, 1) == 5 and not job._paused
    assert native.call("retention", [2, 1, 0, 1, 0, 1], 5) == [1, 0, 0, 0, 0]


def test_frame_plan_controls_gap_reset_ocr_and_true_start():
    native.begin()
    frames = native.schedule([(9, 36), (60, 66)], 3)
    rows = np.array(
        native.call("frames", [9, 3, 5, 4, 12, 20, *frames], (66 - 9 + 1) * 5)
    ).reshape(-1, 5)
    selected = np.flatnonzero(rows[:, 0] != 2)
    assert (selected + 9).tolist() == frames
    assert (np.flatnonzero(rows[:, 0] == 4) + 9).tolist() == [60]
    assert (np.flatnonzero(rows[:, 2]) + 9).tolist() == [60]
    assert (np.flatnonzero(rows[:, 3]) + 9).tolist() == frames[::4]
    assert (np.flatnonzero(rows[:, 4]) + 9).tolist() == [12, 15, 18]
    assert rows[58 - 9, 1] and rows[59 - 9, 1] and not rows[57 - 9, 1]
    assert native.finalization(True, False) == [1, 2, 3, 4, 0, 6, 7]
    assert native.finalization(False, True) == [0, 2, 3, 4, 5, 6, 7]


def test_goal_direction_cooldown_and_alliance_cap():
    rules = [640, 8, 3, 10, 25, 2, 15, 1, 0]
    hub = [400, 350, 10, 450, 100, 0]
    positions = [
        0,
        470,
        40,
        1,
        390,
        40,
        0,
        320,
        40,
        1,
        390,
        40,
        0,
        315,
        40,
        1,
        395,
        40,
        0,
        318,
        80,
        1,
        398,
        80,
        0,
        320,
        10,
        1,
        370,
        10,
    ]
    assert native.call("goals", [*rules, *hub, *positions], 5) == [0, 1, -1, 1, 0]
    assert native.call("correct", [11, 5, 10, 7], 3) == [2, 5, 4]


def test_origin_uses_history_at_launch_and_alliance_preference():
    launch = [10, 20, 20, 22, 20]
    teammate = [1, 100, 100, 2, 2, 90, 80, 10, 24, 20]
    opponent = [0, 23, 20, 0]
    assert native.call("origin", [*launch, *opponent, *teammate]) == [1]


def test_volleys_split_by_action_and_mirror_red_positions():
    states = [
        (
            t,
            {
                "A": {
                    "action": action,
                    "shoot_score": 0.8,
                    "pass_score": 0.7,
                    "t_lag_s": 0.1,
                    "x": 15.0,
                    "y": 3.0,
                    "alliance": "red",
                    "target": [11, 3],
                }
            },
        )
        for t, action in [
            (0, "shooting"),
            (0.5, "shooting"),
            (0.6, "passing"),
            (1, "passing"),
        ]
    ]
    shot, feed = extract_volleys(states, field_dims=(16, 8))
    assert (shot["action"], feed["action"]) == ("shooting", "passing")
    assert shot["mean_pos_alliance"] == [1, 5]
    assert shot["mean_dist_to_target_m"] == 4
    assert shot["t_start"] == 0 and shot["t_end"] == 0.5
    assert feed["t_start"] == 0.5 and feed["t_end"] == 0.9


def test_ambiguous_balls_count_toward_total_only():
    events = [
        {
            "t_launch": t,
            "robot": r,
            "hub_bound": True,
            "alliance": "red",
            "mult": m,
            "ambiguous": ambiguous,
        }
        for t, r, m, ambiguous in [
            (0, "a", 2, False),
            (0.5, "b", 1, True),
            (1, None, 2, False),
            (2, "b", 9, False),
        ]
    ]
    summary = _summarize_ball_window(
        events, [(0, {"red": 3}), (0.5, {"red": 1})], 0, 1, "red"
    )
    assert summary == {
        "clean_by_r": {"a": 2},
        "all_by_r": {"a": 2, "b": 1},
        "total_hub_balls": 5,
        "unattr_hub_balls": 2,
        "ambiguity_frac": 0.6,
        "mean_balls_in_air": 2,
        "peak_balls_in_air": 3,
    }


def test_smoother_uses_future_evidence_but_trims_trailing_coast():
    records = [
        {"frame_num": i, "z": z, "dt": 0.1, "r_scale": 1}
        for i, z in enumerate([(1, 4), None, (2, 4), None])
    ]
    result = rts_smooth_segment(records)
    assert len(result) == 3
    assert result[1]["pos"] == pytest.approx((1.5, 4.0), abs=0.001)
    assert not result[1]["measured"]


def test_native_conflict_pass_cannot_assign_one_measurement_twice():
    times = np.repeat(np.arange(5) * 0.1, 2)
    xy = np.tile([[1.0, 3.0], [1.0, 4.0]], (5, 1))
    score = np.tile([[2.0, 2.0], [1.0, 1.5]], (5, 1))
    native.begin()
    chosen = optimize(times, xy, np.arange(0, 11, 2), score)
    assert (chosen.sum(axis=1) == 1).all()
    assert native.report()["calls"] == {"optimize": 1}


def test_scouting_rejects_incomplete_rows_and_recovers():
    from web.scouting.compute import batch

    with pytest.raises(RuntimeError, match="Blood scouting samples"):
        batch("samples", (0.5, 0.6, 0.3), ([0.0], [1.0]), 4)
    result = batch("samples", (0.5, 0.6, 0.3), ([0.0], [0.1], [1.0], [2.0], [0]), 4)
    np.testing.assert_array_equal(result, [0, 0, 0, 0])


def test_position_comparison_preserves_duplicate_slots():
    from benchmarks.languages.decisions import compare_positions

    a, b = [{"slot": "B1", "field_pos": [x, 1.0]} for x in [1.0, 2.0]]
    frames = [[{"robots": [a, b]}], [{"robots": [b, b]}]]
    assert compare_positions(frames) == {"pairs": 2, "unpaired": 0, "max_delta_m": 1.0}


def test_evaluation_lineup_requires_six_unique_event_teams(tmp_path):
    import json

    from benchmarks.languages.pipeline import lineup

    event = tmp_path / "event.json"
    teams = {
        "red": {"team_keys": ["frc1", "frc2", "frc3"]},
        "blue": {"team_keys": ["frc4", "frc5", "frc3"]},
    }
    fixture = {"matches": [{"key": "2026abc_qm2", "alliances": teams}]}
    event.write_text(json.dumps(fixture))
    with pytest.raises(ValueError, match="roster"):
        lineup(event, "2026abc_qm2")
    teams["blue"]["team_keys"][2] = "frc6"
    event.write_text(json.dumps(fixture))
    assert lineup(event, "2026abc_qm2") == {"red": [1, 2, 3], "blue": [4, 5, 6]}


def test_domain_rejection_and_resize_keep_subsequent_calls_usable():
    from web.domain_api import call

    with pytest.raises(ValueError, match="merge_labels rejected"):
        call("merge_labels", {"threshold": 0.5})
    assert call("match_rank", "cuér_qm8") == [0, 0, 8]
    assert call("match_rank", "cur_sf1m") == [99, 0, 0]
    # Exercise the second, exact-sized buffer for a large response.
    catalog = call("store", {})
    assert len(catalog["schema"].encode()) > 512
    assert "CREATE TABLE" in catalog["schema"]
    result = call("render_update", {"status": "rendered", "columns": ["height", "équipe"]})
    assert result == {
        "clause": "render_status = ?, render_error = ?, height = ?",
        "invalid": ["équipe"],
        "status_ok": True,
    }


def test_legacy_migration_order_and_idempotence():
    import sqlite3

    from web.domain_api import call

    tables = {
        "identity": "match_robot_identity",
        "crop": "match_robot_crop",
        "segment": "match_robot_identity_segment",
        "replays": "replays",
        "gallery": "appearance_gallery",
    }
    db = sqlite3.connect(":memory:")

    def migrate():
        snapshot = {
            key: [row[1] for row in db.execute(f"PRAGMA table_info({table})")]
            for key, table in tables.items()
        }
        for statement in call("migrations", snapshot):
            db.execute(statement)

    try:
        db.executescript("""
            CREATE TABLE match_robot_crop (
                id INTEGER PRIMARY KEY, job_id TEXT, slot INTEGER, legibility REAL,
                embedding BLOB, image BLOB
            );
            INSERT INTO match_robot_crop VALUES (7,'a',2,0.5,X'0110',X'0012');
        """)
        db.executescript(call("store", {})["schema"])
        migrate()
        migrate()
        assert db.execute(
            "SELECT id, identity_id, embedding, image, embed_model FROM match_robot_crop"
        ).fetchall() == [(7, 2, b"\x01\x10", b"\x00\x12", None)]
    finally:
        db.close()


def test_season_lookup_observes_runtime_changes(monkeypatch):
    from dataclasses import replace

    from web.field import season

    base = season.season_for_year(2026)
    custom = replace(base, name="Local field", teleop_s=136.5)
    monkeypatch.setitem(season.SEASONS, 2026, custom)
    assert season.season_for_year(2026) == custom
    monkeypatch.setitem(season.SEASONS, 2026, base)
    assert season.season_for_year(2026) == base


def test_audit_merges_nested_scopes_and_overlapping_imports():
    from benchmarks.languages.dependencies import count

    result = count(
        "import torch as t\n"
        "import numpy as np\n"
        "def inference(x):\n"
        "    def convert(y):\n"
        "        return np.asarray(t.squeeze(y))\n"
        "    return convert(t.tensor(x))\n"
        "def api():\n"
        "    return 0\n"
    )
    assert result["lines"] == 8
    assert result["models"] == 3
    assert result["models_scope"] == 5
    assert result["array_scope"] == 3
    assert result["any_direct"] == 4
    assert result["any_scope"] == 6
    assert result["outside"] == 2


def test_attribution_transfers_air_stream_once_per_scoring_alliance():
    from web.field.score_attribution import attribute_match_points

    # A lower read followed by recovery contributes nothing. A missing red
    # observation leaves its earlier value intact.
    scores = [
        (0, {"blue": 0, "red": 3}, "auto", 15),
        (1, {"blue": 3}, "auto", 14),
        (2, {"blue": 1, "red": 4}, "auto", 13),
        (3, {"blue": 3, "red": 4}, "auto", 12),
        (4, {"blue": 5, "red": 4}, "auto", 11),
    ]
    native.begin()
    result = attribute_match_points(
        [],
        scores,
        air_samples=[(1, {"blue": 3, "red": 1}), (4, {"blue": 2})],
        alliances={"blue": ["1"], "red": ["2"]},
    )
    assert [(e["alliance"], e["delta"]) for e in result["events"]] == [
        ("blue", 3),
        ("red", 1),
        ("blue", 2),
    ]
    assert native.report()["calls"]["count_windows"] == 2
    assert native.report()["calls"]["increments"] == 1
