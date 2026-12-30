"""The rating policy is separate from robot identification and official scores."""

import pytest

from web.scouting.ratings import evaluate, incident_time


def grades(**overrides):
    args = {
        "key": "teleop",
        "duration": 20,
        "known": 20,
        "moving": 12,
        "crossings": [],
        "pressure": 0,
        "notes": [],
        "points": 0,
        "total": 0,
        "actions": 0,
    }
    return evaluate(**(args | overrides))


@pytest.mark.parametrize("key", ["auto", "teleop", "endgame"])
def test_inactive_robot(key):
    g = grades(key=key, moving=0)
    assert g["performance"]["value"] == g["stability"]["value"] == 1
    assert g["drive"]["value"] is g["defense"]["value"] is None


def test_missing_tracking_is_not_inactivity():
    g = grades(known=1, moving=0)
    for field in ("stability", "performance"):
        assert g[field]["value"] is None
        assert g[field]["confidence"] is None
    assert g["drive"]["value"] is None


def test_stationary_scorer_and_autonomous_get_no_drive_grade():
    for g in [
        grades(moving=0, points=40, total=60),
        grades(key="auto", points=40, total=60),
    ]:
        assert g["performance"]["value"] == 5
        assert g["drive"]["value"] is None


def test_defending_is_not_being_defended():
    g = grades(pressure=9)
    assert g["performance"]["value"] == 3 and g["defense"]["value"] == 4
    assert grades(notes=[{"type": "defended"}])["defense"]["value"] is None


def test_delayed_commentary_across_shift_boundary():
    c = {"t0": 100, "dur": 4.9, "stuck": 2.5, "outcome": "success"}
    note = {"t_match": 108.2, "type": "stuck"}
    assert incident_time(note, [c]) == 100
    assert note["t_match"] == 108.2
    assert incident_time(dict(note, t_match=119), [c]) == 119
    g = grades(crossings=[c], notes=[note])
    assert g["stability"]["value"] == 3
    assert g["stability"]["confidence"] == "Medium"


def replay(robots, legacy=False):
    import copy

    from web.scouting.loader import build_match

    meta = {
        "summary": {
            "periods": [
                {
                    "label": "auto",
                    "start_frame": 0,
                    "true_start_frame": 0,
                    "end_frame": 100,
                    "start_seconds": 20,
                    "end_seconds": 0,
                },
                {
                    "label": "teleop",
                    "start_frame": 110,
                    "true_start_frame": 110,
                    "end_frame": 810,
                    "start_seconds": 140,
                    "end_seconds": 0,
                },
            ]
        },
        "frames": [{"frame_num": i, "robots": robots(i)} for i in range(810)],
    }
    original = copy.deepcopy(meta)
    md, error = build_match(
        "2026tst",
        "2026tst_qm1",
        {"id": "saved"},
        meta,
        legacy,
        {"alliances": {"blue": [6479], "red": []}},
        2026,
    )
    assert error is None and original == meta
    return md


def robot(i, **changes):
    return dict(
        {
            "confirmed": True,
            "state": "visible",
            "slot": "B1",
            "team_number": "6479",
            "alliance": "blue",
            "field_pos": [2 + (i % 3) * 0.01, 1],
        },
        **changes,
    )


def report(md):
    from web.scouting.metrics.movement import Movement
    from web.scouting.ratings import card

    return (
        Movement().compute([md], {})["teams"]["6479"],
        card(md, 6479, {}, [], [])[:3],
    )


def test_saved_hidden_robot_not_penalized():
    def rows(i):
        if i < 5:
            return [robot(i, confirmed=False)]
        if i < 26:
            return [robot(i, state="coasting")]
        return []

    md = replay(rows)
    team, phases = report(md)
    assert len(md.teams[6479].samples) == 26
    assert team["matches"][0]["evidence"] == {
        "measured_s": 0,
        "observed_s": 0,
        "tentative_s": 1,
        "estimated_s": 0,
        "coasting_s": 4.2,
        "unknown_s": 154.8,
    }
    assert team["avg_speed_mps"] is team["stationary_s_per_match"] is None
    assert team["n_counted"] == 0
    assert all(p["performance"]["value"] is None for p in phases)


@pytest.mark.parametrize(
    "changes",
    [
        {"state": "estimated"},
        {"state": "coasting"},
        {"confirmed": False},
        {"alliance": "red"},
        {"state": "future"},
        {"confirmed": "false"},
    ],
)
def test_unreliable_tracking_cannot_create_inactivity(changes):
    team, phases = report(replay(lambda i: [robot(i, **changes)]))
    assert team["observed_frac"] == 0
    assert all(p["stability"]["value"] is None for p in phases)


def test_legacy_and_competing_ids_not_promoted():
    def rows(i):
        row = robot(i)
        if i % 2:
            return [row, robot(i, slot="B2", confirmed=False, field_pos=None)]
        del row["state"]
        return [row]

    md = replay(rows, legacy=True)
    team, _ = report(md)
    assert md.legacy_labels and md.teams[6479].samples
    assert team["matches"][0]["evidence"]["unknown_s"] == 160


def test_confirmed_stationary_and_measured_motion_remain_distinct():
    parked, phases = report(replay(lambda i: [robot(i)]))
    assert parked["moving_frac"] == 0 and parked["stationary_s_per_match"] > 150
    assert all(p["performance"]["value"] == 1 for p in phases)
    import math

    driving, phases = report(
        replay(
            lambda i: [
                robot(i, field_pos=[4 + 2 * math.cos(i / 5), 4 + 2 * math.sin(i / 5)])
            ]
        )
    )
    assert driving["moving_frac"] > 0.97 and driving["observed_frac"] > 0.95
    assert all(p["performance"]["value"] != 1 for p in phases)


def test_no_speed_across_intermittent_predictions():
    team, _ = report(
        replay(lambda i: [robot(i, state="estimated" if i % 2 else "visible")])
    )
    row = team["matches"][0]
    assert row["evidence"]["measured_s"] == row["evidence"]["estimated_s"] == 80
    assert row["observed_frac"] == 0 and not row["counted"]


def test_partial_stationary_evidence_is_not_a_neutral_score():
    phase = grades(known=15, moving=0)
    assert phase["performance"]["value"] is phase["stability"]["value"] is None
    assert grades(known=16, moving=0)["performance"]["value"] == 1


def test_malformed_positions_and_unobserved_teleop():
    from web.scouting.metrics.movement import Movement

    md = replay(
        lambda i: [robot(i)] if i < 100 else [None, robot(i, field_pos=[None, 4])]
    )
    team = Movement().compute([md], {"min_tracked_s": 10})["teams"]["6479"]
    assert team["n_counted"] == 1 and team["moving_frac"] == 0
    assert team["teleop"]["stationary_s_per_match"] is None
    assert team["matches"][0]["teleop"]["moving_s"] is None


def test_short_displacement_across_duplicate_withholds_inactivity_without_filling_speed():
    def rows(i):
        if i == 2:
            return [robot(i), robot(i, field_pos=[1.9, 1])]
        return [robot(i, field_pos=[3.3 + i * 0.01, 1])] if i < 2 else [robot(i)]

    md = replay(rows)
    team, phases = report(md)
    phase = phases[0]
    assert phase["evidence"]["observed_s"] >= 16
    assert phase["evidence"]["unknown_s"] >= 0.2
    assert phase["inactivity_conflict"]["frames"] == [0, 1, 3, 4]
    assert phase["performance"]["value"] is phase["stability"]["value"] is None
    assert team["moving_s_per_match"] == 0
    assert phases[1]["performance"]["value"] == 1


@pytest.mark.parametrize("mode", ["single", "tentative", "coasting", "slot", "gap"])
def test_displacement_needs_two_supported_pairs(mode):
    def rows(i):
        if i < 2:
            if mode == "single" and i == 1:
                return [robot(i)]
            return [
                robot(
                    i,
                    field_pos=[4, 1],
                    slot="B2" if mode == "slot" else "B1",
                    confirmed=mode != "tentative",
                    state="coasting" if mode == "coasting" else "visible",
                )
            ]
        if mode == "gap" and i < 8:
            return []
        return [robot(i)]

    _, phases = report(replay(rows))
    assert phases[0]["inactivity_conflict"] is None
