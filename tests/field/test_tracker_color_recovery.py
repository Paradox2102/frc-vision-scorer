"""Third visible robot versus a stale occupied slot in territory-free matching."""

import pytest

from web.field.tracker import FieldDetection, FieldTracker

BOX = (0, 0, 20, 20)


def det(x, tid, color="blue", box=BOX):
    return FieldDetection(pos=(x, 3.5), color=color, box=box, track_id=tid)


PAIR = [det(2, 1), det(5, 2)]
THIRD = det(15, 8)


def setup_slot(enabled=True, zones=(), territory=False):
    tracker = FieldTracker(
        16.541,
        gate_m=1,
        max_coast_open=50,
        assign_partial_fix=True,
        zones=zones,
        record_history=True,
        color_slot_recovery=enabled,
        alliance_by_territory=territory,
    )
    tracker.update([*PAIR, det(8, 3)], {}, 0.1, frame_num=0)
    slot = tracker.last_det_to_slot[2]
    return tracker, slot


def step(tracker, f, extra, dt=0.1):
    tracker.update([*PAIR, *extra], {}, dt, frame_num=f)
    return any(e["event"] == "color_recovery" for e in tracker.slot_events)


def test_default_is_off_and_trace_round_trips():
    assert "color_slot_recovery" not in FieldTracker(16.541).config_dict()
    t, _ = setup_slot()
    assert FieldTracker(**t.config_dict()).color_slot_recovery
    for t, _ in (setup_slot(False), setup_slot(territory=True)):
        assert not any(step(t, f, [THIRD]) for f in range(1, 15))


@pytest.mark.parametrize("dt,limit", [(0.1, 6), (0.2, 3)])
def test_reseed_after_sustained_gap_clears_old_binding_and_history(dt, limit):
    t, slot = setup_slot()
    for f in range(1, limit + 1):
        assert not step(t, f, [THIRD], dt)
    # An unknown at the stale position cannot reclaim this occupied slot.
    assert step(t, limit + 1, [THIRD, det(8, 4, "unknown")], dt)
    assert t.last_det_to_slot[2] == slot
    assert 3 not in t._id_to_slot
    assert t._id_to_slot[8] == slot
    assert len(t.history[slot]) == 2
    assert t.history[slot][-1][0]["seed"]
    assert not step(t, limit + 2, [THIRD], dt)


@pytest.mark.parametrize(
    "extra",
    [
        [det(15, None)],
        [det(15, 8, box=None)],
        [det(15, 8, "unknown")],
        [THIRD, det(14.4, 9, "red")],
        [THIRD, det(11, 8, "red")],
        [THIRD, det(12, 9)],
        [det(12, 8)],
    ],
)
def test_ambiguous_or_invalid_observations_are_not_promoted(extra):
    t, _ = setup_slot(zones=[(11, 3, 13, 4)])
    assert not any(step(t, f, extra) for f in range(1, 15))


@pytest.mark.parametrize("interruption", [[], [det(15, 9)], [det(13, 8)]])
def test_persistence_resets_on_gap_id_change_or_jump(interruption):
    t, _ = setup_slot()
    for f in range(1, 7):
        assert not step(t, f, [THIRD])
    assert not step(t, 7, interruption)
    assert not step(t, 8, [THIRD])
    assert not step(t, 9, [THIRD])
    assert step(t, 10, [THIRD])
