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


def reads(positions, team="1"):
    return {
        i: [
            {
                "xy": (x, 1),
                "team": team,
                "color": ROSTER[team],
                "ref": i,
                "confidence": 0.95,
                "p": 0.99,
                "exact": True,
                "view": "main",
            }
        ]
        for i, x in positions.items()
    }


def moving():
    return reads({t: 1 + 0.1 * t for t in (0, 1, 3, 6, 9, 10)})


def test_future_read_recovers_unassigned_detection_and_keeps_estimate_distinct():
    meta, trace = fixture()
    original = copy.deepcopy((meta, trace))
    result = solve(meta, trace, ROSTER, 10, panels=moving())
    assert original == (meta, trace)
    rows = [f["robots"] for f in result["frames"]]
    assert all(len(r) == 1 and r[0]["team_number"] == "1" for r in rows)
    assert rows[0][0]["source"] == "fused/0"
    assert rows[4][0]["state"] == "estimated"
    assert rows[4][0]["field_pos"] == pytest.approx([1.4, 1])
    assert rows[4][0]["source"] is None
    assert not solve(meta, trace, ROSTER, 10, panels=moving(), gap=0.15)["frames"][4][
        "robots"
    ]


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
    direct = np.array([[True, False]] * 5)
    sim = gallery(
        nodes, np.array([0, 0.2, 2, 3, 4]), np.arange(5), vec, ["1", "2"], direct
    )
    assert sim[0, 0] > 0 and not sim[:, 1].any()
    # All references now come from the same burst.
    assert not gallery(
        nodes, np.arange(5) * 0.1, np.arange(5), vec, ["1"], direct[:, :1]
    ).any()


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


def test_flagstaff_qm32_roster_correction_and_repeated_slot_are_not_participation():
    # Portable analogue of the lone 9479 -> 6479 correction. No footage or labels.
    meta, trace = fixture()
    roster = {("6479" if t == "1" else t): side for t, side in ROSTER.items()}
    for f, u in zip(meta["frames"], trace):
        if u["fused"]:
            u["det_to_slot"] = {"0": 0}
            f["robots"] = [
                {
                    "slot": "B1",
                    "team_number": "6479",
                    "confirmed": True,
                    "field_pos": u["fused"][0]["pos"],
                    "alliance": "blue",
                    "state": "visible",
                }
            ]
    packed = {
        "keys": [[i, 0] for i in range(11) if i != 4],
        "vectors": np.ones((10, 2)),
    }
    weak = reads({3: 1.3})
    weak[3][0].update(text="9479", team="6479", exact=False, p=0.99)
    result = solve(meta, trace, roster, 10, packed, weak)
    a = result["participation"]["teams"]["6479"]
    assert a["state"] == "unknown" and a["anchor_frames"] == 0
    assert a["rejected"] == {"corrected": 1}
    assert not any(f["robots"] for f in result["frames"])
    assert not any(
        f["robots"] for f in solve(meta, trace, roster, 10, packed)["frames"]
    )


def test_observed_stationary_does_not_follow_anonymous_motion_or_fill_gaps():
    meta, trace = fixture()
    for u in trace:
        u["fused"] = []
        u["det_to_slot"] = {}
    trace[4]["fused"] = [{"pos": [1.3, 1], "color": "blue"}]
    panels = reads({0: 1, 1: 1.02, 5: 0.99, 8: 1, 10: 1})
    r = solve(meta, trace, ROSTER, 10, panels=panels)
    stats = r["participation"]["teams"]["1"]
    assert stats["state"] == "stationary" and stats["estimated"] == 0
    assert [f["frame_num"] for f in r["frames"] if f["robots"]] == list(panels)


def test_short_or_ambiguous_evidence_and_period_breaks_abstain():
    meta, trace = fixture()
    for p in [reads({0: 1, 1: 1.1, 10: 2}), reads({0: 1, 1: 1.1, 3: 1.3, 6: 1.6})]:
        assert not any(
            f["robots"] for f in solve(meta, trace, ROSTER, 10, panels=p)["frames"]
        )
    meta["summary"]["processing_ranges"] = [[0, 4], [5, 10]]
    assert not any(
        f["robots"] for f in solve(meta, trace, ROSTER, 10, panels=moving())["frames"]
    )


def test_conflicting_digits_are_not_reassigned_or_interpolated():
    meta, trace = fixture()
    panels = moving()
    panels[4] = reads({4: 1.4})[4] + reads({4: 1.4}, "2")[4]
    r = solve(meta, trace, ROSTER, 10, panels=panels)
    for t in ("1", "2"):
        assert r["participation"]["teams"][t]["rejected"]["contested_frames"] == 1
    assert not r["frames"][4]["robots"]


def test_support_does_not_extrapolate_and_long_holes_stay_empty():
    meta, trace = fixture()
    for i in (0, 10):
        trace[i]["fused"][0]["pos"] = [1 if i == 0 else 2.5, 1]
    panels = reads(
        {
            1: 1.1,
            2: 1.2,
            9: 2.3,
        }
    )
    panels.update(reads({8: 2.2}))
    # Add one more tracker step to force a >0.6 s gap.
    for f, u in zip(meta["frames"][8:], trace[8:]):
        f["frame_num"] += 1
        u["frame"] += 1
    meta["summary"]["processing_ranges"] = [[0, 11]]
    panels = {t + (t >= 8): rows for t, rows in panels.items()}
    result = solve(meta, trace, ROSTER, 10, panels=panels)
    assert result["participation"]["teams"]["1"]["state"] == "moving"
    assert [f["frame_num"] for f in result["frames"] if f["robots"]] == sorted(panels)


@pytest.mark.parametrize("damage", ["none", "fork", "missing", "other_digits"])
def test_two_sided_detection_chain_requires_every_step(damage):
    meta, trace = fixture()
    trace[4]["fused"] = [{"pos": [1.4, 1], "color": "blue"}]
    p = reads({0: 1, 1: 1.1, 9: 1.9, 10: 2})
    if damage == "fork":
        trace[4]["fused"].append({"pos": [1.5, 1], "color": "blue"})
    elif damage == "missing":
        trace[4]["fused"] = []
    elif damage == "other_digits":
        p[4] = reads({4: 1.4}, "2")[4]
    result = solve(meta, trace, ROSTER, 10, panels=p)
    observed = [f["frame_num"] for f in result["frames"] if f["robots"]]
    assert observed == (list(range(11)) if damage == "none" else [0, 1, 9, 10])
    assert result["participation"]["teams"]["1"]["estimated"] == 0


def test_same_image_duplicate_and_wrong_color_do_not_create_support():
    meta, trace = fixture()
    p = moving()
    for i, rows in p.items():
        if i == 0:
            rows.extend([dict(rows[0], view="corner_left")] * 6)
        elif i == 1:
            rows[0]["color"] = "red"
        else:
            rows[0]["p"] = 0.1
    r = solve(meta, trace, ROSTER, 10, panels=p)
    stats = r["participation"]["teams"]["1"]
    assert stats["anchor_frames"] == 1 and stats["state"] == "unknown"
    assert not any(f["robots"] for f in r["frames"])


def test_weak_slot_cannot_steal_another_teams_measurements():
    meta, trace = fixture()
    panels = reads({t: 1 + t / 10 for t in range(11)}, "2")
    r = solve(meta, trace, ROSTER, 10, panels=panels)
    assert all(
        [row["team_number"] for row in f["robots"]] == ["2"] for f in r["frames"]
    )
    assert r["participation"]["teams"]["1"]["state"] == "unknown"


def test_stationary_single_bad_read_does_not_imply_movement():
    meta, trace = fixture()
    for u in trace:
        u["fused"] = []
        u["det_to_slot"] = {}
    p = reads({0: 1, 2: 1, 4: 1.9, 6: 1, 8: 1, 10: 1})
    result = solve(meta, trace, ROSTER, 10, panels=p)
    assert result["participation"]["teams"]["1"]["state"] == "unknown"
    assert not any(f["robots"] for f in result["frames"])


@pytest.mark.parametrize("mode", ["conservative", "weighted"])
def test_flagstaff_saved_capture_when_available(mode):
    """Opt in with a local plan. Solve the real capture without truth or models."""
    import json
    import os
    from pathlib import Path

    from scripts import whole_match as wm
    from web.field.hindsight import capture

    plan = os.environ.get("PARALLAX_FLAGSTAFF_PLAN")
    if not plan:
        pytest.skip("private Flagstaff replay requires PARALLAX_FLAGSTAFF_PLAN")
    match = "2026azfg_qm32"
    entry = next(e for e in json.loads(Path(plan).read_text()) if e["match"] == match)
    run, uploads = Path(entry["run"]), Path(entry["uploads"])
    video = Path(entry.get("video", f"data/videos/{match}.mp4"))
    job = json.loads((run / "job.json").read_text())
    meta = json.loads((run / "meta.json").read_text())
    manifest, bundle = capture.load_bundle(Path(entry.get("bundle", run / "bundle")))
    trace = wm.captured_trace(manifest, bundle, job, meta, video)
    packet = json.loads(Path(entry["reads"]).read_text())
    roster, fps = manifest["roster"], manifest["fps"]
    assert roster["6479"] == "blue"
    assert (
        len(trace) == 1662
        and sum(
            str(r["team_number"]) == "6479" for f in meta["frames"] for r in f["robots"]
        )
        == 26
    )
    assert [r["text"] for r in packet["reads"] if r["team"] == "6479"] == ["9479"]
    projected = wm.project(match, meta, packet, roster, video, uploads, fps)
    result = solve(meta, trace, roster, fps, panels=projected, mode=mode)
    evidence = result["participation"]["teams"]
    assert evidence["6479"]["state"] == "unknown"
    assert evidence["6479"]["anchor_frames"] == 0
    assert not any(
        r["team_number"] == "6479" for f in result["frames"] for r in f["robots"]
    )
    assert all(evidence[t]["measured"] > 0 for t in roster if t != "6479")
