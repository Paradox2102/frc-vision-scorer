"""The offline panel experiment must stay separate from delivery and evaluation."""

from copy import deepcopy

import pytest

from scripts.hindsight_panel_study import FULL
from scripts.hindsight_weave import align, markings
from web.field.hindsight import capture, panels


def truth():
    return {
        "simulated": True,
        "video": {"fps": 60, "frameCount": 4},
        "frames": [
            {"frame": i, "ptsUs": round(i * 1e6 / 60), "truth": {"t": i / 60}}
            for i in range(4)
        ],
        "match": {"red": [1, 2, 3], "blue": [4, 5, 6]},
        "domainRand": {
            "robots": [
                {"team": t, "numberFaces": [True, True, True, t != 2]}
                for t in range(1, 7)
            ]
        },
    }


def test_three_sides_and_top_field_alignment():
    src = truth()
    aligned = align(src)
    assert [r["ptsUs"] for r in aligned["frames"]] == [0, 33333]
    assert [r["frame"] for r in aligned["frames"]] == [0, 1]
    assert aligned["video"]["fps"] == 30
    assert src == truth()
    assert sum(markings(src)["masks"]["2"]) == 3
    src["domainRand"]["robots"][1]["numberFaces"][0] = False
    assert markings(src, stress=True)["group"] == "stress"
    with pytest.raises(ValueError, match="three"):
        align(src)


@pytest.mark.parametrize(
    "key,value",
    [
        ("numberFaces", [True, True, 1, True]),
        ("numberFaces", [True] * 3),
        ("shownNumber", "900"),
        ("team", 3),
    ],
)
def test_mask_validation(key, value):
    src = truth()
    src["domainRand"]["robots"][0][key] = value
    with pytest.raises(ValueError):
        markings(src)


def test_no_silent_legacy_inputs_or_shift():
    src = truth()
    src["frames"][1]["ptsUs"] += 10
    with pytest.raises(ValueError, match="clock"):
        align(src)
    del src["domainRand"]
    with pytest.raises(ValueError, match="audit"):
        align(src)
    assert markings(src, stress=True)["group"] == "legacy"


def robot(slot="R1", team=None, x=1):
    return {"slot": slot, "team_number": team, "field_pos": [x, 1], "state": "visible"}


def inputs(rows, n=2):
    frames = [{"frame_num": i * 6, "robots": deepcopy(rows)} for i in range(n)]
    updates = [{"frame": f["frame_num"], "early": False, "epochs": {}} for f in frames]
    return {
        "summary": {"processing_ranges": [[0, 6 * n]]},
        "roster": {"1": "red", "2": "red", "3": "red"},
        "fps": 30,
        "skip": 6,
    }, {"delivered": [frames], "update": updates}


def read(ref, team="1", x=1, view="main"):
    return {
        "xy": [x, 1],
        "ref": ref,
        "team": team,
        "view": view,
        "confidence": 0.99,
        "color": "red",
        "exact": True,
    }


def rows(result):
    return [[r.get("team_number") for r in f["robots"]] for f in result["frames"]]


def test_later_read_repairs_first_frame_without_reusing_an_anchor():
    meta, b = inputs([robot()])
    original = deepcopy(b)
    packet = {0: [read(0), read(1, view="corner_right")], 6: [read(2)]}
    result, d = panels.reconstruct(meta, b, packet)
    assert rows(result) == [["1"], ["1"]]
    assert d[0]["refs"] == [0, 1, 2] and b == original
    past, _ = panels.reconstruct(meta, b, packet, panels.Policy(past_only=True))
    assert rows(past) == [[None], ["1"]]
    assert not panels.reconstruct(meta, b, {0: packet[0]})[1]
    assert not panels.reconstruct(meta, b, packet, panels.Policy(known_only=True))[1]
    b["update"][1]["epochs"] = {"main": "different"}
    assert not panels.reconstruct(meta, b, packet)[1]


@pytest.mark.parametrize("flag", ["manual_unknown", "reviewed"])
def test_protected_frame_is_a_barrier(flag):
    meta, b = inputs([robot()], 3)
    b["delivered"][0][1]["robots"][0][flag] = True
    assert not panels.reconstruct(meta, b, {i: [read(i)] for i in (0, 6, 12)}, FULL)[1]


def test_disagreeing_views_and_ambiguous_neighbours_abstain():
    meta, b = inputs([robot()])
    assert not panels.reconstruct(meta, b, {0: [read(0), read(1, x=5)], 6: [read(2)]})[
        1
    ]
    meta, b = inputs([robot(), robot("R2", x=1.1)])
    assert not panels.reconstruct(meta, b, {0: [read(0)], 6: [read(2)]}, FULL)[1]


def test_swap_is_atomic_and_partial_swap_does_not_duplicate_a_name():
    meta, b = inputs([robot(team="2"), robot("R2", "1", 3)])
    packet = {t: [read(t), read(t + 1, "2", 3)] for t in (0, 6)}
    result, _ = panels.reconstruct(meta, b, packet)
    assert rows(result) == [["1", "2"]] * 2
    assert not panels.reconstruct(meta, b, {0: [read(0)], 6: [read(2)]})[1]


def test_blank_bumper_needs_two_named_teammates_and_a_unique_repeated_detection():
    meta, b = inputs([robot(x=6)])
    packet = {t: [read(t), read(t + 1, "2", 3), read(t + 2, None, 6)] for t in (0, 6)}
    policy = panels.Policy(infer_last=True)
    assert not panels.reconstruct(meta, b, packet)[1]
    result, d = panels.reconstruct(meta, b, packet, policy)
    assert rows(result) == [["3"]] * 2
    assert all(r["reason"] == "exclusion" for r in d)
    assert set(d[0]["refs"]) == {0, 1, 2, 6, 7, 8}
    packet[6].append(read(9, None, 8))
    assert not panels.reconstruct(meta, b, packet, policy)[1]
    del packet[6][1]
    assert not panels.reconstruct(meta, b, packet, policy)[1]


def test_contradiction_and_recovery_require_separate_opt_ins():
    meta, b = inputs([robot(team="1")])
    packet = {i: [read(i, x=4)] for i in (0, 6)}
    assert not panels.reconstruct(meta, b, packet, panels.Policy(recover=True))[1]
    result, d = panels.reconstruct(meta, b, packet, FULL)
    assert rows(result) == [[None, "1"]] * 2
    assert [r["reason"] for r in d[:2]] == ["contradiction", "recovered"]
    meta, b = inputs([robot(str(i), x=6 + i) for i in range(6)])
    assert not panels.reconstruct(meta, b, packet, FULL)[1]


def test_bridge_is_marked_and_cannot_cross_a_hole_or_reconfirm_itself():
    meta, b = inputs([], 4)
    packet = {0: [read(0)], 12: [read(1, x=2)]}
    result, d = panels.reconstruct(meta, b, packet, FULL)
    assert [r["reason"] for r in d] == ["recovered", "bridge", "recovered"]
    middle = result["frames"][1]["robots"][0]
    assert middle["field_pos"] == [1.5, 1] and middle["estimated"]
    assert rows(result)[3] == []
    meta["summary"]["processing_ranges"] = [[0, 6], [12, 18]]
    assert not panels.reconstruct(meta, b, packet, FULL)[1]
    with pytest.raises(ValueError, match="future"):
        panels.reconstruct(meta, b, packet, panels.Policy(past_only=True, bridge=True))


@pytest.mark.parametrize(
    "layout, position, accepted",
    [
        ("2025-reefscape-welded", (17.1, 4.0), True),
        ("2025-reefscape-andymark", (17.1, 4.0), True),
        ("2025-reefscape-welded", (17.6, 4.0), False),
        ("2026-rebuilt-welded", (17.1, 4.0), False),
        ("2024-crescendo", (4.0, 8.1), True),
        ("2023-chargedup", (4.0, 8.1), False),
        (None, (17.1, 4.0), False),
    ],
)
def test_panel_projection_uses_the_calibrated_field(layout, position, accepted):
    class Camera:
        field_season = layout

        def image_to_field(self, xy, z):
            return position

    read = dict(box=[4, 5, 6, 7], view="main", team=None, color="blue", confidence=1)
    row = panels.project_read(read, 0, Camera(), (100, 100), {})
    assert (row is not None) == accepted


def test_projection_verifies_clock_crops_roster_and_epoch():
    class Camera:
        crop_region = (50, 80, 100, 100)

        def to_json(self):
            return {"test": 1}

        def image_to_field(self, xy, z):
            assert xy == (5, 6) and z == 0.1
            return xy

    camera = Camera()
    meta, b = inputs([], 1)
    meta["video_sha256"] = "video"
    b["update"][0]["epochs"] = {"main": capture.sha(capture.encode(camera.to_json()))}
    packet = {
        "version": 1,
        "video": "video",
        "step": 6,
        "fps": 30,
        "frames": 6,
        "roster": {"red": ["1", "2", "3"], "blue": []},
        "views": {"main": list(camera.crop_region)},
        "reads": [
            {
                "frame": 0,
                "view": "main",
                "team": "1",
                "color": "blue",
                "confidence": 1,
                "box": [4, 5, 6, 7],
                "p": 1,
                "text": "1",
            }
        ],
    }

    def project():
        return panels.projection(meta, b, packet, {"main": camera})

    assert project()[0][0]["team"] is None
    packet["reads"][0]["frame"] = 1
    with pytest.raises(ValueError, match="observation"):
        project()
    packet["reads"][0]["frame"] = 0
    packet["views"]["main"][0] += 1
    with pytest.raises(ValueError, match="layout"):
        project()
    packet["views"]["main"][0] -= 1
    b["update"][0]["epochs"] = {}
    with pytest.raises(ValueError, match="epochs"):
        project()


def test_boundary_replacement_requires_a_persistent_unsupported_unnamed_slot():
    from web.field.hindsight.panel_paths import replace_boundary

    meta, b = inputs(
        [robot(str(i), x=3 + 2 * i) for i in range(5)] + [robot("R3", x=16.45)], 3
    )
    packet = {t: [read(t)] for t in [0, 6, 12]}
    start = {"frames": b["delivered"][0]}
    result, changes = replace_boundary(meta, b["update"], start, packet)
    assert len(changes) == 3
    assert all(len(f["robots"]) == 6 for f in result["frames"])
    assert all(r["removed"]["slot"] == "R3" for r in changes)
    assert rows(result)[1][-1] == "1" and rows(start)[1][-1] is None
    packet[6].append(read(40, None, 16.1))
    assert not replace_boundary(meta, b["update"], start, packet)[1]
    packet[6].pop()
    for f in start["frames"]:
        f["robots"][-1]["team_number"] = "2"
    assert not replace_boundary(meta, b["update"], start, packet)[1]


def test_handoff_can_use_later_endpoint_but_never_a_busy_or_ambiguous_slot():
    from web.field.hindsight.panel_paths import link

    meta, b = inputs([robot("panel/1/0", "1")], 3)
    arm = {"frames": b["delivered"][0]}
    final = arm["frames"][-1]["robots"]
    final[0] = robot("R2", "1")
    joined, links = link(meta, b["update"], arm)
    assert links == [
        {"source": "panel/1/0", "slot": "R2", "team": "1", "endpoints": [12]}
    ]
    assert joined["frames"][0]["robots"][0]["slot"] == "R2"
    assert arm["frames"][0]["robots"][0]["slot"] == "panel/1/0"
    final.append(robot("R1", x=1.1))
    assert not link(meta, b["update"], arm)[1]
    final.pop()
    arm["frames"][0]["robots"].append(robot("R2", "3", x=6))
    assert not link(meta, b["update"], arm)[1]


def test_motion_separates_impossible_jumps_and_preserves_source_rows():
    from web.field.hindsight.panel_paths import motion

    meta, b = inputs([robot("R1", "1")], 4)
    arm = {"frames": b["delivered"][0]}
    arm["frames"][1]["robots"] = [robot("panel/1/6", "1", 1.3)]
    arm["frames"][2]["robots"] = [robot("R3", "1", 1.6)]
    arm["frames"][3]["robots"] = [
        robot("R3", "1", 10),
        dict(robot("B1"), field_pos=None),
    ]
    original = deepcopy(arm)
    candidate, history = motion(meta, b["update"], arm)
    assert arm == original
    points = [f["robots"][0] for f in candidate["frames"]]
    assert len({r["slot"] for r in points[:3]}) == 1
    assert points[-1]["slot"] != points[-2]["slot"]
    assert len(history) == 2
    assert [r["source_slot"] for r in points] == ["R1", "panel/1/6", "R3", "R3"]
    assert rows(candidate) == rows(arm)
    b["update"][1]["epochs"] = {"main": "moved"}
    assert not motion(meta, b["update"], arm)[1]


def test_report_averages_repeats_within_matches_and_rejects_mixed_groups():
    from scripts.hindsight_panel_report import aggregate

    def report(key, right):
        arm = {
            "headline": {
                "n_processed": 10,
                "n": 11,
                "coverage": 1.0,
                "err": {"p90": 0.5},
                "slot_switches": 0,
                "label_on_wrong_robot": 0.1,
            },
            "paths": {},
            "longest": 0.5,
            "gap": 0.0,
            "new_wrong": [],
            "transitions": {"missing->right": right, "missing->wrong": 10 - right},
            "incorrect_continuations": 0,
        }
        return {
            "match": key,
            "truth": key,
            "simulation": key,
            "markings": {"group": "primary"},
            "scores": {"full-1.0": {"delivered": arm}},
        }

    reports = [report("a", 5), report("a", 7), report("b", 10)]
    s = aggregate(reports)["scores"]["full-1.0"]["delivered"]
    assert s["mean"]["correct_pct"] == 80
    assert s["mean"]["excluded_s"] == 0.25
    assert s["max_repeat_spread_pp"] == 20
    assert s["pooled_transitions"]["missing->right"] == 22
    reports[-1]["markings"]["group"] = "stress"
    with pytest.raises(ValueError, match="group"):
        aggregate(reports)
