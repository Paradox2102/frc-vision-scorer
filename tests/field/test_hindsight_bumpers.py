from copy import deepcopy

import pytest

from scripts.whole_match_bumpers import recover
from scripts.whole_match_rescan import window


def sample():
    info = {
        "teams": {
            "123": {
                "state": "moving",
                "intervals": [],
                "measured": 0,
                "additional_measurements": 0,
            }
        }
    }
    frames = [{"frame_num": i, "robots": []} for i in range(3)]
    base = {
        "frames": frames,
        "summary": {"processing_ranges": [[0, 2]]},
        "participation": info,
        "recovery": {"trial_participation": deepcopy(info)},
        "projection": {},
    }
    meta = {"frames": deepcopy(frames), "summary": {"output_center_push": {}}}
    trace = [
        {
            "frame": i,
            "fused": [{"pos": [2 + i / 10, 2], "color": "blue", "has_main_box": True}],
            "det_to_slot": {},
        }
        for i in range(3)
    ]
    projected = {
        i: [
            {
                "view": "main",
                "epoch": "v1",
                "xy": [2 + i / 10, 2],
                "ref": j,
                "exact": True,
                "team": "123",
            }
        ]
        for j, i in enumerate((0, 2))
    }
    reads = [
        {
            "box": [0, 0, 10, 4],
            "team": "123",
            "text": "123",
            "confidence": 0.9,
            "p": 0.99,
        }
        for _ in range(2)
    ]
    return [
        base,
        meta,
        trace,
        {"123": "blue"},
        10,
        projected,
        reads,
        1,
        None,
        {0, 1, 2},
    ]


def test_supported_intervening_detection():
    args = sample()
    old = deepcopy(args[0])
    result, _ = recover(*args)
    assert old == args[0]
    assert result["rescan"]["added"] == {"123": 3}
    assert [f["robots"][0]["direct"] for f in result["frames"]] == [True, False, True]
    assert result["frames"][1]["robots"][0]["field_pos"] == [2.1, 2]


@pytest.mark.parametrize(
    "change",
    [
        "epoch",
        "unknown",
        "stationary",
        "repeat",
        "native",
        "weak",
        "conflict",
        "missing",
        "competing",
        "occupied",
        "corrected",
    ],
)
def test_guard(change):
    a = sample()
    if change == "epoch":
        a[5][2][0]["epoch"] = "new"
    if change == "unknown":
        a[0]["participation"]["teams"]["123"]["state"] = "unknown"
    if change == "stationary":
        a[0]["recovery"]["trial_participation"]["teams"]["123"]["state"] = "stationary"
    if change == "repeat":
        a[5][0] += a[5].pop(2)
    if change == "native":
        a[7] = 2
    if change == "weak":
        a[6][1]["p"] = 0.94
    if change == "conflict":
        a[3]["999"] = "blue"
        a[5][1] = [dict(a[5][0][0], team="999", exact=False)]
    if change == "missing":
        a[2][1]["fused"] = []
    if change == "competing":
        a[2][1]["fused"].append(dict(a[2][1]["fused"][0], pos=[2.19, 2]))
    if change == "occupied":
        a[0]["frames"][1]["robots"] = [
            {"team_number": "999", "source": "fused/0", "field_pos": [2.1, 2]}
        ]
    if change == "corrected":
        a[6][1]["text"] = "129"
    assert not recover(*a)[0]["rescan"]["added"]


def test_rescan_window():
    assert window([0, 6, 12, 36, 42], {12}, [(0, 12), (36, 42)]) == [0, 6, 12]
    with pytest.raises(ValueError):
        window([0, 6], {1}, [(0, 6)])


def test_tile_bounds():
    from scripts.whole_match_tiles import tile

    assert tile([0, 0, 35, 50], 1920, 703) == (0, 0)
    assert tile([1850, 620, 1910, 700], 1920, 703) == (1536, 319)
    with pytest.raises(ValueError):
        tile([10, 10, 40, 40], 300, 300)


@pytest.mark.parametrize("case", ["paired", "low_score", "unknown", "missing_box"])
def test_localized_read_requires_independent_participation(case):
    from functools import partial

    from scripts.whole_match_faces import supported

    args = sample()
    if case == "low_score":
        args[6][0]["p"] = 0.94
    elif case == "unknown":
        args[0]["participation"]["teams"]["123"]["state"] = "unknown"
    elif case == "missing_box":
        args[2][1]["fused"][0]["has_main_box"] = False
    result, _ = recover(
        *args,
        native_floor=0.95,
        pairer=partial(supported, cross=True, localized=True),
    )
    assert result["rescan"]["added"] == ({"123": 3} if case == "paired" else {})
