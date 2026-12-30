"""A tight read needs a distinct original frame, never a second crop as a vote."""

import pytest

from scripts.whole_match_tight import recover


def run(case=""):
    team = "12345"
    info = {
        "teams": {
            team: {
                "state": "unknown" if case == "unknown" else "moving",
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
        "recovery": {"trial_participation": info},
        "projection": {},
    }
    meta = {"frames": frames, "summary": {"output_center_push": {}}}
    trace = [
        {
            "frame": i,
            "fused": [{"pos": [1, 2], "color": "red", "has_main_box": True}],
            "det_to_slot": {},
        }
        for i in range(3)
    ]
    if case == "gap":
        trace[1]["fused"] = []
    if case == "crossing":
        trace[1]["fused"].append(dict(trace[1]["fused"][0], pos=[1.1, 2]))
    if case == "color":
        trace[1]["fused"][0]["color"] = "blue"
    original = {"team": team, "text": team, "p": 0.99}
    reads = [
        dict(original, color="red", frame=i, confidence=0.8)
        for i in (0, 0 if case == "same" else 2)
    ]
    reads[0]["text"] = "12346"
    if case == "corrected":
        reads[1]["text"] = "12348"
    if case == "weak":
        reads[1]["p"] = 0.82
    projected = {}
    for j, r in enumerate(reads):
        projected.setdefault(r["frame"], []).append(
            dict(
                r,
                ref=j,
                xy=[1, 2],
                exact=r["text"] == team,
                view="main",
                epoch="b" if j and case == "camera" else "a",
            )
        )
    variants = [{"ref": 0, "native": reads[0], "tight": original}]
    return recover(
        base, meta, trace, {team: "red"}, 10, projected, {"reads": reads}, variants
    )


def test_supported_gap():
    result = run()
    assert result["tight"]["added"] == {"12345": 3}
    assert result["frames"][1]["robots"][0]["tight_evidence"]["original_frame"] == 2
    assert all(not f["robots"][0]["direct"] for f in result["frames"])


@pytest.mark.parametrize(
    "case",
    ["weak", "corrected", "same", "gap", "camera", "color", "crossing", "unknown"],
)
def test_no_unconfirmed_gap(case):
    assert not run(case)["tight"]["added"]
