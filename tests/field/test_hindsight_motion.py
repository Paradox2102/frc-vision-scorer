"""Whole-match motion integration. No GPU, torch or weights required for these tests."""

import json
from copy import deepcopy

import pytest

from web.field.hindsight import job, motion_fill
from web.field.hindsight.delivery import build


def solved():
    frames = []
    for i in range(16):
        rows = [
            {
                "slot": f"path/{t}/0",
                "alliance": "blue" if t < 4 else "red",
                "field_pos": [2.0 * t, 2.0],
                "team_number": str(t),
                "state": "visible",
                "source": "panel/0",
            }
            for t in range(1, 7)
            if not (i == 7 and t == 1)
        ]
        frames.append({"frame_num": i * 3, "robots": rows})
    return {
        "frames": frames,
        "summary": {
            "fps": 10,
            "source_fps": 30,
            "periods": [],
            "processing_ranges": [[0, 45]],
        },
    }


def test_write_uses_default_and_keeps_live_credits(monkeypatch, tmp_path):
    paths = solved()
    original = deepcopy(paths)

    def predict(snapshot):
        result = deepcopy(snapshot)
        result["frames"][7]["robots"].append(
            {
                "slot": "gap/1/6",
                "alliance": "blue",
                "field_pos": [2.0, 2.0],
                "team_number": "1",
                "state": "estimated",
                "source": "motion_estimate",
            }
        )
        return result

    monkeypatch.setattr(motion_fill, "_predict", predict)
    monkeypatch.setattr(job, "evidence", lambda *a: ({"keys": []}, {}))
    monkeypatch.setattr(job, "solve", lambda *a, **kwargs: paths)
    frames = [{"frame_num": f["frame_num"], "robots": []} for f in paths["frames"]]
    frames[7]["robots"].append(
        {"slot": "B1", "alliance": "blue", "field_pos": [2.0, 2.0]}
    )
    config = {
        "job_id": "motion",
        "match": "test_qm1",
        "frames": frames,
        "summary": dict(paths["summary"], tracking_backend_used="detector"),
        "roster": {
            r["team_number"]: r["alliance"] for r in paths["frames"][0]["robots"]
        },
        "trace": [{"frame": f["frame_num"], "det_to_slot": {}} for f in frames],
        "video": None,
        "fps": 30,
        "views_at": None,
    }
    job.write(tmp_path, **config)
    saved = json.loads((tmp_path / job.FILENAME).read_bytes())
    report = saved["summary"]["whole_match"]
    assert report["motion_fill"]["status"] == "complete"
    assert report["estimated"] == report["motion_fill"]["added"] == 1
    assert saved["frames"][7]["robots"][-1]["state"] == "estimated"
    assert paths == original

    events = [{"frame_num": 7, "slot": "B1", "alliance": "blue"}]

    def deliver(data):
        return build(
            frames, events, data["frames"], config["trace"], config["roster"], [], 30
        )

    before, after = deliver(original), deliver(saved)
    assert after.events == before.events
    assert after.events[0]["team_number"] is None
    assert after.fuel_frames == before.fuel_frames
    added = after.frames[7]["robots"][-1]
    assert not added["confirmed"] and added["tracking_slot"] is None
    assert (
        after.review_crops({0: [{"frame": 21, "tracking_slot": "B1", "quality": 1.0}]})
        == {}
    )
    info = job.write(tmp_path, motion_fill=False, **config)
    assert info["motion_fill"]["status"] == "disabled"
    assert (
        json.loads((tmp_path / job.FILENAME).read_bytes())["frames"]
        == original["frames"]
    )


@pytest.mark.parametrize("case", ["clock", "missing_team", "no_model"])
def test_optional_model_preserves_the_solve(case, monkeypatch):
    snapshot = solved()
    if case == "clock":
        snapshot["summary"]["source_fps"] = 60
    elif case == "missing_team":
        for f in snapshot["frames"]:
            f["robots"].pop()

    def missing(snapshot):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(motion_fill, "_predict", missing)
    result, info = motion_fill.fill_missing(snapshot)
    assert result is snapshot and info["added"] == 0
    assert info["status"] == ("failed" if case == "no_model" else "skipped")


@pytest.mark.parametrize("models", ["standard", "appearance", "learned", "refine"])
def test_model_selection_uses_same_solver_and_explicit_smoothing(
    monkeypatch, tmp_path, models
):
    import numpy as np

    from web.field.hindsight import learned

    s = solved()
    roster = {r["team_number"]: r["alliance"] for r in s["frames"][0]["robots"]}
    calls = []

    def collect(*args):
        calls.append(("encoder", args[-1]))
        return {
            "keys": [(0, 0)],
            "vectors": np.ones((1, 128 if args[-1] in ("standard", "refine") else 64)),
        }, {}

    def solve(*args, **kwargs):
        calls.append(("smooth", kwargs.get("smooth", True)))
        return deepcopy(s)

    def gated(snapshot, packed, enabled):
        calls.append(("refiner", enabled))
        return snapshot, {"status": "complete", "added": 0}

    monkeypatch.setattr(job, "evidence", collect)
    monkeypatch.setattr(job, "solve", solve)
    monkeypatch.setattr(learned, "replace_positions", gated)
    monkeypatch.setattr(learned, "refine_paths", lambda s, info: gated(s, None, True))
    monkeypatch.setattr(motion_fill, "_predict", lambda s: s)
    info = job.write(
        tmp_path,
        job_id="models",
        match="test_qm1",
        frames=s["frames"],
        summary=dict(s["summary"], tracking_backend_used="detector"),
        roster=roster,
        trace=[{"frame": f["frame_num"]} for f in s["frames"]],
        video=None,
        fps=30,
        views_at=None,
        models=models,
    )
    assert calls == [("encoder", models), ("smooth", models != "learned")] + (
        [("refiner", True)] if models in ("learned", "refine") else []
    )
    assert info["models"] == models
    assert info["embedding_dim"] == (128 if models in ("standard", "refine") else 64)


def test_missing_experimental_model_falls_back_to_original_whole_match(
    monkeypatch, tmp_path
):
    import numpy as np

    from web.field.hindsight import learned

    s = solved()

    def collect(*args):
        return {
            "keys": [(0, 0)],
            "vectors": np.ones((1, 128 if args[-1] in ("standard", "refine") else 64)),
        }, {}

    calls = []

    def solve(*args, **kwargs):
        calls.append((args[4]["vectors"].shape[1], kwargs.get("smooth", True)))
        return deepcopy(s)

    def failed(*args):
        raise FileNotFoundError("missing trained weights")

    monkeypatch.setattr(job, "solve", solve)
    monkeypatch.setattr(job, "evidence", collect)
    monkeypatch.setattr(learned, "replace_positions", failed)
    info = job.write(
        tmp_path,
        job_id="models",
        match="test_qm1",
        frames=s["frames"],
        summary=dict(s["summary"], tracking_backend_used="detector"),
        roster={r["team_number"]: r["alliance"] for r in s["frames"][0]["robots"]},
        trace=[{"frame": f["frame_num"]} for f in s["frames"]],
        video=None,
        fps=30,
        views_at=None,
        models="learned",
        motion_fill=False,
    )
    assert calls == [(64, False), (128, True)]
    assert info["requested_models"] == "learned" and info["models"] == "standard"
    assert (
        info["status"] == "complete"
        and info["model_error"] == "missing trained weights"
    )
