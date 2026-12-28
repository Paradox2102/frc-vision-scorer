"""Whole-match companion files in native development and scoring commands."""

import json

import pytest

from tests.test_native_dev import MATCH, dev, replay, write_json  # noqa: F401
from tests.test_native_launcher import BIN, machine, run  # noqa: F401
from tests.test_native_pod_job import JOB, pod  # noqa: F401


def saved_whole(root, name, job, *, tracking=2.5, solver=1.0):
    replay(root, job, True)
    path = root / "web/replays" / job / "meta.json"
    doc = json.loads(path.read_text())
    doc["summary"].update(
        tracking_backend_used="detector",
        timings={"detector_tracking": tracking, "whole_match": solver},
        camera_orientation={"main": {"status": "normal"}},
        corner_calibration={"left": {"version_id": "c1"}},
        processing_ranges=[[0, 16]],
        periods=[{"label": "auto", "start_frame": 0, "end_frame": 16}],
        fps=3.75,
        whole_match={
            "status": "complete",
            "file": "whole_match.json",
            "roster": {"42": "blue", "81": "red"},
        },
    )
    write_json(path, doc)
    doc["summary"].update(replay_id=job, match_key=MATCH)
    for i, frame in enumerate(doc["frames"]):
        frame["robots"][0]["state"] = "estimated" if i == 1 else "visible"
    write_json(path.with_name("whole_match.json"), doc)
    folder = root / ".parallax-dev/runs" / name
    write_json(
        folder / "input.json",
        {
            "settings": {"whole_match": True, "tracking_backend": "detector"},
            "fingerprint": "same",
            "match": MATCH,
        },
    )
    write_json(
        folder / "job.json",
        {
            "job_id": job,
            "match_key": MATCH,
            "status": "done",
            "wall_final_s": 5.5,
            "replay": {
                "red_teams": [81],
                "blue_teams": [42 if name == "one" else 41],
                "status": "complete",
                "match_key": MATCH,
            },
        },
    )
    return path, doc


def test_select_whole_match_and_compare(dev, tmp_path, machine):
    path, doc = saved_whole(tmp_path, "one", "aabb-1234")
    saved_whole(tmp_path, "two", "ccdd-5678", tracking=1.0, solver=1.5)
    args = ("evaluate", "whole-meta", str(path), "aabb-1234", MATCH)
    assert json.loads(run(tmp_path, machine, *args)) == doc
    selected = json.loads(run(tmp_path, machine, *args, "--measured-only"))
    assert [len(f["robots"]) for f in selected["frames"]] == [1, 0, 1]
    assert selected["summary"] == doc["summary"]
    assert json.loads(path.with_name("whole_match.json").read_text()) == doc
    baseline = ("evaluate", "--replay", "aabb", "--json")
    assert "whole_match" not in json.loads(dev(*baseline))["params"]
    full = json.loads(dev(*baseline, "--whole-match"))
    assert full["params"]["measured_only"] is False
    assert full["headline"]["coverage"] == 1.0
    measured = ("--whole-match", "--measured-only")
    via_name = json.loads(dev("evaluate", "--name", "one", "--json", *measured))
    assert via_name["params"]["measured_only"]
    assert via_name["headline"]["coverage"] == 0.5
    direct = json.loads(run(tmp_path, machine, "evaluate", "score", "--replay", "aabb", *measured))
    assert direct["headline"] == via_name["headline"]
    comp = json.loads(dev("compare", "one", "two", *measured, "--json"))
    assert comp["whole_match"] and comp["measured_only"]
    assert comp["delta"]["whole_match_s"] == 0.5
    assert comp["delta"]["tracking_s"] == -1.5
    assert comp["delta"]["coverage"] == 0.0
    assert "Whole-match paths (measured only)" in dev("compare", "one", "two", *measured)
    dev(*baseline, "--measured-only", code=1)
    run(tmp_path, machine, "evaluate", "score", "--replay", "aabb", "--measured-only", code=1)


def test_reject_stale_or_missing_whole_paths(dev, tmp_path, machine):
    path, doc = saved_whole(tmp_path, "one", "aabb-1234")
    companion = path.with_name("whole_match.json")
    original = json.loads(path.read_text())
    original["summary"]["degradation_warnings"] = [{"component": "detector"}]
    write_json(path, original)
    result = json.loads(dev("evaluate", "--replay", "aabb", "--whole-match", "--json"))
    assert any("Degraded detector" in row for row in result["warnings"])
    args = ("evaluate", "whole-meta", str(path), "aabb-1234", MATCH)
    for key, bad in {
        "match_key": "2026abc_qm4",
        "replay_id": "other",
        "processing_ranges": [[0, 15]],
        "periods": [],
        "fps": 10,
        "whole_match": {"status": "failed"},
    }.items():
        write_json(companion, {**doc, "summary": {**doc["summary"], key: bad}})
        run(tmp_path, machine, *args, code=1)
    write_json(companion, {**doc, "frames": list(reversed(doc["frames"]))})
    dev("evaluate", "--name", "one", "--whole-match", code=1)
    companion.unlink()
    dev("evaluate", "--name", "one", code=1)
    dev("evaluate", "--replay", "aabb", "--whole-match", code=1)
    # Existing replay scoring still has the original timeline.
    assert json.loads(dev("evaluate", "--replay", "aabb", "--json"))["headline"]["coverage"] == 1


@pytest.mark.parametrize("fault", ["orientation", "calibration", "frames", "timing", "warning"])
def test_compare_rejects_inconsistent_views_or_failed_detector(dev, tmp_path, fault):
    saved_whole(tmp_path, "one", "aabb-1234")
    path, paths = saved_whole(tmp_path, "two", "ccdd-5678")
    original = json.loads(path.read_text())
    summary = original["summary"]
    if fault == "orientation":
        summary["camera_orientation"]["main"]["status"] = "mirrored"
    elif fault == "calibration":
        summary["corner_calibration"]["left"]["version_id"] = "c2"
    elif fault == "frames":
        original["frames"][1]["frame_num"] = 7
        paths["frames"][1]["frame_num"] = 7
        write_json(path.with_name("whole_match.json"), paths)
    elif fault == "timing":
        del summary["timings"]["detector_tracking"]
    else:
        summary["degradation_warnings"] = [{"component": "detector"}]
    write_json(path, original)
    dev("compare", "one", "two", "--whole-match", code=1)


def test_load_replay_and_score_bridge(dev, tmp_path, monkeypatch):
    from scripts import score_ground_truth as gt

    saved_whole(tmp_path, "one", "aabb-1234")
    monkeypatch.setenv("PARALLAX_TEST_LAUNCHER", str(BIN))
    monkeypatch.setattr(gt, "DB_PATH", tmp_path / "frc_scorer.db")
    monkeypatch.setattr(gt, "REPLAYS_DIR", tmp_path / "web/replays")
    opts = {"whole_match": True, "measured_only": True}
    track = gt.load_replay(gt.replay_row("aabb"), **opts)
    assert list(track.frame_nums) == [0, 8, 16]
    assert track.teams[:, 0].tolist() == ["42", None, "42"]
    score = gt.score_replay("aabb", gt_dir=tmp_path / "data/eval/ground_truth", **opts)
    assert score["headline"]["coverage"] == 0.5


@pytest.mark.parametrize("explicit", [False, True])
def test_pod_fallback_requires_explicit_solver_request(tmp_path, machine, pod, explicit):
    def publish(labels=True):
        original(labels)
        meta = pod.app / "web/replays" / JOB / "meta.json"
        row = json.loads(meta.read_text())
        row["summary"].update(config={"whole_match": True}, whole_match={"status": "failed"})
        write_json(meta, row)

    original = pod.publish
    pod.publish = publish
    flags = ["--config-json", '{"whole_match":true}'] if explicit else []
    run(tmp_path, machine, *pod.args(*flags), code=int(explicit))
    record = pod.result()
    if explicit:
        assert "Missing whole-match result" in record["error"]
    else:
        assert record["status"] == "done" and record["error"] is None
