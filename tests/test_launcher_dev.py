"""Contributor commands against temporary footage and local replay records."""

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from launcher import dev
from launcher.__main__ import main
from scripts import contributor_docs, score_ground_truth
from tests.test_gt_scoring import gt, meta
from web import job_config
from web.field import auto_calibrate


def test_contributor_entry_points():
    assert (dev.ROOT / "CLAUDE.md").read_text().strip() == "@AGENTS.md"
    assert (dev.ROOT / "AGENTS.md").is_file()
    for path, text in contributor_docs.outputs():
        assert path.read_text() == text
    assert {k.status for k in job_config.KNOBS} == {
        "Supported",
        "Experimental",
        "Legacy",
        "Deprecated",
    }
    assert {key: dev.labels(key) for key in dev.MATCHES} == {
        "2026cur_qm8": 5,
        "2026cur_qm11": 0,
        "2026casnd_qm14": 6,
        "2026hop_qm45": 6,
        "2025hop_qm2": 6,
    }


MATCH = "2026cur_qm8"


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(dev, "ROOT", tmp_path)
    monkeypatch.setattr(dev, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(auto_calibrate, "FOOTAGE_DIRS", [tmp_path / "data/videos"])
    monkeypatch.setattr(dev, "probe", lambda path: "test recording")
    monkeypatch.setenv("PARALLAX_CONFIG_DIR", str(tmp_path / "prefs"))
    video = tmp_path / "source.mp4"
    video.write_bytes(b"test video")
    return video


def test_prepare_and_validate_before_submission(local, monkeypatch):
    with pytest.raises(ValueError, match="match key"):
        main(["dev", "prepare", "../escape", "--video", str(local)])
    with pytest.raises(ValueError, match="Missing footage"):
        main(["dev", "run", MATCH, "--dry-run"])
    main(["dev", "prepare", MATCH, "--video", str(local)])
    copied = auto_calibrate.local_video_for(MATCH)
    assert copied.read_bytes() == local.read_bytes()
    with pytest.raises(ValueError, match="Existing recording"):
        dev.prepare(MATCH, local)
    monkeypatch.setattr(
        dev, "request", lambda *a: pytest.fail("unexpected server request")
    )
    assert main(["dev", "run", MATCH, "--dry-run"]) == 0
    with pytest.raises(TypeError, match="JSON object"):
        main(["dev", "run", MATCH, "--dry-run", "--config-json", "[]"])
    for invalid in ('{"typo":5}', '{"sam3_track_fps":-1}'):
        with pytest.raises(ValueError):
            main(["dev", "run", MATCH, "--dry-run", "--config-json", invalid])
    with pytest.raises(ValueError, match="run name"):
        dev.run_dir("../outside")
    assert not dev.RUNS.exists()


def test_failed_import_leaves_no_cache(local, monkeypatch):
    def fail(path):
        raise ValueError("cannot decode")

    monkeypatch.setattr(dev, "probe", fail)
    with pytest.raises(ValueError, match="decode"):
        dev.prepare(MATCH, local)
    assert not auto_calibrate.local_video_for(MATCH)


def test_prepare_download_and_reuse(local, monkeypatch):
    from web import tba

    monkeypatch.setenv("TBA_API_KEY", "example")

    async def match(key):
        assert key == MATCH
        return {"videos": [{"type": "youtube", "key": "abc"}]}

    def download(key, path):
        assert key == "abc"
        path.write_bytes(local.read_bytes())

    monkeypatch.setattr(tba, "get_match", match)
    monkeypatch.setattr(auto_calibrate, "download_match_video", download)
    dev.prepare(MATCH, None)
    monkeypatch.setattr(
        dev, "download", lambda *args: pytest.fail("duplicate download")
    )
    dev.prepare(MATCH, None)
    assert auto_calibrate.local_video_for(MATCH).read_bytes() == local.read_bytes()


def test_server_requires_idle_roster_and_review(monkeypatch):
    roster = {"key": MATCH, "blue_teams": [1, 2, 3], "red_teams": []}
    review = {"running": False, "cameras": {"main": {"status": "ready"}}}
    replies = {
        "/api/job/active": {"job_id": "busy"},
        "/api/status": {"event_key": "2026cur"},
        "/api/event/current": {"matches": [roster]},
        "/api/calibration/auto/status?event=2026cur": review,
        "/api/calibration/versions?event=2026cur": {"versions": [{}]},
        "/api/settings": {"knobs": [{"name": "sam3_track_fps", "effective": 10}]},
    }
    monkeypatch.setattr(dev, "request", lambda base, route: replies[route])
    with pytest.raises(ValueError, match="busy"):
        dev.ready("base", MATCH)
    replies["/api/job/active"].clear()
    with pytest.raises(ValueError, match="roster"):
        dev.ready("base", MATCH)
    roster["red_teams"] = [4, 5, 6]
    with pytest.raises(ValueError, match="/calibrate"):
        dev.ready("base", MATCH)
    review["cameras"]["main"]["status"] = "verified"
    assert dev.ready("base", MATCH) == {"sam3_track_fps": 10}


def test_named_run_and_score(local, tmp_path, monkeypatch, capsys):
    dev.prepare(MATCH, local)
    settings = {k.name: k.default for k in job_config.KNOBS}
    settings.update(sam3_track_fps=10, window_labels=True, gdrive_upload=True,
                    tracking_backend="sam3", whole_match=False)
    monkeypatch.setattr(dev, "ready", lambda base, match: settings)
    monkeypatch.setattr(score_ground_truth, "DB_PATH", tmp_path / "frc_scorer.db")
    monkeypatch.setattr(score_ground_truth, "REPLAYS_DIR", tmp_path / "web/replays")
    docs = [gt("100", [(0, "visible", (1, 2)), (60, "visible", (1, 2))], t0=0)]
    monkeypatch.setattr(score_ground_truth, "list_gt", lambda *args: docs)
    ids = iter(["abc1", "abc2"])

    def submit(cmd, **kwargs):
        if cmd[0] == "git":
            return SimpleNamespace(stdout="123456")
        assert "--loaded-event" in cmd and "--no-profile" in cmd
        cfg = json.loads(cmd[cmd.index("--config-json") + 1])
        assert not cfg["gdrive_upload"] and not cfg["gdrive_upload_video"]
        job_id = next(ids)
        replay = {
            "match_key": MATCH,
            "status": "complete",
            "red_teams": "[1,2,3]",
            "blue_teams": "[4,5,6]",
        }
        job = {
            "status": "done",
            "match_key": MATCH,
            "job_id": job_id,
            "replay": replay,
            "wall_final_s": cfg["sam3_track_fps"] * 2,
            "timings": {"sam3_tracking": 1, "analysis_loop": cfg["sam3_track_fps"]},
        }
        path = score_ground_truth.REPLAYS_DIR / job_id / "meta.json"
        path.parent.mkdir(parents=True)
        data = meta({f: [("B1", "100", (1, 2))] for f in range(0, 65, 8)})
        data["summary"].update(
            window_labels={"request_errors": 0},
            tracking_backend_used="sam3",
            calibration_version="main1",
        )
        path.write_text(json.dumps(data))
        with sqlite3.connect(score_ground_truth.DB_PATH) as db:
            db.execute(
                f"CREATE TABLE IF NOT EXISTS replays ({score_ground_truth._COLS})"
            )
            db.execute(
                "INSERT INTO replays VALUES (?,0,?,NULL,NULL,'complete')",
                (job_id, MATCH),
            )

        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(job))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(dev.subprocess, "run", submit)
    main(["dev", "run", MATCH, "--name", "baseline"])
    with pytest.raises(ValueError, match="already exists"):
        main(["dev", "run", MATCH, "--name", "baseline"])
    main(
        [
            "dev",
            "run",
            MATCH,
            "--name",
            "candidate",
            "--config-json",
            '{"sam3_track_fps":5}',
        ]
    )
    capsys.readouterr()
    main(["dev", "evaluate", "--latest", "--json"])
    assert json.loads(capsys.readouterr().out)["replay_id"] == "abc2"
    main(["dev", "compare", "baseline", "candidate", "--json"])
    result = json.loads(capsys.readouterr().out)
    assert result["changed"] == {"sam3_track_fps": [10, 5]}
    assert result["delta"]["time_s"] == -10
    assert result["delta"]["analysis_loop_s"] == -5
    assert result["baseline"]["label_correct"] == 1
    a, b = dev.saved("baseline"), dev.saved("candidate")
    for key in ("match", "fingerprint", "roster", "calibration"):
        with pytest.raises(ValueError, match=key):
            dev.comparison(a, {**b, key: "different"})
    b["settings"]["auto_period_only"] = True
    with pytest.raises(ValueError, match="auto-only"):
        dev.comparison(a, b)
    with pytest.raises(ValueError, match="No complete whole-match"):
        main(["dev", "evaluate", "--latest", "--whole-match"])
    with pytest.raises(ValueError, match="with --whole-match"):
        main(["dev", "evaluate", "--latest", "--measured-only"])
    for rid in ("abc1", "abc2"):
        path = score_ground_truth.REPLAYS_DIR / rid / "meta.json"
        replay = dev.read(path)
        replay["summary"]["whole_match"] = {"status": "complete"}
        path.write_text(json.dumps(replay))
        replay["summary"].update(replay_id=rid, match_key=MATCH)
        for frame in replay["frames"]:
            frame["robots"][0].update(
                state="estimated" if frame["frame_num"] >= 32 else "visible",
                team_number="200" if rid == "abc1" else "100",
            )
        path.with_name("whole_match.json").write_text(json.dumps(replay))
    capsys.readouterr()
    main(["dev", "compare", "baseline", "candidate", "--whole-match", "--json"])
    result = json.loads(capsys.readouterr().out)
    assert result["delta"]["label_correct"] == 1
    for key in ("corner_versions", "orientation"):
        with pytest.raises(ValueError, match=key):
            dev.comparison(
                dev.saved("baseline"),
                {**dev.saved("candidate"), key: {"left": "changed"}},
                whole_match=True,
            )
    main(
        [
            "dev",
            "evaluate",
            "--replay",
            "abc2",
            "--whole-match",
            "--measured-only",
            "--json",
        ]
    )
    measured = json.loads(capsys.readouterr().out)
    assert measured["params"]["measured_only"]
    assert 0 < measured["headline"]["coverage"] < 1
    assert dev.evaluate("abc1")["headline"]["label_correct"] == 1
    replay["summary"]["replay_id"] = "abc1"
    path.with_name("whole_match.json").write_text(json.dumps(replay))
    with pytest.raises(ValueError, match="do not match"):
        dev.evaluate("abc2", whole_match=True)

    path = score_ground_truth.REPLAYS_DIR / "abc1/meta.json"
    replay = dev.read(path)
    replay["summary"]["window_labels"]["request_errors"] = 32
    path.write_text(json.dumps(replay))
    with pytest.raises(ValueError, match="Degraded"):
        main(["dev", "compare", "baseline", "candidate"])
    main(["dev", "evaluate", "--replay", "abc1", "--json"])
    assert any("Degraded" in w for w in json.loads(capsys.readouterr().out)["warnings"])


@pytest.mark.parametrize(
    "fields",
    [
        {"window_labels": {"request_errors": 1}},
        {"window_labels": {"aborted": "timeout"}},
        {"window_labels": {"lineup_failed": "offline"}},
        {"tracking_backend_used": "kalman"},
        {"degradation_warnings": [{"component": "sam3"}]},
        {"degradation_warnings": [{"component": "detector"}]},
        {"degradation_warnings": [{"component": "whole_match"}]},
        {"stopped": True},
    ],
)
def test_degraded_run_is_not_comparable(local, fields):
    path = dev.ROOT / "web/replays/abc/meta.json"
    path.parent.mkdir(parents=True)
    data = {
        "window_labels": {"request_errors": 0},
        "timings": {"sam3_tracking": 1},
        **fields,
    }
    path.write_text(json.dumps({"summary": data}))
    job = {
        "status": "done",
        "job_id": "abc",
        "match_key": MATCH,
        "replay": {"status": "complete", "match_key": MATCH},
    }
    with pytest.raises(ValueError):
        dev.verify(
            job,
            {
                "match": MATCH,
                "settings": {"window_labels": True, "tracking_backend": "sam3"},
            },
        )


def test_detector_experiment_requires_timing_and_file(local):
    path = dev.ROOT / "web/replays/abc/meta.json"
    path.parent.mkdir(parents=True)
    job = {
        "status": "done",
        "job_id": "abc",
        "match_key": MATCH,
        "replay": {"status": "complete", "match_key": MATCH},
    }
    record = {
        "match": MATCH,
        "settings": {
            "window_labels": False,
            "tracking_backend": "detector",
            "whole_match": True,
        },
    }
    data = {"tracking_backend_used": "detector", "timings": {"sam3_tracking": 3}}
    path.write_text(json.dumps({"summary": data}))
    with pytest.raises(ValueError, match="detector tracking"):
        dev.verify(job, record)
    data.update(timings={"detector_tracking": 3}, whole_match={"status": "complete"})
    path.write_text(json.dumps({"summary": data}))
    with pytest.raises(ValueError, match="Missing whole-match"):
        dev.verify(job, record)
    # A cloud transfer must be complete in its own staging folder.
    staging = dev.ROOT / "incoming"
    staging.mkdir()
    (staging / "meta.json").write_text(path.read_text())
    (staging / "whole_match.json").write_text("{}")
    assert dev.verify(job, record, replay_dir=staging) == data
    (staging / "whole_match.json").unlink()
    path.with_name("whole_match.json").write_text("{}")
    with pytest.raises(ValueError, match="Missing whole-match"):
        dev.verify(job, record, replay_dir=staging)
    assert dev.verify(job, record) == data
    record["settings"]["whole_match_reuse"] = True
    with pytest.raises(ValueError, match="no matching analysis evidence"):
        dev.verify(job, record)
    data["whole_match"].update(reused=False, reuse_error="Unexpected analysis frame")
    path.write_text(json.dumps({"summary": data}))
    with pytest.raises(ValueError, match="Unexpected analysis frame"):
        dev.verify(job, record)
    data["whole_match"].update(reused=True, reuse_error=None)
    path.write_text(json.dumps({"summary": data}))
    assert dev.verify(job, record) == data
