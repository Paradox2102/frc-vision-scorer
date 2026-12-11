"""Offline tests for scripts/announcer_backfill.py: fake TBA, temp replay DB,
fake judge server (web.frc_judge.server.make_handler + fake backend)."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sqlite3
import subprocess
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from web import announcer
from web.frc_judge import server as judge_server

REPO = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("announcer_backfill", REPO / "scripts" / "announcer_backfill.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bf = _load_script()

EVENT = {
    "event_key": "2026tst",
    "teams": {"254": {"name": "The Cheesy Poofs"}, "166": {"name": "Chop Shop"},
              "8613": {"name": "Team 8613"}},
    "matches": [
        {"key": "2026tst_qm1", "red_teams": ["254", "8613", "1"], "blue_teams": ["166", "2", "3"]},
        {"key": "2026tst_qm2", "red_teams": ["254", "8613", "1"], "blue_teams": ["166", "2", "3"]},
        {"key": "2026tst_qm3", "red_teams": ["254", "8613", "1"], "blue_teams": ["166", "2", "3"]},
    ],
}


class FakeBackend:
    name = "fake-judge"

    def __init__(self):
        self.calls = []

    def transcribe(self, media_path, prompt, language):
        self.calls.append(("transcribe", media_path, prompt))
        words = [[1.0 + 0.4 * i, 1.35 + 0.4 * i, w]
                 for i, w in enumerate("Oh no 166 looks dead on the field.".split())]
        return {"model": "whisper-fake", "duration_s": 5.0, "words": words}

    def generate(self, prompt, max_new_tokens):
        self.calls.append(("generate", prompt))
        return {"text": json.dumps([{"t": 1.0, "team": "166", "type": "dead",
                                     "quote": "166 looks dead on the field"}]),
                "input_tokens": 1, "output_tokens": 1}


@pytest.fixture
def env(tmp_path, monkeypatch):
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("ffmpeg/ffprobe not installed")
    vids = tmp_path / "videos"
    vids.mkdir()
    gen = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=32x32:d=0.5"]
    replay_src = tmp_path / "upload_qm1.mp4"
    subprocess.run(gen + ["-f", "lavfi", "-i", "sine=d=0.5", "-shortest", str(replay_src)], check=True)
    subprocess.run(gen + ["-f", "lavfi", "-i", "sine=d=0.5", "-shortest", str(vids / "2026tst_qm2.mp4")], check=True)
    subprocess.run(gen + [str(vids / "2026tst_qm3.mp4")], check=True)  # no audio

    db = tmp_path / "frc_scorer.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE replays (id TEXT PRIMARY KEY, created_at TEXT, match_key TEXT, "
                "status TEXT, source_video_path TEXT)")
    con.executemany("INSERT INTO replays VALUES (?,?,?,?,?)", [
        ("a", "2026-12-01T00:00:00", "2026tst_qm1", "complete", str(replay_src)),
        ("b", "2026-12-02T00:00:00", "2026tst_qm1", "complete", str(tmp_path / "gone.mp4")),
        ("c", "2026-12-03T00:00:00", "2026tst_qm1", "partial", str(vids / "2026tst_qm2.mp4")),
    ])
    con.commit()
    con.close()

    async def fake_load(key):
        assert key == "2026tst"
        return EVENT

    monkeypatch.setattr(bf, "DB_PATH", db)
    monkeypatch.setattr(bf, "VIDEOS_DIR", vids)
    monkeypatch.setattr(bf.tba, "load_event_data", fake_load)
    monkeypatch.setattr(bf, "active_job", lambda: None)
    monkeypatch.setenv("ANNOUNCER_DATA_DIR", str(tmp_path / "ann"))

    backend = FakeBackend()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), judge_server.make_handler(backend, threading.Lock()))
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    th.start()
    try:
        yield {"url": f"http://127.0.0.1:{srv.server_address[1]}", "backend": backend,
               "replay_src": replay_src, "tmp": tmp_path}
    finally:
        srv.shutdown()
        srv.server_close()


def test_backfill_runs_skips_and_saves(env, capsys):
    rc = bf.main(["--event", "2026tst", "--judge-url", env["url"]])
    out = capsys.readouterr().out
    assert rc == 0
    # qm1 from the newest complete replay whose source exists; qm2 from data/videos; qm3 has no audio
    tcalls = [c for c in env["backend"].calls if c[0] == "transcribe"]
    assert [Path(c[1]).name for c in tcalls] == ["upload_qm1.mp4", "2026tst_qm2.mp4"]
    assert "254 The Cheesy Poofs" in tcalls[0][2] and "8613," in tcalls[0][2]
    assert "2026tst_qm3" in out and "no audio stream" in out
    doc = announcer.load_doc("2026tst", "2026tst_qm1")
    assert doc["events"][0]["team"] == "166" and doc["events"][0]["matched"] is True
    assert doc["roster"]["8613"]["nickname"] is None
    assert announcer.load_doc("2026tst", "2026tst_qm2") is not None
    assert "done: 2 run, 1 skipped, 0 failed; 2 events" in out

    # second run skips existing docs; --force + --matches redoes just one
    env["backend"].calls.clear()
    assert bf.main(["--event", "2026tst", "--judge-url", env["url"]]) == 0
    assert env["backend"].calls == []
    assert bf.main(["--event", "2026tst", "--judge-url", env["url"], "--matches", "qm2", "--force"]) == 0
    assert [Path(c[1]).name for c in env["backend"].calls if c[0] == "transcribe"] == ["2026tst_qm2.mp4"]


def test_backfill_limit(env, capsys):
    assert bf.main(["--event", "2026tst", "--judge-url", env["url"], "--limit", "1"]) == 0
    assert len([c for c in env["backend"].calls if c[0] == "transcribe"]) == 1
    assert "--limit 1 reached" in capsys.readouterr().out


def test_backfill_stops_when_pipeline_busy(env, monkeypatch, capsys):
    monkeypatch.setattr(bf, "active_job", lambda: {"job_id": "j1", "match_key": "2026tst_qm9", "status": "running"})
    assert bf.main(["--event", "2026tst", "--judge-url", env["url"]]) == 0
    out = capsys.readouterr().out
    assert "pipeline job j1" in out and "resume" in out
    assert env["backend"].calls == []
    # --allow-busy ignores it
    assert bf.main(["--event", "2026tst", "--judge-url", env["url"], "--allow-busy", "--matches", "qm1"]) == 0
    assert env["backend"].calls


def test_backfill_unknown_match_is_setup_error(env, capsys):
    assert bf.main(["--event", "2026tst", "--judge-url", env["url"], "--matches", "qm99"]) == 2
    assert "qm99" in capsys.readouterr().err


def test_backfill_starts_and_stops_only_its_own_judge(env, monkeypatch):
    calls = []
    up = {"v": False}

    async def fake_start(**kw):
        calls.append("start")
        up["v"] = True
        return True

    async def fake_stop(**kw):
        calls.append("stop")
        return True

    real_healthy = bf.judge_healthy
    monkeypatch.setattr(bf, "judge_healthy", lambda url: up["v"] and real_healthy(url))
    monkeypatch.setattr(bf.judge_lifecycle, "ensure_started", fake_start)
    monkeypatch.setattr(bf.judge_lifecycle, "ensure_stopped", fake_stop)
    assert bf.main(["--event", "2026tst", "--judge-url", env["url"], "--matches", "qm1"]) == 0
    assert calls == ["start", "stop"]

    calls.clear()
    assert bf.main(["--event", "2026tst", "--judge-url", env["url"], "--matches", "qm2", "--keep-judge"]) == 0
    assert calls == []  # already up: neither started nor stopped

    calls.clear()
    up["v"] = False
    assert bf.main(["--event", "2026tst", "--judge-url", env["url"], "--matches", "qm1",
                    "--force", "--keep-judge"]) == 0
    assert calls == ["start"]


def test_active_job_connection_refused_is_not_busy(monkeypatch):
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    monkeypatch.setattr(bf, "APP_ACTIVE_JOB_URL", f"http://127.0.0.1:{port}/api/job/active")
    assert bf.active_job() is None


def test_match_key_helpers():
    assert bf.full_match_key("2026cur", "qm8") == "2026cur_qm8"
    assert bf.full_match_key("2026cur", "2026cur_f1m1") == "2026cur_f1m1"
    assert bf.short_name("2026cur", "2026cur_f1m1") == "f1m1"
