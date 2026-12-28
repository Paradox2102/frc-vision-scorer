"""Black-box checks of the standalone Blood server in a disposable working directory."""

import os
import socket
import sqlite3
import subprocess
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
HOST = Path(
    os.getenv("PARALLAX_TEST_HOST", ROOT / ".parallax-dev/blood/parallax")
).resolve()


@pytest.fixture
def native_server(tmp_path):
    if not HOST.is_file():
        pytest.fail("Build the server first with bash web/host/build.sh")
    (tmp_path / "web").mkdir()
    (tmp_path / "web/static").symlink_to(ROOT / "web/static", target_is_directory=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    db = tmp_path / "matches.db"
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "FRC_PORT": str(port),
        "FRC_HOST": "127.0.0.1",
        "SAM3_TRACK_FPS": "6",
        "PARALLAX_DB_PATH": str(db),
    }
    with (
        subprocess.Popen([HOST], cwd=tmp_path, env=env) as proc,
        httpx.Client(
            base_url=f"http://127.0.0.1:{port}", timeout=4, trust_env=False
        ) as client,
    ):
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    pytest.fail(
                        f"Blood server exited during startup with {proc.returncode}"
                    )
                try:
                    if client.get("/").status_code == 200:
                        break
                except httpx.ConnectError:
                    pass
                time.sleep(0.025)
            else:
                pytest.fail("Native server failed to start")
            assert db.is_file()
            yield client, db
            assert proc.poll() is None
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()


def test_serve_native_assets(native_server):
    client, _ = native_server
    for url, file in [
        ("/", "index.html"),
        ("/calibrate", "calibrate.html"),
        ("/scouting", "scouting.html"),
        ("/favicon.ico", "brand/favicon.ico"),
        ("/static/brand/favicon.svg", "brand/favicon.svg"),
        ("/static/app.js", "app.js"),
    ]:
        resp = client.get(url)
        assert resp.status_code == 200, url
        assert resp.content == (ROOT / "web/static" / file).read_bytes()
    for url in ("/static/%2E%2E/app.py", "/static/a%2Fb", "/static/not-present"):
        assert client.get(url).status_code in (400, 404)


def test_settings_native_http(native_server, monkeypatch):
    from web import job_config

    client, _ = native_server
    monkeypatch.setattr(job_config, "_runtime_overrides", {})
    for knob in job_config.KNOBS:
        for key in [knob.env, *knob.env_aliases]:
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SAM3_TRACK_FPS", "6")
    before = client.get("/api/settings").json()
    assert before == {"knobs": job_config.describe_knobs()}
    for name, val in [("sam2_track_fps", 12), ("team_reader", "jev")]:
        changed = client.post("/api/settings", json={"name": name, "value": val})
        assert changed.status_code == 200
        job_config.set_runtime_override(name, val)
        expected = job_config.describe_knobs()
        assert changed.json()["knob"] in expected
        assert client.get("/api/settings").json() == {"knobs": expected}
    for data in ({}, {"name": "unknown"}, {"name": "sam3_track_fps", "value": -1}):
        assert client.post("/api/settings", json=data).status_code == 400
    assert client.post("/api/settings/reset").json() == {"ok": True}
    assert client.get("/api/settings").json() == before


def test_native_sqlite_roundtrip(native_server):
    client, db = native_server
    assert client.get("/api/history").json() == []
    assert client.get("/api/replays").json() == []
    assert client.get("/api/event/match/bad").status_code == 404
    with sqlite3.connect(db) as connection:
        connection.executescript("""
            INSERT INTO events (event_key,event_name,year) VALUES
                ('2026sample','Example',2026),('2026empty','Empty',2026);
            INSERT INTO matches(event_id,tba_match_key,comp_level,match_number)
                VALUES (1,'2026sample_qm7','qm',7);
            INSERT INTO match_robots(match_id,alliance,position,team_number)
                VALUES (1,'blue',1,'1234');
        """)
    events = client.get("/api/history/all").json()
    assert len(events) == 2
    assert sum(len(e["matches"]) for e in events) == 1
    match = client.get("/api/event/match/2026sample_qm7").json()
    assert match["robots"][0]["team_number"] == "1234"
    data = {
        "match_key": "2026sample_qm7",
        "notes": "Café — run 1",
        "blue_predicted_score": 44,
        "red_predicted_score": 31,
        "robots": [{"id": 1, "corrected_fuel_count": 7}],
    }
    resp = client.post("/api/match/save", json=data)
    assert resp.status_code == 200
    assert resp.json()["notes"] == data["notes"]
    assert resp.json()["robots"][0]["corrected_fuel_count"] == 7
    # The original history filter requires a recorded source, even with predictions.
    assert client.get("/api/history").json() == []
    assert client.post(
        "/api/match/save", json={**data, "video_source": "test.mp4"}
    ).is_success
    assert (
        client.get("/api/history").json()[0]["matches"][0]["blue_predicted_score"] == 44
    )
    assert client.post("/api/match/save", json={}).status_code == 400


def test_native_replay_download_and_seek(native_server, tmp_path):
    client, db = native_server
    payload = bytes(range(256)) * 4201
    (tmp_path / "video.mp4").write_bytes(payload)
    (tmp_path / "thumb.jpg").write_bytes(b"thumb")
    (tmp_path / "meta.json").write_text('{"summary":{"blue":33}}')
    with sqlite3.connect(db) as connection:
        connection.execute("""
            INSERT INTO replays(id,label,video_path,meta_path,thumb_path,status,render_status)
            VALUES ('test','Final / 1','video.mp4','meta.json','thumb.jpg','complete','rendered')
        """)
    url = "/api/replays/test"
    cards = client.get("/api/replays").json()
    assert cards[0]["video_url"] == url + "/video"
    assert client.get(url + "/thumb").content == b"thumb"
    doc = client.get(url).json()
    assert doc["replay_info"]["id"] == "test"
    assert doc["summary"]["blue"] == 33
    assert client.get(url + "/download/data").json() == {"summary": {"blue": 33}}
    assert client.get(url + "/download/orientation").status_code == 404
    for header, start, end in [
        ("bytes=0-0", 0, 1),
        ("bytes=135-210000", 135, 210001),
        ("bytes=-33", len(payload) - 33, len(payload)),
        ("bytes=1024000-", 1024000, len(payload)),
    ]:
        response = client.get(url + "/video", headers={"Range": header})
        assert response.status_code == 206, response.content[:200]
        assert (
            response.headers["content-range"]
            == f"bytes {start}-{end - 1}/{len(payload)}"
        )
        assert response.content == payload[start:end]
    assert (
        client.get(url + "/video", headers={"Range": "bytes=100-2"}).status_code == 416
    )
    full = client.get(url + "/download/video")
    assert "attachment" in full.headers["content-disposition"]
    assert full.content == payload
    (tmp_path / "render.json").write_text(
        '{"replay_id":"test","orientation":{"status":"available"}}'
    )
    (tmp_path / "orientation.json").write_text('{"poses":[]}')
    assert (
        client.get(url).json()["replay_info"]["render_stats"]["orientation"]["status"]
        == "unavailable"
    )
    (tmp_path / "hud.orientation.mp4").write_bytes(b"orientation")
    assert client.get(url + "/download/orientation").json() == {"poses": []}
    assert client.get(url + "/video?orientation=true").content == b"orientation"
