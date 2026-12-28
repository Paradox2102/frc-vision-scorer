"""Black-box checks of the standalone Blood server in a disposable working directory."""

import gzip
import hashlib
import json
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


def local_reader(root, request):
    """Real loopback HTTP, model answers only. The host must manage its lifetime."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    class Judge(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            assert self.path == "/healthz"
            self.send_response(200 if (root / "active.pid").exists() else 503)
            self.end_headers()

        def do_POST(self):
            assert self.path == "/v1/systemone"
            assert (root / "active.pid").exists()
            assert not self.headers.get("Authorization")
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body
            answers = {
                "team": {"probabilities": {"3128": 0.99, "unreadable": 0.01}},
                "surface": {"choice": "bumper", "confidence": 0.99},
            }
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"answers": answers}).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Judge)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    request.addfinalizer(server.server_close)
    request.addfinalizer(server.shutdown)
    port = server.server_port
    (root / ".env").write_text(
        f"JEV_URL=http://127.0.0.1:{port}/v1/systemone\n"
        "FRC_JUDGE_START_TIMEOUT=2\nFRC_JUDGE_STOP_TIMEOUT=1\n"
        "FRC_JUDGE_PID=active.pid\nFRC_JUDGE_MODEL=from_project\n"
        "JEV_TYPESAFE_API_TOKEN=unused-credential\nTBA_API_KEY=unused-sports-key\n"
    )
    (root / "web/start_judge.sh").write_text("""set -eu
test "$FRC_JUDGE_MODEL" = from_project
test -z "${TBA_API_KEY:-}${JEV_TYPESAFE_API_TOKEN:-}"
test -n "$PARALLAX_JUDGE_SCOPE"
echo "$PARALLAX_JUDGE_SCOPE" > "$FRC_JUDGE_PID"
echo started >> transitions
echo 'Started FRC Judge'
""")
    (root / "web/stop_judge.sh").write_text("""set -eu
test "$(cat "$FRC_JUDGE_PID")" = "$PARALLAX_JUDGE_SCOPE"
rm "$FRC_JUDGE_PID"
echo stopped >> transitions
""")


@pytest.fixture
def native_server(tmp_path, request):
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
        "AUTO_CALIB_ON_LOAD": "0",
        "VLM_SERVER_URL": "http://127.0.0.1:1/v1",
        "SAM3_TRACK_FPS": "6",
        "MAX_CONCURRENT_JOBS": str(getattr(request, "param", 1)),
        "PARALLAX_DB_PATH": str(db),
    }
    mode = getattr(request, "param", 1)
    if isinstance(mode, str):
        env["ROBOT_EMBEDDER_MODEL"] = "fixture/dino"
        env["MAX_CONCURRENT_JOBS"] = "1"
    if mode in ("s4_cpu", "s4_accelerator"):
        checkpoint = tmp_path / "data/teacher/models/s4_embedder.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.touch()
        if mode == "s4_accelerator":
            (tmp_path / "fake_accelerator").touch()
    if mode in ("warm", "exclusive"):
        local_reader(tmp_path, request)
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
            if mode in ("warm", "exclusive") and (tmp_path / "transitions").exists():
                assert not (tmp_path / "active.pid").exists()
                assert (tmp_path / "transitions").read_text().splitlines() == [
                    "started",
                    "stopped",
                ]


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


def test_settings_native_http(native_server):
    client, _ = native_server
    before = client.get("/api/settings").json()
    entries = {k["name"]: k for k in before["knobs"]}
    assert len(entries) >= 213
    assert entries["sam3_track_fps"]["effective"] == 6
    for name, val in [("sam2_track_fps", 12), ("team_reader", "jev")]:
        changed = client.post("/api/settings", json={"name": name, "value": val})
        assert changed.status_code == 200
        row = changed.json()["knob"]
        assert row["effective"] == val and row["source"] == "runtime"
        assert row in client.get("/api/settings").json()["knobs"]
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


def test_native_corrections_and_gallery(native_server, tmp_path):
    client, db = native_server
    replay = tmp_path / "web/replays/one"
    replay.mkdir(parents=True)
    (replay / "video.mp4").write_bytes(b"video")
    meta = replay / "meta.json"
    meta.write_text('{"summary":{"slot_labels":[{"slot":0,"team_number":"111"}]}}')
    with sqlite3.connect(db) as conn:
        conn.execute(
            """
            INSERT INTO replays (id,video_path,meta_path,event_key,match_key,blue_teams,red_teams)
            VALUES ('one',?,?,'2026cur','2026cur_qm8','[111,100]','[]')
        """,
            (str(replay / "video.mp4"), str(meta)),
        )
        conn.execute("""
            INSERT INTO match_robot_identity (job_id,identity_id,slot,alliance,team_number)
            VALUES ('one',7,0,'blue','111')
        """)
        conn.execute("""
            INSERT INTO match_robot_crop (job_id,identity_id,embedding,image,embed_model)
            VALUES ('one',7,X'0001',X'0002','timm/vit_small_patch16_dinov3.lvd1689m')
        """)
    api = "/api/replays/one"
    identities = client.get(api + "/identities")
    assert identities.json()["robots"][0]["team_number"] == "111"
    assert "embedding" not in identities.text
    result = client.post(api + "/correct", json={"slot": 0, "team_number": 222})
    assert result.json()["verified_exemplars"] == 1
    assert (
        client.post(api + "/correct", json={"slot": 3, "team_number": 222}).status_code
        == 404
    )
    gallery = "/api/gallery?event_key=2026cur"
    response = client.get(gallery)
    assert "embedding" not in response.text
    entry = response.json()["exemplars"][0]
    assert entry["verified"] and entry["team"] == "222"
    assert entry["match_teams"] == ["222", "100"]
    card = f"/api/gallery/{entry['id']}"
    assert client.post(card, json={"alliance_color": "green"}).status_code == 400
    assert client.post(card, json={"team": 333, "verified": False}).status_code == 200
    updated = client.get(gallery).json()["exemplars"][0]
    assert updated["team"] == "333" and not updated["verified"]
    assert client.delete(card).json()["status"] == "deleted"
    assert client.get(gallery).json()["exemplars"] == []
    client.post(api + "/correct", json={"identity_id": 7, "team_number": "11"})
    assert client.delete(gallery).json()["removed"] == 1
    assert client.delete(api).json()["status"] == "deleted"
    assert not replay.exists()
    assert client.delete(api).status_code == 404


def test_native_model_pickers(native_server, tmp_path):
    client, _ = native_server
    snapshot = (
        tmp_path
        / ".cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/abc"
    )
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    readers = client.get("/api/vlm_models").json()
    assert readers["default_reader"] == "jev"
    assert readers["default"] == readers["models"][0]["key"] == "qwen3-vl-4b"
    assert readers["models"][0]["status"] == "ready"
    assert readers["models"][1]["status"] == "needs_download"
    assert readers["local_judge"]
    for name, value in [("team_reader", "local"), ("robot_orientation", True)]:
        assert client.post(
            "/api/settings", json={"name": name, "value": value}
        ).is_success
    assert client.get("/api/vlm_models").json()["default_reader"] == "local"
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/sam2.1_hiera_small.pt").touch()
    (tmp_path / ".venv-vllm/bin").mkdir(parents=True)
    (tmp_path / ".venv-vllm/bin/vllm").touch()
    trackers = client.get("/api/tracker_models").json()
    assert client.get("/api/sam2_models").json() == trackers
    assert trackers["robot_orientation"] is True
    assert trackers["default_backend"] == "detector" and trackers["whole_match"] is True
    assert [b["id"] for b in trackers["backends"]] == ["detector", "sam3", "sam2"]
    for name, value in [("tracking_backend", "sam3"), ("whole_match", False)]:
        assert client.post(
            "/api/settings", json={"name": name, "value": value}
        ).is_success
    changed = client.get("/api/tracker_models").json()
    assert changed["default_backend"] == "sam3" and changed["whole_match"] is False
    assert trackers["vllm_available"] and trackers["vllm_state"] == "on-demand"
    assert [m["size"] for m in trackers["models"] if m["available"]] == ["small"]


def load_fixture(client, root, key="2026sim"):
    directory = root / "data/local_events"
    directory.mkdir(exist_ok=True, parents=True)
    (directory / f"{key}.json").write_text(
        json.dumps(
            {
                "event": {
                    "key": key,
                    "name": "Sim",
                    "year": 2026,
                    "city": "Calgary",
                    "state_prov": "AB",
                },
                "teams": [
                    {"key": "frc3128", "team_number": 3128, "nickname": "Team 3128"}
                ],
                "matches": [
                    {
                        "key": f"{key}_qm8",
                        "comp_level": "qm",
                        "match_number": 8,
                        "alliances": {
                            "red": {
                                "team_keys": ["frc1", "frc2", "frc3"],
                                "score": 292,
                            },
                            "blue": {"team_keys": ["frc3128", "frc6773"], "score": 330},
                        },
                        "videos": [],
                        "time": None,
                        "score_breakdown": None,
                    }
                ],
            }
        )
    )
    event = client.post(
        "/api/event/load", json={"url": f"https://www.thebluealliance.com/event/{key}"}
    )
    assert event.status_code == 200, event.text
    return event.json()


def test_native_event_calibration_settings(native_server, tmp_path):
    client, _ = native_server
    current = "/api/event/current"
    ocr = "/api/ocr-regions"
    hubs = "/api/hub-positions"
    zones = "/api/calibration/zones"
    assert client.get(current).status_code == 404
    assert client.get(zones).json() == {"zones": []}
    assert client.post(zones, json={"zones": []}).status_code == 400
    assert client.get(hubs).json() == {"positions": None, "has_positions": False}
    assert client.get(ocr).json()["regions"]["match_clock"] == [905, 68, 118, 56]
    result = load_fixture(client, tmp_path)
    assert result["location"] == "Calgary, AB"
    assert result["matches"][0]["blue_teams"] == ["3128", "6773"]
    assert not result["has_ocr_regions"]
    assert len(client.get("/api/event/match/2026sim_qm8").json()["robots"]) == 5
    assert client.post(ocr, json={"blue_center": [2, 3, 4]}).status_code == 400
    assert client.post(ocr, json={"blue_center": [20.5, "3", 4, 5]}).json()[
        "regions"
    ] == {"blue_center": [20, 3, 4, 5]}
    assert client.post(hubs, json={"red": [100, 120]}).json()["positions"] == {
        "red": [100, 120]
    }
    rects = [[0.0, 0.2, 2.8, 3.4]]
    assert client.post(zones, json={"zones": rects}).json()["zones"] == rects
    assert client.post(zones, json={"zones": [[0, 1]]}).status_code == 400
    assert client.get(zones).json() == {"zones": rects, "event": "2026sim"}
    assert client.get(current).json()["has_hub_positions"]
    assert not load_fixture(client, tmp_path, "2026demo")["has_ocr_regions"]
    assert not client.get(ocr).json()["custom"]
    assert client.get(hubs).json()["positions"] is None
    assert client.get(zones).json()["zones"] == []
    assert load_fixture(client, tmp_path)["has_ocr_regions"]
    assert client.get(ocr).json()["regions"]["blue_center"] == [20, 3, 4, 5]
    assert client.get(hubs).json()["positions"] == {"red": [100, 120]}


def test_native_field_override(native_server, tmp_path):
    client, _ = native_server
    url = "/api/event/field-season"
    before = client.get(url + "?event=2026sim").json()
    assert before["season"]["year"] == 2026 and before["override"] is None
    assert before["season"]["has_tags"] and not before["season"]["has_andymark"]
    invalid = {"event": "2026sim", "year": 2026, "variant": "andymark"}
    assert client.post(url, json=invalid).status_code == 400
    data = client.post(url, json={**invalid, "year": 2025}).json()
    assert data["season"]["tag_layout"] == "2025-reefscape-andymark"
    assert data["season"]["source"] == "override"
    assert data["override"]["saved_at"].endswith("+00:00")
    assert data == client.get(url + "?event=2026sim").json()
    load_fixture(client, tmp_path)
    assert data["season"] == client.get("/api/event/current").json()["field_season"]
    assert client.post(url, json={"event": "2026sim", "clear": True}).json() == before


def test_native_field_drawings(native_server, tmp_path):
    client, _ = native_server
    fields = ROOT / "data/field"
    (tmp_path / "data").mkdir()
    (tmp_path / "data/field").symlink_to(fields, target_is_directory=True)
    image = fields / "advantagescope/2026_field2d.jpg"
    metadata = json.loads(image.with_suffix(".json").read_text())
    url = "/api/scouting/field-image/2026"
    info = client.get(url + "/meta").json()
    assert info["url"] == url and info["image_size"] == metadata["image_size"]
    assert info["field_m"] == [metadata["field_length_m"], metadata["field_width_m"]]
    for path in (url, "/api/field2d/2026_field2d.jpg"):
        assert client.get(path).content == image.read_bytes()
    for path in (
        "/api/field2d/2026_field2d.json",
        "/api/field2d/../../other.jpg",
        "/api/scouting/field-image/9999",
    ):
        assert client.get(path).status_code == 404


def test_native_replay_reports(native_server, tmp_path):
    client, db = native_server
    load_fixture(client, tmp_path)
    base = "/api/scouting"
    event = f"{base}/2026sim"
    assert client.get(f"{base}/events").json() == []
    meta = {
        "summary": {
            "periods": [
                {
                    "label": "auto",
                    "start_frame": 0,
                    "end_frame": 200,
                    "start_seconds": 20,
                    "end_seconds": 0,
                }
            ]
        },
        "frames": [
            {
                "frame_num": f,
                "robots": [{"team_number": "3128", "field_pos": [1 + f / 100, 3]}],
            }
            for f in range(100)
        ],
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with sqlite3.connect(db) as connection:
        for job, path, status in [
            ("one", "meta.json", "complete"),
            ("new", "missing.json", "complete"),
            ("skip", "meta.json", "failed"),
        ]:
            connection.execute(
                """
            INSERT INTO replays(id,event_key,match_key,created_at,meta_path,status)
            VALUES (?,'2026sim','2026sim_qm8',?,?,?)
            """,
                (job, "2026-01-01" if job == "one" else "2026-02-01", path, status),
            )
    events = client.get(f"{base}/events").json()
    assert len(events) == 1 and events[0]["n_matches"] == 1
    metrics = client.get(event + "/metrics").json()
    assert metrics["metrics"] == events[0]["metrics"]
    assert metrics["sources"][0]["replay_id"] == "one"
    teams = client.get(event + "/teams").json()["teams"]
    assert [r["team_number"] for r in teams] == [1, 2, 3, 3128, 6773]
    assert [r["team_number"] for r in teams if r["n_labelled"]] == [3128]
    assert client.get(event + "/metric/fake").status_code == 404
    assert client.get(event + "/metric/movement?team=invalid").status_code == 422
    movement = client.get(event + "/metric/movement?team=3128").json()
    assert movement["sources"] == metrics["sources"]
    assert movement["metric"] == "movement"
    assert movement["schema"] == "frc-vision-scorer.scouting"


def test_native_job_submit_controls_retry(native_server, tmp_path):
    client, _ = native_server
    load_fixture(client, tmp_path)
    url = "/api/infer"
    active = "/api/job/active"
    assert client.get(active).json() == {"job_id": None}
    for form in (
        {"match_key": "../other"},
        {"config_json": "invalid"},
        {"config_json": "[]"},
        {"config_json": '{"sam3_track_fps":-1}'},
        {"config_json": '{"fake":1}'},
    ):
        response = client.post(url, data=form, files={"video_file": ("m.mp4", b"bad")})
        assert response.status_code == 400 and response.json()["error"]
    assert not list((tmp_path / "web/uploads").glob("*"))
    assert client.post(url, data={"config_json": "{}"}).status_code == 400
    media = bytes(range(256)) * 8201
    form = {
        "match_key": "2026sim_qm8",
        "sam3_max_gpu_frames": "-1",
        "config_json": '{"sam2_max_gpu_frames":128}',
    }
    response = client.post(url, data=form, files={"video_file": ("clip.mp4", media)})
    assert response.status_code == 200, response.text
    job = response.json()["job_id"]
    info = client.get(active).json()
    assert info["status"] == "initializing" and info["match_key"] == "2026sim_qm8"
    assert info["job_id"] == job and info["jev_usd"] == 0
    folder = tmp_path / "web/uploads"
    files = list(folder.glob("video_*.mp4"))
    assert len(files) == 1 and files[0].read_bytes() == media
    another = client.post(url, files={"video_file": ("x.mp4", media)}).json()["job_id"]
    assert another != job
    assert list(folder.iterdir()) == files
    commands = f"/api/job/{job}"
    assert client.post(commands + "/pause").json() == {
        "job_id": job,
        "status": "paused",
        "frame_num": 0,
    }
    assert client.post(commands + "/resume").json() == {
        "job_id": job,
        "status": "running",
    }
    assert client.post(commands + "/stop").json()["status"] == "stopping"
    assert client.post("/api/job/missing/pause").status_code == 404
    new_id = client.post(commands + "/retry").json()["job_id"]
    assert new_id not in [another, job]
    assert client.get(active).json()["job_id"] == new_id
    files[0].unlink()
    assert client.post(commands + "/retry").status_code == 400


def test_native_live_socket(native_server):
    from websockets.sync.client import connect

    client, _ = native_server
    host = str(client.base_url).replace("http:", "ws:").rstrip("/")
    url = host + "/ws/infer/"
    assert client.get("/ws/infer/x").status_code == 400
    with connect(url + "missing", open_timeout=3, close_timeout=1, proxy=None) as ws:
        assert json.loads(ws.recv(timeout=2)) == {
            "type": "error",
            "error": "Job not found",
        }
    job = client.post("/api/infer", files={"video_file": ("x.mp4", b"video")}).json()[
        "job_id"
    ]
    with connect(url + job, open_timeout=3, close_timeout=1, proxy=None) as ws:
        assert ws.ping().wait(timeout=2)
        with connect(url + job, open_timeout=3, close_timeout=1, proxy=None) as again:
            message = json.loads(again.recv(timeout=2))
            assert "Re-attached" in message["message"]
            assert client.get("/api/job/active").json()["job_id"] == job
            assert client.post(f"/api/job/{job}/stop").is_success


def test_native_calibration_footage(native_server, tmp_path):
    client, _ = native_server
    api = "/api/calibration/videos"
    url = api + "/upload"
    assert client.get(api).json()["videos"] == []
    assert client.post(url, files={"file": ("a.mp4", b"x")}).status_code == 403
    assert client.post("/api/grab-frame", json={}).status_code == 400
    headers = {"X-FRC-Calibrate": "1"}
    assert (
        client.post(url, headers=headers, files={"file": ("a.mp4", b"x")}).status_code
        == 400
    )
    clip = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:size=128x96:rate=5:duration=1",
            "-c:v",
            "mpeg4",
            str(clip),
        ],
        check=True,
    )
    files = {"file": (clip.name, clip.read_bytes())}
    data = {"match_key": "2026sim_qm8"}
    saved = client.post(url, data=data, headers=headers, files=files)
    assert saved.status_code == 200, saved.text
    record = saved.json()
    assert record["fps"] == 5 and record["duration_s"] == 1
    assert record["path"] == "data/test_footage/2026sim_qm8.mp4"
    assert (tmp_path / record["path"]).read_bytes() == clip.read_bytes()
    assert client.post(url, data=data, headers=headers, files=files).status_code == 409
    data["force"] = "true"
    assert client.post(url, data=data, headers=headers, files=files).is_success
    listing = client.get(api + "?event=2026sim").json()
    assert listing["videos"][0]["event_match"] and listing["videos"][0]["match_default"]
    assert listing["videos"][0]["path"] == record["path"]


def test_native_publication_validation_offline(native_server):
    client, _ = native_server
    assert client.get("/api/gdrive/status").status_code == 200
    assert (
        client.get("/api/scouting/roborecon/status").json()["connection"]["ok"] is False
    )
    response = client.post("/api/scouting/2026sim/push-roborecon?metrics=unknown")
    assert response.status_code == 400
    assert "unknown" in response.json()["detail"]


def test_native_job_decode_failure_and_terminal_reattach(native_server):
    from websockets.sync.client import connect

    client, _ = native_server
    job = client.post(
        "/api/infer", files={"video_file": ("invalid.mp4", b"not a video")}
    ).json()["job_id"]
    socket_url = (
        str(client.base_url).replace("http:", "ws:").rstrip("/") + "/ws/infer/" + job
    )
    with connect(socket_url, open_timeout=3, close_timeout=1, proxy=None) as ws:
        ws.send(['{"type":"robot_', 'identifications","red_teams":["10"]}'])
        first = json.loads(ws.recv(timeout=3))
        assert first["type"] == "status" and first["status"] == "processing"
        error = json.loads(ws.recv(timeout=3))
        assert error["type"] == "error" and "video" in error["error"].lower()
    assert client.get("/api/job/active").json() == {"job_id": None}
    with connect(socket_url, open_timeout=3, close_timeout=1, proxy=None) as ws:
        result = json.loads(ws.recv(timeout=3))
        assert result["status"] == "error" and result["error"] == error["error"]
    assert client.post(f"/api/job/{job}/pause").status_code == 400


def test_native_models_and_event_state(native_server, tmp_path):
    client, _ = native_server
    before = client.get("/api/status").json()
    assert not before["has_event"] and before["event_key"] is None
    assert before["model_classes"]["fuel_hub_model"]["1"] == "robot"
    assert before["model_path"]["corner_model"] is None
    assert client.post("/api/detect-robots", json={}).status_code == 400
    load_fixture(client, tmp_path)
    after = client.get("/api/status").json()
    assert after["has_event"] and after["event_key"] == "2026sim"


def test_native_task_and_diagnostic_stream(native_server, tmp_path):
    client, _ = native_server
    tasks = client.get("/api/debug/tasks").json()["tasks"]
    assert any(t["name"] == "server" and not t["done"] for t in tasks)
    folder = tmp_path / "web/uploads"
    folder.mkdir(exist_ok=True)
    assert client.get("/api/diagnostic/x").status_code == 404
    assert client.get("/api/diagnostic/x.json").status_code == 400
    saved = b'{"frame":14,"type":"snapshot"}\n' * 4200
    (folder / "diagnostic_match_x.jsonl").write_bytes(saved)
    assert client.get("/api/diagnostic/x").content == saved
    (folder / "diagnostic_x.jsonl").write_bytes(b'{"frame":1}\n')
    result = client.get("/api/diagnostic/x")
    assert result.headers["content-type"].startswith("application/x-ndjson")
    assert result.json() == {"frame": 1}
    assert client.post("/api/replays/missing/render").status_code == 404


@pytest.mark.parametrize(
    "native_server",
    [
        "zero", "warm", "exclusive", "s4_cpu", "s4_missing", "s4_accelerator",
        "fallback", "detector", "detector_error",
    ],
    indirect=True,
)
def test_native_calibrated_job_records_and_renders(native_server, tmp_path, request):
    """Run the real codecs, inference loop, tracker, scorer, WS and database.

    Replace only the neural network transport. A calibrated static detection
    makes the expected world position independent of GPU precision and weights.
    """
    from websockets.sync.client import connect

    client, db = native_server
    load_fixture(client, tmp_path)
    (tmp_path / "data/field").symlink_to(ROOT / "data/field", target_is_directory=True)
    folder = tmp_path / "web/uploads"
    folder.mkdir(exist_ok=True)
    (folder / "composite_layout_2026sim.json").write_text(
        json.dumps(
            {
                "status": "confirmed",
                "frame_size": [640, 480],
                "cameras": {"main": {"crop": [0, 0, 640, 320], "masks": []}},
            }
        )
    )
    (folder / "calibration_2026sim_main.json").write_text(
        json.dumps(
            {
                "image_size": [640, 320],
                "mode": "homography",
                "rms_error": 0.2,
                "H": [[0.025, 0, 0], [0, 0.025, 0], [0, 0, 1]],
            }
        )
    )
    weights = tmp_path / "runs/train/det_v5_yolo26l_1280/weights"
    weights.mkdir(parents=True)
    (weights / "best.pt").touch()
    (tmp_path / "web/model_worker.py").write_text("""
import json,sys,os
source=sys.stdin.buffer
while line:=source.readline():
    q=json.loads(line)
    w,h=q['width'],q['height']
    pixels=source.read(w*h*3)
    assert len(pixels)==w*h*3
    if q['op'].startswith('sam_'):
        with open('sam-ops', 'a') as log:
            print(q['op'], file=log)
    if q['op']=='detect':
        if os.path.exists('fail-detect'):
            print(json.dumps({'error':'Fixture detector failed'}),flush=True)
            continue
        s=w/640
        print(json.dumps({'names':{'0':'robot','1':'blue_bumper','2':'red_bumper'},
                          'boxes':[[80*s,80*s,160*s,160*s,.94,0],
                                   [80*s,130*s,160*s,160*s,.95,1]]}),flush=True)
    elif q['op']=='model_device':
        device='cuda' if os.path.exists('fake_accelerator') else 'cpu'
        print(json.dumps({'device':device}),flush=True)
    elif q['op'] in ('embed_spec','embed'):
        dino=q['options'].get('dinov3',False)
        if dino:
            assert q['weights']=='fixture/dino'
        else:
            assert os.path.exists('fake_accelerator')
            assert q['weights'].endswith('s4_embedder.pt')
        if q['op']=='embed_spec':
            print(json.dumps({} if dino else {'width':96}),flush=True)
        else:
            shapes=q['options']['shapes'] if dino else [[96,96]]*(h//96)
            assert w==max(x for x,_ in shapes) and h==sum(y for _,y in shapes)
            with open('appearance.jsonl','a') as log:
                print(json.dumps([os.getpid(),shapes]),file=log)
            print(json.dumps({'vectors':[[0.6,0.8] for _ in shapes]}),flush=True)
    elif q['op']=='vlm':
        assert len(q['options']['prompts'])==len(q['options']['shapes'])
        generation={'text':json.dumps({'team':'3128','color':'blue','surface':'bumper'}),
                    'tokens':['3128'],'probs':[0.96]}
        print(json.dumps({'generations':[generation for _ in q['options']['prompts']]}),flush=True)
    elif q['op']=='read':
        print(json.dumps({'readings':[{'text':'3128','confidence':.96,'points':[]}]}),flush=True)
    else:
        assert q['op']=='sam_load', q
        print('{}',flush=True)
""")
    mode = request.node.callspec.params["native_server"]
    detector = mode.startswith("detector")
    if mode == "detector_error":
        (tmp_path / "fail-detect").touch()
    fallback = mode == "fallback"
    timing = "rate=30:duration=7" if fallback else "rate=6:duration=1"
    scheduled = list(range(180, 210, 5)) if fallback else list(range(6))
    clip = tmp_path / "fixture.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=navy:size=640x480:{timing}",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
    )
    config = {
        "tracking_backend": "detector" if detector else "sam3",
        "whole_match": False,
        "window_labels": False,
        "selective_app_weight": 0.0,
        "robot_orientation": False,
        "floor_fuel_track": False,
        "hud_post_render": True,
        "hindsight_capture": True,
        "team_reader": "local",
    }
    if detector:
        config.update(selective_mask_prop=False, selective_app_weight=0.3, robot_embedder="dinov3")
    if fallback:
        config.update(auto_period_only=True, sam3_prompt_offset_seconds=0.15)
    if mode in ("s4_cpu", "s4_missing", "s4_accelerator"):
        config.update(robot_embedder="s4", selective_app_weight=0.3)
    if mode in ("warm", "exclusive"):
        config.update(team_reader="jev", judge_phase_exclusive=mode == "exclusive")
    result = client.post(
        "/api/infer",
        files={"video_file": ("test.mp4", clip.read_bytes())},
        data={"match_key": "2026sim_qm8", "config_json": json.dumps(config)},
    )
    assert result.status_code == 200, result.text
    key = result.json()["job_id"]
    url = str(client.base_url).replace("http:", "ws:").rstrip("/") + "/ws/infer/" + key
    frames = []
    warnings = []
    with connect(url, proxy=None, open_timeout=4, close_timeout=1) as ws:
        ws.send('{"type":"robot_identifications","blue_teams":["3128","6773"]}')
        while True:
            msg = json.loads(ws.recv(timeout=12))
            if msg["type"] == "error" and mode == "detector_error":
                assert "Fixture detector failed" in str(msg), msg
                assert not (tmp_path / "sam-ops").exists()
                assert not list(folder.glob("tracking-*"))
                return
            assert msg["type"] != "error", msg
            if msg["type"] == "degradation_warning":
                warnings.append(msg)
            if msg["type"] == "frame":
                assert msg["backend"] == config["tracking_backend"] and msg["frame_data"]
                frames.append(msg["frame_num"])
            if msg["type"] == "complete":
                assert len(msg["robots"]) == 6
                break
    assert mode != "detector_error", "Tracking errors must reach the client"
    assert (tmp_path / "sam-ops").exists() is not detector
    # The preview queue sheds frames when inference outruns the socket.
    assert frames and frames == sorted(set(frames))
    assert set(frames).issubset(scheduled)
    meta = client.get(f"/api/replays/{key}/download/data").json()
    assert [r["frame_num"] for r in meta["frames"]] == scheduled
    assert meta["frames"][0]["robots"][0]["field_pos"] == pytest.approx([3.0, 4.0])
    assert {row["robots"][0]["identity_id"] for row in meta["frames"]} == {0}
    assert meta["summary"]["identity_churn"]["births"] == 1
    saved = meta["summary"]["config"]
    assert saved["window_labels"] is False and saved["window_labels_reader"] == "student_only"
    assert saved["auto_period_only"] is fallback and saved["ground_center_offset_m"] == 0
    if fallback:
        assert meta["summary"]["processing_ranges"] == [[180, 209]]
        notices = meta["summary"]["degradation_warnings"]
        assert notices[0]["component"] == "auto_period_only" and notices[0]["count"] == 1
        assert "full match" in notices[0]["message"]
        assert len(warnings) == 1 and warnings[0]["message"] == notices[0]["message"]
    else:
        assert meta["summary"]["processing_ranges"] == [[0, 5]]
    assert saved["sam3_track_fps"] == 6 and saved["frame_knobs_fps_relative"] is True
    if mode in ("s4_cpu", "s4_missing"):
        reason = "needs a GPU" if mode == "s4_cpu" else "checkpoint missing"
        notices = meta["summary"]["degradation_warnings"]
        assert any(reason in entry["message"] for entry in notices)
    # The detector batch and the post-tracking re-ID batch use different
    # workers. Zero detector weight must not suppress the re-ID pass.
    logs = (tmp_path / "appearance.jsonl").read_text().splitlines()
    batches = [json.loads(line) for line in logs]
    workers = 2 if config["selective_app_weight"] else 1
    assert len(batches) == workers * 6
    assert len({pid for pid, _ in batches}) == workers
    # An 80px box at half export scale loses 3px per side for DINO.
    expected = [96, 96] if mode == "s4_accelerator" else [34, 34]
    assert all(shapes == [expected] for _, shapes in batches)
    if mode in ("warm", "exclusive"):
        end = time.monotonic() + 2
        while (
            mode == "exclusive"
            and (tmp_path / "active.pid").exists()
            and time.monotonic() < end
        ):
            time.sleep(0.03)
        assert (tmp_path / "active.pid").exists() == (mode == "warm")
    assert meta["summary"]["reader_usage"]["requests"] >= 1
    assert meta["summary"]["reader_results"][0]["team_number"] == "3128"
    archive = folder / f"detections_{key}.jsonl"
    samples = [json.loads(line) for line in archive.read_text().splitlines()]
    assert samples[0]["view"] == "main"
    assert samples[0]["source_frame"] == scheduled[0] and samples[0]["dets"]
    # The diagnostic archive is private and commits only after every chunk.
    capture = tmp_path / ".parallax-dev/hindsight/captures" / key
    assert capture.stat().st_mode & 0o077 == 0
    manifest = json.loads((capture / "manifest.json").read_bytes())
    assert manifest["schema"] == "hindsight.capture.1"
    assert manifest["complete"] and manifest["id"] == key
    assert manifest["video_sha256"] == hashlib.sha256(clip.read_bytes()).hexdigest()
    records = []
    for n, entry in enumerate(manifest["chunks"]):
        assert entry["name"] == f"{n:05d}.jsonl.gz"
        blob = (capture / entry["name"]).read_bytes()
        assert entry["size"] == len(blob)
        assert entry["sha256"] == hashlib.sha256(blob).hexdigest()
        records.extend(json.loads(line) for line in gzip.decompress(blob).splitlines())
    updates = [r["data"] for r in records if r["kind"] == "update"]
    assert [r["frame"] for r in updates] == scheduled
    for i, row in zip(scheduled, updates, strict=True):
        assert row["fusion"][0]["parents"] == [f"{key}/{i}/main/0"]
        assert row["dets"][0]["parents"] == [f"{key}/{i}/fusion/0"]
        assert row["assigned"] == {"0": 0} and row["tracks"][0]["slot"] == 0
    assert records[-2]["kind"] == "boundaries"
    assert records[-1]["kind"] == "delivered"
    assert [r["frame_num"] for r in records[-1]["data"]] == scheduled
    assert not (capture / "manifest.tmp").exists()
    identities = client.get(f"/api/replays/{key}/identities").json()["robots"]
    assert [r["identity_id"] for r in identities] == [0]
    assert identities[0]["slot_label"] == "B1"
    assert len(identities[0]["crops"]) == 3
    assert identities[0]["crops"][0].startswith("data:image/jpeg;base64,")
    assert meta["summary"]["selective_stats"]["main"]["sam_frames"] == 0
    assert meta["summary"]["tracking_backend_used"] == config["tracking_backend"]
    timings = meta["summary"]["timings"]
    assert ("detector_tracking" in timings) is detector
    assert ("sam3_tracking" in timings) is not detector
    if detector:
        assert saved["selective_mask_prop"] is False
        assert meta["summary"]["selective_stats"]["main"] == {
            "frames": 6, "windows": 0, "sam_frames": 0, "episodes": 0,
            "skipped": 0, "renames": 0, "outcomes": {}, "dropped_windows": 0,
            "triggers": {}, "app": {"frames_embedded": 6, "dets_embedded": 6},
        }
    assert meta["summary"]["timer_gate_fallback"]
    assert not list(folder.glob("tracking-*"))
    stream = client.get("/api/diagnostic/" + key)
    assert stream.status_code == 200
    rows = [json.loads(line) for line in stream.text.splitlines()]
    assert any(row["type"] == "snapshot" for row in rows)
    edges = [row for row in rows if row["type"] == "slot_boundary"]
    assert edges and edges[0]["frame"] == scheduled[0] and "seed" in edges[0]["kinds"]
    if fallback:
        # Early OCR targets the unshifted fallback frame even if SAM snaps to 205.
        assert any(row["type"] == "vlm_filtered" and row["frame"] == 200 for row in rows)
    stats = meta["summary"]["diagnostics_summary"]
    assert stats["gauges"]["frames"] == 6
    assert stats["counters"]["tracker.assignment"] == 6
    assert stats["timings"]["tracking"]["count"] == 6
    trace = tmp_path / "web/replays" / key / "diagnostics.jsonl"
    decisions = [json.loads(line) for line in trace.read_text().splitlines()]
    assert {row["job_id"] for row in decisions} == {key}
    births = [row for row in decisions if row["event"] == "identity.created"]
    assert len(births) == 1 and births[0]["source_frame"] == (200 if fallback else 0)
    assert (
        client.get(f"/api/replays/{key}/video", headers={"Range": "bytes=4-7"}).content
        == b"ftyp"
    )
    with sqlite3.connect(db) as con:
        model = "fixture/dino"
        if mode == "s4_accelerator":
            model = "s4:s4_embedder:" + hashlib.sha256(b"").hexdigest()[:10]
        assert con.execute(
            "select distinct embed_model,length(embedding) "
            "from match_robot_crop where job_id=?",
            (key,),
        ).fetchall() == [(model, 8)]
        row = con.execute(
            "select status,render_status,frame_count from replays where id=?", (key,)
        ).fetchone()
        assert row == ("complete", "rendered", 6)
        done = client.post(f"/api/replays/{key}/render")
        assert done.status_code == 200 and done.json() == {
            "status": "queued",
            "id": key,
        }
        for _ in range(100):
            status = con.execute(
                "select render_status from replays where id=?", (key,)
            ).fetchone()[0]
            if status == "rendered":
                break
            time.sleep(0.03)
        assert status == "rendered"


@pytest.mark.parametrize("native_server", [2], indirect=True)
def test_two_admitted_jobs_reclaim_slots_on_stop(native_server):
    from contextlib import ExitStack
    from websockets.sync.client import connect

    client, _ = native_server
    with ExitStack() as stack:
        jobs = []
        peers = []
        for _ in range(3):
            job = client.post(
                "/api/infer", files={"video_file": ("invalid.mp4", b"not a video")}
            ).json()["job_id"]
            assert client.post(f"/api/job/{job}/pause").status_code == 200
            url = (
                str(client.base_url).replace("http:", "ws:").rstrip("/")
                + "/ws/infer/"
                + job
            )
            jobs.append(job)
            peers.append(
                stack.enter_context(
                    connect(url, open_timeout=3, close_timeout=1, proxy=None)
                )
            )
        for peer in peers[:2]:
            assert json.loads(peer.recv(timeout=4))["status"] == "processing"
        assert json.loads(peers[2].recv(timeout=4))["status"] == "queued"
        assert client.post(f"/api/job/{jobs[0]}/stop").status_code == 200
        assert json.loads(peers[0].recv(timeout=4))["type"] == "error"
        for _ in range(4):
            if json.loads(peers[2].recv(timeout=3))["status"] == "processing":
                break
        else:
            pytest.fail("A stop did not release the occupied slot")
        for job, peer in zip(jobs[1:], peers[1:]):
            assert client.post(f"/api/job/{job}/stop").status_code == 200
            assert json.loads(peer.recv(timeout=4))["type"] == "error"
        assert client.get("/api/job/active").json() == {"job_id": None}
