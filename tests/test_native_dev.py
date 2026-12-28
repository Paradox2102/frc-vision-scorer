"""Exercise developer commands in a private checkout with a loopback-only scorer."""

import base64
import hashlib
import json
import socket
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from tests.test_native_launcher import machine, run  # noqa: F401

MATCH = "2026abc_qm1"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


@pytest.fixture
def dev(tmp_path, machine):
    git = tmp_path / "tools/git"
    git.write_text("#!/bin/sh\necho 12abc\n")
    git.chmod(0o755)
    video = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (128, 96)
    )
    assert writer.isOpened()
    for _ in range(32):
        writer.write(np.zeros((96, 128, 3), dtype=np.uint8))
    writer.release()
    data = video.read_bytes()
    fingerprint = f"{len(data)}:{hashlib.sha1(data[:4194304]).hexdigest()[:16]}"
    labels = {
        "team": "42",
        "alliance": "blue",
        "station": 1,
        "match_t0_frame": 0,
        "video": {"fps": 30, "fingerprint": fingerprint},
        "keyframes": [
            {"frame": 0, "state": "visible", "field_xy": [1, 2]},
            {"frame": 8, "state": "visible", "field_xy": [2, 2]},
            {"frame": 16, "state": "estimated", "field_xy": [3, 2]},
            {"frame": 24, "state": "unknown"},
        ],
    }
    write_json(tmp_path / "data/eval/ground_truth" / MATCH / "42.json", labels)
    db = sqlite3.connect(tmp_path / "frc_scorer.db")
    db.executescript("""
        CREATE TABLE replays(id TEXT PRIMARY KEY,match_key TEXT,event_key TEXT,
            status TEXT,created_at TEXT,source_video_path TEXT,meta_path TEXT,
            blue_teams TEXT,red_teams TEXT);
        CREATE TABLE events(id INTEGER PRIMARY KEY,event_name TEXT);
        CREATE TABLE matches(id INTEGER PRIMARY KEY,event_id INTEGER,tba_match_key TEXT,
            comp_level TEXT,match_number INTEGER,set_number INTEGER);
        CREATE TABLE match_robots(match_id INTEGER,team_number TEXT,alliance TEXT,position INTEGER);
        INSERT INTO events VALUES (1,'Test');
        INSERT INTO matches VALUES (1,1,'2026abc_qm1','qm',1,1);
        INSERT INTO match_robots VALUES (1,'42','blue',1);
        INSERT INTO match_robots VALUES (1,'81','red',1);
    """)
    db.close()

    def cli(*args, code=0):
        return run(tmp_path, machine, "dev", *args, code=code)

    return cli


def replay(root, job, final, wrong=False):
    path = root / "web/replays" / job / "meta.json"
    summary = {
        "tracking_backend_used": "sam3",
        "timings": {"sam3_tracking": 1.0},
        "calibration_version": "v1",
    }
    if final:
        summary["window_labels"] = {"aborted": False}
    frames = [
        {
            "frame_num": frame,
            "robots": [
                {
                    "slot": "B1",
                    "team_number": 81 if wrong and frame else 42,
                    "field_pos": [1 + frame / 8, 2],
                }
            ],
        }
        for frame in (0, 8, 16)
    ]
    write_json(path, {"summary": summary, "frames": frames})
    db = sqlite3.connect(root / "frc_scorer.db")
    with db:
        db.execute(
            "INSERT OR REPLACE INTO replays VALUES (?,?,?,?,?,?,?,?,?)",
            (
                job,
                MATCH,
                "2026abc",
                "complete",
                "2026-12-20",
                str(root / "input.mp4"),
                str(path),
                "[42]",
                "[81]",
            ),
        )
    db.close()


def test_local_import_and_dry_run(dev, tmp_path):
    output = dev("prepare", MATCH, "--video", "input.mp4")
    assert "128x96" in output and "1 hand-labelled" in output
    target = tmp_path / "data/videos" / f"{MATCH}.mp4"
    assert target.read_bytes() == (tmp_path / "input.mp4").read_bytes()
    dev("prepare", MATCH, "--video", "input.mp4", code=1)
    text = dev(
        "run", MATCH, "--dry-run", "--port", "8099",
        "--config-json", '{"sam2_track_fps":6,"gdrive_upload":true}',
    )
    assert "127.0.0.1:8099" in text
    assert json.loads(text.split(" with ")[-1]) == {
        "sam3_track_fps": 6,
        "auto_period_only": False,
        "gdrive_upload": False,
        "gdrive_upload_video": False,
    }
    dev("run", MATCH, "--config-json", '{"unknown":1}', "--dry-run", code=1)
    dev("run", MATCH, "--name", "../bad", "--dry-run", code=1)
    assert not (tmp_path / ".parallax-dev/runs").exists()


def test_replay_prefix_and_alignment(dev, tmp_path):
    replay(tmp_path, "aabb-1234", True, wrong=True)
    result = json.loads(dev("evaluate", "--replay", "aabb", "--json"))
    assert result["robots"][0]["alignment"] == "fingerprint"
    assert result["headline"]["n_processed"] == 2
    assert result["headline"]["n_unknown"] == 1
    assert result["headline"]["label_correct"] == 0.5
    assert result["identity"]["misid_cross_s"] == 0.25
    replay(tmp_path, "aabb-5678", True)
    dev("evaluate", "--replay", "aabb", "--json", code=1)
    dev("evaluate", "--name", "bad", "--latest", code=1)


def test_run_through_final_labels_and_compare(dev, tmp_path):
    dev("prepare", MATCH, "--video", "input.mp4")
    job = "abcd-1234"
    uploaded = []
    finalized = threading.Event()

    class LocalScorer(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def reply(self, data):
            payload = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            assert self.path == "/api/infer"
            uploaded.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.reply({"job_id": job})

        def do_GET(self):
            if self.path == f"/ws/infer/{job}":
                return self.session()
            match = {"key": MATCH, "red_teams": [81, 82, 83], "blue_teams": [42, 43, 44]}
            routes = {
                "/api/job/active": {"job_id": None},
                "/api/status": {"event_key": "2026abc"},
                "/api/event/current": {"matches": [match]},
                "/api/calibration/auto/status?event=2026abc": {"running": False, "cameras": {}},
                "/api/calibration/versions?event=2026abc": {"versions": {"main": ["v1"]}},
                "/api/settings": {
                    "knobs": [
                        {"name": "tracking_backend", "effective": "sam3"},
                        {"name": "window_labels", "effective": True},
                    ]
                },
            }
            self.reply(routes[self.path])

        def session(self):
            key = self.headers["Sec-WebSocket-Key"]
            suffix = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
            digest = hashlib.sha1((key + suffix).encode()).digest()
            self.send_response(101)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", base64.b64encode(digest).decode())
            self.end_headers()
            # A ping interrupts a fragmented text record.
            self.wfile.write(b'\x01\x07{"type"\x89\x01!\x80\x0c:"complete"}')
            self.connection.settimeout(3)
            pong = self.connection.recv(7, socket.MSG_WAITALL)
            assert pong[:2] == b"\x8a\x81" and pong[6] ^ pong[2] == ord("!")
            replay(tmp_path, job, False)
            self.wfile.write(b"\x88\x02\x03\xe8")
            self.close_connection = True
            time.sleep(0.25)
            replay(tmp_path, job, True)
            finalized.set()

    with ThreadingHTTPServer(("127.0.0.1", 0), LocalScorer) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            output = dev("run", MATCH, "--name", "baseline", "--port", str(server.server_port))
        finally:
            server.shutdown()
            thread.join()
    assert finalized.is_set() and job in output
    assert len(uploaded) == 1 and b"dummy-must-not-leak" not in uploaded[0]
    assert b'"gdrive_upload":false' in uploaded[0] and b'"window_labels":true' in uploaded[0]
    runs = tmp_path / ".parallax-dev/runs"
    first = json.loads((runs / "baseline/job.json").read_text())
    assert first["status"] == "done" and first["ws_status"] == "completed"
    assert first["window_labels_aborted"] is False
    assert json.loads(dev("evaluate", "--latest", "--json"))["replay_id"] == job
    candidate = "bbaa-5678"
    replay(tmp_path, candidate, True, wrong=True)
    record = json.loads((runs / "baseline/input.json").read_text())
    record["settings"]["sam3_track_fps"] = 5
    write_json(runs / "candidate/input.json", record)
    write_json(runs / "candidate/job.json", dict(first, job_id=candidate))
    result = json.loads(dev("compare", "baseline", "candidate", "--json"))
    assert result["delta"]["misid_s"] == 0.25
    assert result["delta"]["label_correct"] == -0.5
    assert result["changed"]["sam3_track_fps"] == [None, 5]
    record["fingerprint"] = "different"
    write_json(runs / "candidate/input.json", record)
    dev("compare", "baseline", "candidate", code=1)
