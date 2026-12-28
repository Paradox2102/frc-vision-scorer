"""Drive an isolated loopback scorer with the native single-job client."""

import base64
import hashlib
import json
import shutil
import sqlite3
import subprocess
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.test_native_host import load_fixture, native_server  # noqa: F401
from tests.test_native_launcher import BIN, ROOT, machine, run  # noqa: F401
from tests.test_native_views import make_bench_views

MATCH = "2026tst_qm2"
EVENT = "2026tst"
JOB = "feed-1234"


@dataclass
class Pod:
    app: Path
    progress: Path
    mode: str = "complete"
    active: str | None = None
    event: str = EVENT
    requests: list = field(default_factory=list)
    uploads: list = field(default_factory=list)
    websocket: threading.Event = field(default_factory=threading.Event)
    loading: threading.Event = field(default_factory=threading.Event)
    stop: threading.Event = field(default_factory=threading.Event)
    port: int = 0

    def publish(self, labels=True):
        with sqlite3.connect(self.app / "frc_scorer.db") as conn:
            conn.execute(
                "INSERT OR REPLACE INTO replays VALUES (?,?,?,?,?,?,?,?)",
                (JOB, MATCH, EVENT, "2026-12-20", "[42]", "[81]", "complete", '{"sam3":3.14}'),
            )
        meta = self.app / "web/replays" / JOB / "meta.json"
        meta.parent.mkdir(exist_ok=True, parents=True)
        summary = {"window_labels": {"aborted": False}} if labels else {}
        tmp = meta.with_suffix(".tmp")
        tmp.write_text(json.dumps({"summary": summary}))
        tmp.replace(meta)

    def args(self, *options, profile=False, timeout="1.5"):
        return [
            "pod-job", "--video", "input file, 1.mp4", "--match-key", MATCH,
            "--event", EVENT, "--host", f"localhost:{self.port}", "--out", str(self.progress),
            "--app-dir", str(self.app), "--final-timeout", timeout,
            *([] if profile else ["--no-profile"]), *options,
        ]

    def result(self):
        return json.loads(self.progress.read_text())


@pytest.fixture
def pod(tmp_path, machine):
    app = tmp_path / "server"
    app.mkdir()
    with sqlite3.connect(app / "frc_scorer.db") as conn:
        conn.execute("""CREATE TABLE replays(
            id TEXT PRIMARY KEY,match_key TEXT,event_key TEXT,created_at TEXT,
            blue_teams TEXT,red_teams TEXT,status TEXT,timings TEXT)""")
    (tmp_path / "input file, 1.mp4").write_bytes(b"fake-match-video")
    pod = Pod(app, tmp_path / "runs/Test.json")
    # Use deterministic fixtures only. No hardware or ML environment is needed.
    (tmp_path / "tools/nvidia-smi").write_text(
        """#!/bin/sh
set -eu
case "$1" in
    --query-gpu=memory.used)
        test "$3" = '--id=0'
        test "$4" = '--loop=2'
        printf '1200.00\\n3476.00\\n' ;;
    --query-gpu=timestamp,*)
        test "$6" = "$HOME/runs/Test.gpu.csv"
        printf 'timestamp,index,utilization.gpu,memory.used\\n12:00,0,73,3476\\n' > "$6" ;;
    *) exit 2 ;;
esac
"""
    )
    spy = tmp_path / "tools/py-spy"
    spy.write_text("#!/bin/sh\ntouch \"$HOME/unexpected-attachment\"\nexit 1\n")
    spy.chmod(0o755)

    class Scorer(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def reply(self, data):
            raw = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            pod.requests.append(self.path)
            if self.path == "/api/job/active":
                return self.reply({"job_id": pod.active})
            if self.path == "/api/event/current":
                return self.reply({"event_key": pod.event})
            assert self.path == f"/ws/infer/{JOB}"
            key = self.headers["Sec-WebSocket-Key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
            self.send_response(101)
            self.send_header("Connection", "Upgrade")
            self.send_header("Upgrade", "websocket")
            self.send_header("Sec-WebSocket-Accept", base64.b64encode(hashlib.sha1(key.encode()).digest()).decode())
            self.end_headers()
            self.close_connection = True
            self.frame({"type": "status", "status": "running", "message": "tracking", "progress": 0.3})
            pod.websocket.set()
            if pod.mode == "hold":
                pod.stop.wait(4)
                return
            if pod.mode == "error":
                return self.frame({"type": "error", "error": "worker failed"})
            if pod.mode == "status-error":
                return self.frame({"type": "status", "status": "error", "message": "worker failed"})
            if pod.mode.startswith("closed"):
                self.wfile.write(b"\x88\x02\x03\xe8")
                if pod.mode == "closed-final":
                    # Publish the row only after the driver observed the drop.
                    for _ in range(100):
                        if pod.result()["status"] == "finalizing":
                            break
                        time.sleep(0.01)
                    pod.publish(False)
                    time.sleep(0.12)
                    pod.publish()
                return
            pod.publish(pod.mode != "no-labels")
            if pod.mode == "solve":
                self.frame({"type": "status", "status": "finalizing", "message": "Solving paths", "progress": 99})
            self.frame({"type": "complete"})
            self.wfile.write(b"\x88\x02\x03\xe8")

        def frame(self, message):
            raw = json.dumps(message).encode()
            assert len(raw) < 126
            self.wfile.write(bytes((129, len(raw))) + raw)

        def do_POST(self):
            pod.requests.append(self.path)
            data = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/api/event/load":
                assert json.loads(data) == {"event_key": EVENT}
                if pod.mode == "loading":
                    pod.loading.set()
                    pod.stop.wait(4)
                    return
                return self.reply({"event_key": pod.event})
            assert self.path == "/api/infer"
            pod.uploads.append(data)
            if pod.mode == "reject":
                return self.reply({"error": "rejected"})
            if pod.mode == "slow":
                time.sleep(0.6)
            self.reply({"job_id": JOB})

    with ThreadingHTTPServer(("127.0.0.1", 0), Scorer) as server:
        pod.port = server.server_port
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield pod
        finally:
            pod.stop.set()
            server.shutdown()
            thread.join()
            assert not (tmp_path / "unexpected-attachment").exists()


def test_pod_job_keeps_waiting_when_websocket_closes(tmp_path, machine, pod):
    pod.mode = "closed-final"
    run(tmp_path, machine, *pod.args("--label", "R1", "--config-json", '{"sam3_track_fps":8}'))
    result = pod.result()
    assert result["status"] == "done" and result["ws_status"] == "closed"
    assert result["wall_job_s"] is None and result["wall_final_s"] >= 0.1
    assert result["window_labels_aborted"] is False and result["error"] is None
    assert result["config"] == {"sam3_track_fps": 8, "auto_period_only": False}
    assert result["replay"]["id"] == JOB and result["timings"] == {"sam3": 3.14}
    assert result["peak_vram_mib"] == 3476 and result["vram_samples"] == 2
    assert result["started_at"] <= result["t_submit"] <= result["updated_at"]
    assert result["progress"] == 0.3 and result["label"] == "R1"
    assert "profile" not in result and "profiler" not in result
    assert pod.requests == ["/api/job/active", "/api/event/load", "/api/infer", f"/ws/infer/{JOB}"]
    assert len(pod.uploads) == 1
    assert b"fake-match-video" in pod.uploads[0] and b'"sam3_track_fps":8' in pod.uploads[0]
    assert b"dummy-must-not-leak" not in pod.uploads[0]
    assert not (tmp_path / "frc_scorer.db").exists()


@pytest.mark.parametrize("mode", ["closed-timeout", "error", "status-error"])
def test_pod_job_reports_closed_timeout_or_explicit_error(tmp_path, machine, pod, mode):
    pod.mode = mode
    # A real error should fail immediately even with a large timeout.
    args = pod.args(timeout="0" if mode == "closed-timeout" else "90")
    run(tmp_path, machine, *args, code=1)
    result = pod.result()
    assert result["status"] == "error"
    if mode == "closed-timeout":
        assert "websocket closed" in result["error"] and result["ws_status"] == "closed"
        assert result["wall_final_s"] is None
    else:
        assert result["error"] == "worker failed" and result["ws_status"] == "error"


def test_pod_job_timeout_retains_partial_timings(tmp_path, machine, pod):
    pod.mode = "no-labels"
    run(tmp_path, machine, *pod.args(timeout="0"), code=1)
    result = pod.result()
    assert result["status"] == "error" and "replay not final" in result["error"]
    assert result["ws_status"] == "completed" and result["wall_final_s"] is None
    assert result["timings"] == {"sam3": 3.14}
    assert result["replay"]["id"] == JOB and result["window_labels_aborted"] is None


def test_pod_job_handles_upload_longer_than_one_poll(tmp_path, machine, pod):
    pod.mode = "slow"
    run(tmp_path, machine, *pod.args())
    result = pod.result()
    assert result["status"] == "done"
    assert result["wall_final_s"] >= 0.5


def test_pod_job_event_loading_and_busy_guards(tmp_path, machine, pod):
    pod.active = "other-job"
    run(tmp_path, machine, *pod.args(), code=2)
    assert "busy" in pod.result()["error"] and pod.requests == ["/api/job/active"]
    pod.event = "2026other"
    args = pod.args("--allow-busy", "--loaded-event", "--config-json", '{"window_labels":false}')
    run(tmp_path, machine, *args, code=2)
    assert "event load failed" in pod.result()["error"] and not pod.uploads
    pod.event = EVENT
    pod.mode = "no-labels"
    run(tmp_path, machine, *args)
    result = pod.result()
    assert result["status"] == "done" and result["ws_status"] == "completed"
    assert result["window_labels_aborted"] is None and result["wall_job_s"] is not None
    assert "/api/event/load" not in pod.requests


@pytest.mark.parametrize("mode,code", [("complete", 0), ("reject", 2)])
def test_pod_job_writes_profile_before_terminal_status(tmp_path, machine, pod, mode, code):
    pod.mode = mode
    run(tmp_path, machine, *pod.args("--pyspy-rate=12", profile=True), code=code)
    result = pod.result()
    assert result["status"] == ("done" if not code else "error")
    if mode == "reject":
        assert "rejected" in result["error"]
    assert result["profile"]["pyspy_rate"] == 12
    assert "pyspy_error" in result["profile"]
    assert "Test.gpu.csv" in result["profile"]["files"]


def test_pod_job_termination_flushes_profile(tmp_path, machine, pod):
    pod.mode = "hold"
    child = subprocess.Popen([BIN, *pod.args(profile=True)], cwd=tmp_path, env=machine)
    try:
        assert pod.websocket.wait(4)
        child.terminate()
        assert child.wait(timeout=5) == 143
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
    result = pod.result()
    assert result["status"] == "error" and result["error"] == "Interrupted."
    assert "profile" in result


def test_pod_job_termination_before_submission(tmp_path, machine, pod):
    pod.mode = "loading"
    child = subprocess.Popen([BIN, *pod.args(profile=True)], cwd=tmp_path, env=machine)
    try:
        assert pod.loading.wait(4)
        child.terminate()
        assert child.wait(timeout=3) == 143
    finally:
        pod.stop.set()
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
    result = pod.result()
    assert result["status"] == "error" and result["error"] == "Interrupted."
    assert "profile" not in result and not pod.uploads


def test_pod_job_help_and_invalid_options(tmp_path, machine, pod):
    output = run(tmp_path, machine, "pod-job", "--help")
    for flag in ("--no-profile", "--app-dir", "--pyspy-rate", "--allow-busy"):
        assert flag in output
    for flag in ("--label=../bad", "--typo", "--config-json=[]", "--pyspy-rate=0"):
        run(tmp_path, machine, *pod.args(flag), code=2)
    assert not pod.progress.exists() and not pod.requests


def test_pod_job_records_solver_stage_between_progress_ticks(tmp_path, machine, pod):
    pod.mode = "solve"
    run(tmp_path, machine, *pod.args())
    report = pod.result()
    assert report["status"] == "done"
    assert report["message"] == "Solving paths" and report["progress"] == 99


def test_native_driver_tracks_and_evaluates_with_real_server(tmp_path, native_server):
    """Drive two calibrated views with deterministic detector and reader predictions."""
    client, db = native_server
    tools = tmp_path / "tools"
    tools.mkdir()
    smi = tools / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 123\n")
    smi.chmod(0o755)
    env = {"PATH": f"{tools}:/usr/bin:/bin", "HOME": str(tmp_path)}
    # The fixture uses a private database name. The deployment convention is
    # APP_DIR/frc_scorer.db and both paths point at the same disposable file.
    (tmp_path / "frc_scorer.db").symlink_to(db)
    assets = tmp_path / "private"
    assets.mkdir()
    clip = make_bench_views(assets, ROOT)
    for src in assets.iterdir():
        if src.is_dir():
            shutil.copytree(src, tmp_path / src.name, symlinks=True, dirs_exist_ok=True)
    load_fixture(client, tmp_path)
    out = tmp_path / "timings.json"
    config = {
        "tracking_backend": "sam3", "whole_match": False,
        "team_reader": "local", "window_labels": False, "robot_orientation": False,
        "hud_post_render": False, "floor_fuel_track": False, "selective_app_weight": 0.0,
        "gdrive_upload": False, "gdrive_upload_video": False,
    }
    cmd = [
        BIN, "pod-job", "--loaded-event", "--no-profile", "--video", clip,
        "--match-key", "2026sim_qm8", "--event", "2026sim",
        "--host", f"127.0.0.1:{client.base_url.port}", "--out", out,
        "--config-json", json.dumps(config), "--final-timeout", "5",
    ]
    result = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, timeout=30)
    record = json.loads(out.read_text()) if out.exists() else {}
    assert result.returncode == 0, (result.stderr, record)
    assert record["status"] == "done" and record["ws_status"] == "completed"
    assert record["timings"]["sam3_tracking"] > 0
    replay = client.get(f'/api/replays/{record["job_id"]}/download/data').json()
    assert len(replay["frames"]) == 12 and replay["summary"]["tracking_backend_used"] == "sam3"
    assert replay["frames"][0]["robots"][0]["field_pos"] == pytest.approx([3.0, 4.0])
    assert replay["summary"]["reader_results"][0]["team_number"] == "3128"

    fingerprint = json.loads(run(tmp_path, env, "evaluate", "fingerprint", clip))
    labels = [{
        "team": "3128", "alliance": "blue", "station": 1,
        "video": {"fps": 6, "fingerprint": fingerprint},
        "keyframes": [
            {"frame": i, "state": "visible", "field_xy": [3, 4]} for i in range(12)
        ],
    }]
    (tmp_path / "truth.json").write_text(json.dumps(labels))
    scores = json.loads(run(
        tmp_path, env, "evaluate", "score", "--match-key", "2026sim_qm8",
        "--db", db, "--gt-docs", "truth.json", "--eval-step", "0", "--json", "result.json",
    ))
    assert scores == json.loads((tmp_path / "result.json").read_text())
    assert scores["replay_id"] == record["job_id"]
    assert scores["headline"]["n_processed"] == 12
    assert scores["headline"]["coverage"] == 1.0
    assert scores["headline"]["err"]["mean"] == 0.0
