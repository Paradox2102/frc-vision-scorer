"""Exercise developer commands in a private checkout with a loopback-only scorer."""

import base64
import hashlib
import json
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from tests.test_native_launcher import BIN, ROOT, machine, run  # noqa: F401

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


def test_benchmark_table_regeneration_and_validation(tmp_path, machine):
    directory = tmp_path / "benchmarks"
    shutil.copytree(ROOT / "benchmarks/results", directory / "results")
    trials = directory / "concurrency.csv"
    shutil.copy(ROOT / "benchmarks/concurrency.csv", trials)
    result = directory / "RESULTS.md"
    reference = (ROOT / "benchmarks/RESULTS.md").read_bytes()

    def tables(*args, code=0):
        run(tmp_path, machine, "benchmarks", *args, code=code)

    tables("--check", code=1)
    assert not result.exists()
    tables()
    assert result.read_bytes() == reference
    tables("--check")
    result.write_text("stale")
    tables("--check", code=1)
    assert result.read_text() == "stale"

    source = next((directory / "results").glob("*.json"))
    duplicate = directory / "results/duplicate.json"
    existing = json.loads(source.read_text())
    duplicate.write_text(json.dumps(dict(reversed(existing.items()))))
    tables(code=1)
    duplicate.unlink()
    backup = tmp_path / "example.json"
    source.rename(backup)
    source.symlink_to(backup)
    tables(code=1)
    source.unlink()
    backup.rename(source)
    tables()
    rows = trials.read_text().splitlines()
    for field, value in (("frames", "0"), ("errors", "1"), ("retries", "1"), ("views", "4")):
        fields = rows[1].split(",")
        fields[rows[0].split(",").index(field)] = value
        changed = [rows[0], ",".join(fields), *rows[2:]]
        trials.write_text("\n".join(changed) + "\n")
        tables(code=1)
        assert result.read_bytes() == reference


def test_docker_measurement_and_exclusive_host_export(tmp_path, machine):
    docker = tmp_path / "tools/docker"
    docker.write_text(
        """#!/bin/sh
set -eu
test "$1" = compose
test -z "${JEV_TYPESAFE_API_TOKEN:-}"
test -z "${TBA_API_KEY:-}"
test "$HF_TOKEN" = hf-nonsecret-placeholder
printf '%s\\n' "$@" > args.txt
echo 'unrelated stdout'
printf 'PARALLAX_RESULT '
cat simulated.json
"""
    )
    docker.chmod(0o755)
    machine.update(
        HF_TOKEN="hf-nonsecret-placeholder",
        TBA_API_KEY="unused-placeholder",
        PARALLAX_GPU_ACCESS="toolkit",
    )
    plan = json.loads(run(tmp_path, machine, "config", "--runtime=docker"))
    cpu = plan["hardware"]["cpus"]
    measured = {
        "ok": True,
        "checks": [{"name": "Accelerator", "status": "pass", "detail": "CUDA"}],
        "message": "Measurement complete.",
        "benchmark": {
            "frame_workers": 1,
            "parallel_analysis": False,
            "cpus": cpu,
            "detector_ms": 8,
            "load_ms": {"1": 123},
            "hud_ms": {"serial": 45.6},
        },
        "tracking": None,
    }
    write_json(tmp_path / "simulated.json", measured)
    args = ["benchmark", "--runtime=docker", "--json"]
    state = json.loads(run(tmp_path, machine, *args, "--apply"))
    assert state["ok"] and state["benchmark"] == measured["benchmark"]
    saved = tmp_path / "config/benchmark.json"
    before = saved.read_bytes()
    argv = (tmp_path / "args.txt").read_text().splitlines()
    assert argv[-7:] == [
        "bash", "deploy/docker/native.sh", "launcher", "__benchmark",
        "CUDA", str(cpu), "micro",
    ]
    assert "HF_TOKEN" in argv
    assert "-p" not in argv and "TBA_API_KEY" not in argv
    assert all("dummy" not in a and "placeholder" not in a for a in argv)
    measured["tracking"] = {
        "loaders": 1,
        "torch": "2.9.0",
        "samples": {
            name: [{"seconds": 1.5, "peak_mib": 17}] * 3
            for name in ("speed", "balanced", "detail")
        },
    }
    write_json(tmp_path / "simulated.json", measured)
    report = tmp_path / "result.json"
    options = [*args, "--presets", "--provider=other", "--export", str(report)]
    state = json.loads(run(tmp_path, machine, *options))
    assert state == measured
    raw = report.read_text()
    assert "dummy" not in raw and "placeholder" not in raw and str(tmp_path) not in raw
    record = json.loads(raw)
    assert record["runtime"] == "docker" and record["provider"] == "other"
    assert record["cameras"] == record["jobs"] == 1
    assert record["tracking"] == measured["tracking"]
    arg_file = tmp_path / "args.txt"
    assert arg_file.read_text().splitlines()[-1] == "presets"
    assert str(report) not in arg_file.read_text()
    arg_file.unlink()
    run(tmp_path, machine, *options, code=1)
    assert report.read_text() == raw and not arg_file.exists()
    write_json(tmp_path / "simulated.json", {"ok": True})
    run(tmp_path, machine, *args, "--apply", code=1)
    assert saved.read_bytes() == before


def test_container_entrypoint_with_native_benchmark_probe(tmp_path, machine):
    """Exercise the container script, IPC, generated JPEGs and native HUD on CPU."""
    shutil.copytree(ROOT / "deploy/docker", tmp_path / "image/deploy/docker")
    root = tmp_path / "image"
    (root / "web").mkdir()
    (root / "web/package.lock").write_text("test")
    tools = tmp_path / "tools"
    # Simulate the container build cache. Use the real native launcher for
    # the worker protocol and replace only the model process in this test.
    (tools / "pkg-config").write_text("#!/bin/sh\necho 1.2.3\n")
    (tools / "blood").write_text(
        """#!/bin/sh
set -eu
case "$1" in
    --version) echo test ;;
    pkg) test "$2" = fetch ;;
    build)
        test "$2" = launch.main
        test "$3" = --frozen
        test "$4" = -o
        echo "$2" >>"$HOME/builds"
        cat >"$5" <<'SCRIPT'
#!/bin/sh
set -eu
test "$PARALLAX_MODEL_PYTHON" = /opt/parallax/bin/python
export PARALLAX_MODEL_PYTHON="$HOME/tools/model"
exec "$TEST_EXE" "$@"
SCRIPT
        chmod +x "$5" ;;
    *) exit 2 ;;
esac
"""
    )
    (tools / "model").write_text(
        f"#!{sys.executable}\n"
        + """import json, os, pathlib, sys
assert 'JEV_TYPESAFE_API_TOKEN' not in os.environ
assert 'TBA_API_KEY' not in os.environ
assert sys.argv[1:] == ['-u', '-B', '-m', 'web.model_worker']
stream = sys.stdin.buffer
while line := stream.readline():
    row = json.loads(line)
    count = 3 * row['width'] * row['height']
    assert len(stream.read(count)) == count
    op = row['op']
    with open('ops', 'a') as calls:
        print(op, file=calls)
    if op == 'bench_device':
        reply = {'backend': 'CUDA', 'torch': '2.9.0'}
    elif op == 'bench_load':
        frames = list(pathlib.Path(row['options']['path']).glob('*.jpg'))
        assert all(f.read_bytes().startswith(bytes([255, 216])) for f in frames)
        reply = len(frames)
    elif op == 'bench_equal':
        reply = True
    else:
        assert op == 'detect' and (row['width'], row['height']) == (960, 540)
        assert row['options']['imgsz'] == 640
        reply = None
    print(json.dumps({'benchmark': reply}), flush=True)
"""
    )
    for name in ("pkg-config", "blood", "model"):
        (tools / name).chmod(0o755)
    machine.update(
        PARALLAX_MODEL_ROOT=str(tmp_path),
        TBA_API_KEY="dummy-must-not-leak",
        TEST_EXE=str(BIN),
        TMPDIR=str(tmp_path / "scratch"),
    )
    args = [
        "bash",
        "deploy/docker/native.sh",
        "launcher",
        "__benchmark",
        "CUDA",
        "4",
        "micro",
    ]
    result = subprocess.run(
        args, cwd=root, env=machine, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    assert "dummy-must-not-leak" not in result.stdout + result.stderr
    record = json.loads(result.stdout.removeprefix("PARALLAX_RESULT "))
    assert record["ok"] and record["tracking"] is None
    assert record["benchmark"]["cpus"] == 4
    assert set(record["benchmark"]["hud_ms"]) == {"serial", "parallel"}
    calls = (root / "ops").read_text().splitlines()
    assert calls.count("detect") == 6
    assert calls.count("bench_load") == 12
    assert calls.count("bench_equal") == 2
    assert not list((tmp_path / "scratch").iterdir())
    # Invalid probes avoid any model work, still checking the build cache.
    args[-1] = "unknown"
    result = subprocess.run(
        args, cwd=root, env=machine, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 2
    assert (tmp_path / "builds").read_text().splitlines() == ["launch.main"]


def test_native_pulled_scoring_without_local_replay(dev, tmp_path, machine):
    """A pulled match must not shadow or write a local replay with the same id."""
    job = "feed-1234"
    replay(tmp_path, job, True, wrong=True)
    local = tmp_path / "web/replays" / job / "meta.json"
    before = local.read_bytes()
    database = tmp_path / "frc_scorer.db"
    snapshot = database.read_bytes()
    row = {"id": job, "match_key": MATCH, "created_at": "2026-12-20"}
    file = tmp_path / "pulled.json"
    write_json(file, row)
    meta = json.loads(before)
    for frame in meta["frames"]:
        frame["robots"][0]["team_number"] = 42
    meta["summary"].update(
        output_center_push={"m": 0.125},
        autonomous_paths={
            "B2": [
                {"timestamp": 5, "field_pos": [0, 0]},
                {"timestamp": 6, "field_pos": [0, 8.069]},
            ]
        },
    )
    write_json(tmp_path / "pulled-meta.json", meta)
    truth = {
        "robots": [
            {
                "team_number": 42,
                "alliance": "blue",
                "position": 1,
                "scouts": [{"data": {"auto_field": ["100,0", "100,52.5"]}}],
            }
        ]
    }
    write_json(tmp_path / "data/manta_cache/2026abc_qual_1.json", truth)
    args = [
        "evaluate", "pulled", "--replay-json", str(file),
        "--meta", "pulled-meta.json", "--video", "input.mp4", "--match", "1",
    ]
    output = json.loads(run(tmp_path, machine, *args))
    assert output["gt"]["label_correct"] == 1
    assert output["gt"]["score_shift_m"] == 0.35
    assert output["manta"]["agg_meanNN"] == 0
    assert output["manta"]["slot_map"] == {"B2": "1:42"}
    assert output["manta"]["mislabel"] == 1
    assert output["manta"]["blue_cov"] == {"42": 100}
    assert local.read_bytes() == before and database.read_bytes() == snapshot
    assert "skipped" in json.loads(run(tmp_path, machine, *args, "--no-manta"))["manta"]


def test_audit_sample_jev_and_score(dev, tmp_path, machine):
    """Run all three stages. Replace curl with a local executable that parses stdin."""
    job = "feed-1234"
    replay(tmp_path, job, True)
    write_json(
        tmp_path / "data/field/composite_layout.json",
        {"cameras": {"main": {"crop": [0, 0, 128, 96]}}},
    )
    write_json(
        tmp_path / "web/uploads/calibration_2026abc_main.json",
        {
            "image_size": [128, 96],
            "mode": "homography",
            "H": [[0.04, 0, 0], [0, 0.04, 0], [0, 0, 1]],
        },
    )
    machine["JEV_URL"] = "https://judge.invalid/v1/systemone"
    # No installed curl or network access is required. Even an accidental
    # command lookup elsewhere cannot escape this one-directory search path.
    machine["PATH"] = str(tmp_path / "tools")
    helper = tmp_path / "tools/curl"
    helper.write_text(
        f"#!{sys.executable}\n"
        + """import json, os, sys
assert 'dummy-must-not-leak' not in ' '.join(sys.argv)
assert os.environ['PARALLAX_AUTH'] == 'dummy-must-not-leak'
request = json.load(sys.stdin)
assert len(request['assets']) == 1
asset = next(iter(request['assets'].values()))
assert asset['type'] == 'image' and asset['data_base64'].startswith('/9j/')
assert '42' in request['questions']['team']['criteria']
answer = {'answers': {'team': {'probabilities': {'42': .923456, '81': .076544}}}}
print(json.dumps(answer))
print('200', end='')
"""
    )
    helper.chmod(0o755)

    def command(name, *args, code=0):
        raw = run(tmp_path, machine, "evaluate", "audit-" + name, *args, code=code)
        return json.loads(raw) if not code else raw

    folder = tmp_path / "audit"
    summary = command("sample", "--replay", job, "--out", str(folder))
    assert summary["strata"] == {"match|B1": {"N": 3, "n": 3}}
    assert summary["roster"] == {"blue": ["42"], "red": ["81"]}
    assert summary["frame_period_s"] == pytest.approx(8 / 30)
    assert len((folder / "items.jsonl").read_text().splitlines()) == 3
    jpg = folder / "items/s000/main.jpg"
    assert cv2.imread(str(jpg)).shape == (512, 512, 3)
    for mode in ("multi", "views"):
        stats = command("jev", "--audit", str(folder), "--mode", mode)
        assert stats["requests"] == 3
        answers = folder / f"answers_jev_{mode}.jsonl"
        votes = [json.loads(line) for line in answers.read_text().splitlines()]
        assert [v["team"] for v in votes] == ["42"] * 3
        assert votes[0]["confidence"] == 0.9235
    report = command(
        "score", "--audit", str(folder), "--answers", str(answers),
        "--json", "summary.json", "--dump", "dump.jsonl", "--report",
    )
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result == report["score"]
    assert result["misid"] == 0 and result["ci"] == [0, 0]
    assert report["truth"]["matched"] >= 2
    assert report["truth"]["wrong"] == 0
    assert len((tmp_path / "dump.jsonl").read_text().splitlines()) == 3
    # An altered manifest cannot use the reader to exfiltrate other files.
    jpg.unlink()
    jpg.symlink_to(tmp_path / "input.mp4")
    command("jev", "--audit", str(folder), code=1)
