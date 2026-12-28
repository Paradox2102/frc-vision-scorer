"""Exercise a self-contained scorer outside a source or model checkout."""

import json
import os
import socket
import subprocess
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def test_native_distribution(tmp_path):
    dist = tmp_path / "scorer"
    subprocess.run(
        ["bash", "web/host/bundle.sh", "--from-build", dist], cwd=ROOT, check=True
    )
    allowed = set((ROOT / "web/host/model-files.txt").read_text().splitlines())
    tracked = subprocess.check_output(
        ["git", "ls-files", "web/*.py", "launcher/*.py"], cwd=ROOT, text=True
    ).splitlines()
    assert set(tracked) == allowed
    assert allowed == {str(p.relative_to(dist)) for p in dist.rglob("*.py")}
    assert not list(dist.rglob("*.so"))
    assert not any(
        (dist / name).exists()
        for name in (".env", ".venv", "frc_scorer.db", "web/replays", "web/uploads")
    )
    assert all(not p.is_symlink() for p in dist.rglob("*"))
    assert all(
        (dist / ".parallax-dev/blood" / name).read_bytes().startswith(b"\x7fELF")
        for name in ("launcher", "judge", "parallax")
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(
        HOME=str(tmp_path),
        PATH="/usr/bin:/bin",
        FRC_PORT=str(port),
        HF_HUB_OFFLINE="1",
        PARALLAX_MODEL_PYTHON="/bin/false",
    )
    # Direct starts must import settings, ignore shell syntax, and leave
    # explicit environment values and empty reader URLs intact.
    (dist / ".env").write_text(
        "export SAM3_TRACK_FPS='8'\nFRC_PORT=1\nTEAM_READER=local # offline\n"
        "JEV_URL=\nTBA_API_KEY=$(touch injected)\n"
    )

    def run(*args):
        return subprocess.run(
            args,
            cwd=dist,
            env=env,
            check=True,
            timeout=30,
            text=True,
            capture_output=True,
        ).stdout

    assert (
        run("./parallax", "--version").strip() in (dist / "pyproject.toml").read_text()
    )
    assert "2026cur_qm8" in run("./parallax", "dev", "list")
    run("./parallax", "benchmarks", "--check")
    try:
        run("bash", "web/start.sh")
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as c:
            for _ in range(100):
                try:
                    response = c.get("/api/settings")
                    break
                except httpx.ConnectError:
                    time.sleep(0.025)
            else:
                raise AssertionError("Bundled server did not start")
            assert response.status_code == 200
            assert "injected" not in response.text
            knobs = {row["name"]: row["effective"] for row in response.json()["knobs"]}
            assert knobs["sam3_track_fps"] == 8
            assert knobs["team_reader"] == "local"
            assert c.get("/").status_code == 200
            assert not (dist / "injected").exists()
            assert "already running" in run("bash", "web/start.sh")
            status = c.get("/api/status")
            assert status.status_code == 200
            assert "injected" not in json.dumps(status.json())
    finally:
        run("bash", "web/stop.sh")
    assert not (dist / ".parallax-dev/blood/run/server.pid").exists()


def test_direct_rocm_start_requires_reader_opt_in(tmp_path):
    launcher = ROOT / ".parallax-dev/blood/launcher"
    probe = tmp_path / "probe"
    env = {
        "HOME": str(tmp_path),
        "PATH": "/usr/bin:/bin",
        "PARALLAX_MODEL_PYTHON": str(probe),
    }

    def gate(**options):
        return subprocess.run(
            [launcher, "__rocm_gate"],
            cwd=tmp_path,
            env={**env, **options},
            capture_output=True,
            text=True,
        )

    blocked = gate(JEV_TYPESAFE_API_TOKEN="example")
    assert blocked.returncode == 2 and "charges" in blocked.stderr
    assert gate(JEV_URL="").returncode == 2
    opted_in = dict(JEV_URL="", JEV_TYPESAFE_API_TOKEN="example")
    assert gate(**opted_in).returncode == 1
    probe.write_text("""#!/bin/sh
case "$4" in
    inspect) echo '{"backend":"ROCm","device":"test"}' ;;
    test) echo '{"arithmetic":16,"kept":[0]}' ;;
    *) exit 1 ;;
esac
""")
    probe.chmod(0o755)
    assert gate(**opted_in).returncode == 0


def test_model_environment_no_longer_installs_the_scorer_stack():
    path = ROOT / "deploy/runpod/requirements-runpod.txt"
    pins = {line.split("==")[0] for line in path.read_text().splitlines()}
    retired = {
        "fastapi",
        "uvicorn",
        "websockets",
        "starlette",
        "uvloop",
        "httptools",
        "python-multipart",
        "aiosqlite",
        "anthropic",
        "pytesseract",
        "supervision",
    }
    assert not retired & pins
    assert {
        "torch",
        "torchvision",
        "pupil-apriltags",
        "ultralytics",
        "transformers",
    } <= pins
