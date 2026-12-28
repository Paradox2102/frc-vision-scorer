"""Run the native launcher without an ML environment or credentials."""

import json
import os
import socket
import stat
import subprocess
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(
    os.getenv("PARALLAX_TEST_LAUNCHER", ROOT / ".parallax-dev/blood/launcher")
).resolve()
HOST = Path(
    os.getenv("PARALLAX_TEST_HOST", ROOT / ".parallax-dev/blood/parallax")
).resolve()


@pytest.fixture
def machine(tmp_path):
    if not BIN.is_file():
        pytest.fail("Build the launcher with bash web/host/build.sh")
    tools = tmp_path / "tools"
    tools.mkdir()
    smi = tools / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 'NVIDIA Test, 24576, 17000, 610.1'\n")
    smi.chmod(0o755)
    cfg = tmp_path / "config"
    for name in ["deploy", "pyproject.toml"]:
        (tmp_path / name).symlink_to(ROOT / name)
    for venv in [".venv", ".venv-gemma4"]:
        folder = tmp_path / venv / "bin"
        folder.mkdir(parents=True)
        (folder / "python").symlink_to("/bin/false")
    for path in (
        "runs/train/det_v5_yolo26l_1280/weights/best.pt",
        "runs/train/det_v5_rtdetrl_1024/weights/best.pt",
        "runs/train/frc_bumpers_2026cur_v3/weights/best.pt",
        "data/teacher/models/s1_digits.pt",
        "data/teacher/models/s4_embedder.pt",
        "data/teacher/models/field_keypoints_2026.pt",
        "data/teacher/models/frc_judge_e4b_v3.tar",
    ):
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(bytes(2048))
    env = {
        "PATH": f"{tools}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "HF_HUB_OFFLINE": "1",
        "PARALLAX_CONFIG_DIR": str(cfg),
        "JEV_TYPESAFE_API_TOKEN": "dummy-must-not-leak",
    }
    return env


def run(tmp_path, env, *args, code=0):
    p = subprocess.run(
        [BIN, *args], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=10
    )
    assert "dummy-must-not-leak" not in p.stdout + p.stderr
    assert p.returncode == code, (p.returncode, p.stderr)
    return p.stdout


def test_native_setup_settings_and_policy(tmp_path, machine):
    plan = json.loads(
        run(
            tmp_path,
            machine,
            "setup",
            "--reset",
            "--mode=detail",
            "--workers",
            "auto",
            "--jobs",
            "1",
            "--frame-workers",
            "3",
            "--parallel-analysis",
            "off",
            "--startup-updates",
            "check",
        )
    )
    assert plan["profile"] == "nvidia-24gb"
    assert plan["issues"] == plan["missing"] == []
    assert plan["installation"]["environments"] == {
        ".venv": "existing",
        ".venv-gemma4": "existing",
    }
    assert plan["env"]["SAM3_TRACK_FPS"] == "15"
    assert plan["env"]["SAM3_FRAME_LOAD_WORKERS"] == "3"
    assert plan["env"]["PARALLEL_ANALYSIS"] == "0"
    assert plan["credentials"]["JEV_TYPESAFE_API_TOKEN"] is True
    assert "JEV_TYPESAFE_API_TOKEN" not in plan["env"]
    cfg = Path(machine["PARALLAX_CONFIG_DIR"])
    assert stat.S_IMODE((cfg / "settings.json").stat().st_mode) == 0o600
    assert "startup_updates" not in json.loads((cfg / "settings.json").read_text())
    assert json.loads((cfg / "updates.json").read_text()) == {
        str(tmp_path.resolve()): "check"
    }
    saved = json.loads(run(tmp_path, machine, "config"))
    assert saved["settings"] == plan["settings"]
    reset = json.loads(run(tmp_path, machine, "setup", "--reset"))
    assert reset["settings"]["startup_updates"] == "manual"
    assert reset["settings"]["mode"] == "balanced"


@pytest.mark.parametrize(
    "args",
    [
        ["--jobs", "5"],
        ["--port", "1023"],
        ["--workers", "-1"],
        ["--frame-workers", "3.5"],
        ["--reader", "no"],
        ["--profile", ""],
        ["--runtime", "bash"],
        ["--chunk", "8"],
        ["--bad-arg", "x"],
    ],
)
def test_invalid_setup_does_not_write_settings(tmp_path, machine, args):
    run(tmp_path, machine, "setup", *args, code=2)
    assert not (tmp_path / "config/settings.json").exists()


def test_native_hosted_opt_in(tmp_path, machine):
    machine.pop("JEV_TYPESAFE_API_TOKEN")
    cfg = json.loads(run(tmp_path, machine, "config", "--reader", "hosted"))
    assert any("token" in issue for issue in cfg["issues"])
    (tmp_path / ".env").write_text("JEV_TYPESAFE_API_TOKEN='dummy-must-not-leak'\n")
    cfg = json.loads(run(tmp_path, machine, "config", "--reader", "hosted"))
    assert not cfg["issues"] and cfg["env"]["ANNOUNCER"] == "0"
    assert cfg["env"]["JEV_URL"] == ""
    machine["JEV_TYPESAFE_API_TOKEN"] = ""
    assert json.loads(run(tmp_path, machine, "config", "--reader", "hosted"))["issues"]


def test_native_service_lifecycle(tmp_path, machine):
    directory = tmp_path / ".parallax-dev/blood"
    directory.mkdir(parents=True)
    (directory / "parallax").symlink_to(HOST)
    (tmp_path / "web").mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with subprocess.Popen(
        [BIN, "start", "--port", str(port), "--reader", "hosted", "--mode", "speed"],
        cwd=tmp_path,
        env=machine,
        stdout=subprocess.PIPE,
    ) as proc:
        try:
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=3
            ) as client:
                for _ in range(100):
                    assert proc.poll() is None
                    try:
                        knobs = client.get("/api/settings").json()["knobs"]
                        break
                    except httpx.ConnectError:
                        time.sleep(0.03)
                else:
                    pytest.fail("Native host did not become ready")
                by_name = {k["name"]: k for k in knobs}
                assert by_name["sam3_track_fps"]["effective"] == 5
                assert by_name["announcer"]["effective"] is False
                run(
                    tmp_path,
                    machine,
                    "start",
                    "--port",
                    str(port),
                    "--reader",
                    "hosted",
                    code=2,
                )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise
    assert proc.returncode == 0
    assert "dummy-must-not-leak" not in (tmp_path / "config/launcher.log").read_text()
    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", port)) != 0


def test_benchmark_clear_and_private_export(tmp_path, machine):
    config = Path(machine["PARALLAX_CONFIG_DIR"])
    config.mkdir()
    saved = config / "benchmark.json"
    saved.write_text("{}")
    report = tmp_path / "report.json"
    report.write_text("do not overwrite")
    for args in (["--export", str(report)], ["--clear", f"--export={report}"]):
        data = json.loads(run(tmp_path, machine, "benchmark", "--json", *args, code=1))
        assert not data["ok"] and data["message"]
        assert data["benchmark"] is None and data["tracking"] is None
        assert saved.is_file()
        assert report.read_text() == "do not overwrite"
    for args in (
        ["--clear", "--apply"],
        ["--presets", "--apply"],
        ["--export"],
        ["--provider=unknown"],
    ):
        run(tmp_path, machine, "benchmark", *args, code=2)
        assert saved.exists()
    data = json.loads(run(tmp_path, machine, "benchmark", "--clear", "--json"))
    assert data["ok"] and not saved.exists() and data["checks"] == []
    assert data["benchmark"] is None and data["tracking"] is None


def test_reference_listing_needs_no_model_environment(tmp_path, machine):
    result = run(tmp_path, machine, "dev", "list")
    assert "2026cur_qm8" in result and "2025hop_qm2" in result
