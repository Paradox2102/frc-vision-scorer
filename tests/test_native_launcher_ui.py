"""Exercise the compiled launcher and real loopback scorer in isolated directories."""

import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from tests.test_native_launcher import BIN, HOST, ROOT, machine, run  # noqa: F401


@pytest.fixture
def launcher_ui(tmp_path, machine, request):
    if getattr(request, "param", None) == "check":
        config = Path(machine["PARALLAX_CONFIG_DIR"])
        config.mkdir()
        (config / "updates.json").write_text(json.dumps({str(tmp_path.resolve()): "check"}))
        curl = tmp_path / "tools/curl"
        curl.write_text(
            "#!/bin/sh\necho x >> checks.count\n"
            "printf '%s\\n200' '{\"tag_name\":\"v2099.1.2.3\"}'\n"
        )
        curl.chmod(0o755)
    for name in ("launcher", "web/static", "docs/blog/img", "benchmarks"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(ROOT / name)
    directory = tmp_path / ".parallax-dev/blood"
    directory.mkdir(parents=True)
    (directory / "parallax").symlink_to(HOST)
    log = tmp_path / "launcher.out"
    with log.open("w") as stream, subprocess.Popen(
        [BIN, "web", "--port", "0"],
        cwd=tmp_path,
        env=machine,
        stdout=stream,
        stderr=stream,
    ) as p:
        try:
            for _ in range(300):
                assert p.poll() is None
                text = log.read_text()
                result = re.search(r"(http://127\.0\.0\.1:\d+)/#([\w-]{43})\n", text)
                if result:
                    break
                time.sleep(0.03)
            else:
                pytest.fail("The launcher did not publish its loopback address")
            origin, token = result.groups()
            assert token not in next(line for line in text.splitlines() if "ssh " in line)
            with httpx.Client(base_url=origin, trust_env=False, timeout=8) as client:
                yield client, {"Origin": origin, "X-Launcher": token}, p
        finally:
            if p.poll() is None:
                p.terminate()
            try:
                p.wait(timeout=18)
            except subprocess.TimeoutExpired:
                p.kill()
                raise
    assert p.returncode == 0
    assert "dummy-must-not-leak" not in log.read_text()


def api(ui, action, body=None, status=200):
    client, headers, _ = ui
    response = client.post("/" + action, headers=headers, json={} if body is None else body)
    assert response.status_code == status, response.text
    assert "dummy-must-not-leak" not in response.text
    assert "test-credential-value" not in response.text
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def idle(ui, ready=False):
    for _ in range(250):
        state = api(ui, "status")
        if not state["task"] and (state["ready"] or not ready):
            return state
        time.sleep(0.05)
    pytest.fail(f"Launcher task did not finish. Last status {state}")


def test_loopback_assets_and_csrf(launcher_ui, tmp_path):
    client, headers, _ = launcher_ui
    for path in ("/", "/launcher.js", "/launcher.css", "/logo.svg", "/favicon.ico", "/field.jpg"):
        r = client.get(path)
        assert r.status_code == 200 and r.content
        assert r.headers["referrer-policy"] == "no-referrer"
        assert r.headers["x-content-type-options"] == "nosniff"
        assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert client.get("/", headers={"Host": "example.org"}).status_code == 404
    assert client.get("/pyproject.toml").status_code == 404
    body = {"settings": {}, "keys": {"HF_TOKEN": "test-credential-value"}}
    for bad in (
        {},
        headers | {"Origin": "https://example.org"},
        headers | {"Host": "example.org"},
        headers | {"X-Launcher": "abc"},
        headers | {"Content-Type": "text/plain"},
    ):
        assert client.post("/save", headers=bad, json=body).status_code == 403
    api(launcher_ui, "save", [], 400)
    api(launcher_ui, "save", {"settings": "X" * 16385}, 400)
    api(launcher_ui, "save", {"settings": {"jobs": 99}}, 400)
    api(launcher_ui, "save", {"settings": {}, "keys": {"BAD": "anything"}}, 400)
    assert not (tmp_path / "config/credentials.json").exists()


def test_ui_configuration_and_commands(launcher_ui, tmp_path):
    client, _, proc = launcher_ui
    loaded = api(launcher_ui, "load")
    assert loaded["browser"] is True and loaded["max_jobs"] == 4
    assert loaded["defaults"] == loaded["settings"]
    assert "nvidia-24gb" in loaded["profiles"]
    assert isinstance(loaded["references"], list)
    assert isinstance(loaded["replays"], list)
    for action in ("preview", "start", "save"):
        body = {"settings": {"port": client.base_url.port}}
        assert "port" in api(launcher_ui, action, body, 400)["error"]
    cfg = {"mode": "detail", "jobs": 1}
    plan = api(launcher_ui, "preview", {"settings": cfg})
    assert plan["env"]["SAM3_TRACK_FPS"] == "15"
    assert plan["credentials"]["HF_TOKEN"] is False
    saved = api(launcher_ui, "save", {"settings": cfg, "keys": {"HF_TOKEN": "test-credential-value"}})
    assert saved["credentials"]["HF_TOKEN"] is True
    assert api(launcher_ui, "load")["settings"]["mode"] == "detail"
    credentials = tmp_path / "config/credentials.json"
    assert json.loads(credentials.read_text()) == {"HF_TOKEN": "test-credential-value"}
    api(launcher_ui, "update", {"version": "9999"}, 400)
    api(launcher_ui, "apply", {"settings": cfg}, 400)
    api(launcher_ui, "clear", {"settings": cfg})
    api(launcher_ui, "rescan", {"settings": cfg})
    assert idle(launcher_ui)["message"] == "Hardware refreshed."
    api(launcher_ui, "quit")
    assert proc.wait(timeout=6) == 0


@pytest.mark.parametrize("stop_in_browser", [False, True])
def test_ui_lifecycle(launcher_ui, stop_in_browser):
    _, _, proc = launcher_ui
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        cfg = {"settings": {"port": port, "reader": "hosted", "mode": "speed"}}
        sock.listen(1)
        assert "busy" in api(launcher_ui, "start", cfg, 400)["error"]
    api(launcher_ui, "start", cfg)
    state = idle(launcher_ui, ready=True)
    assert state["running"] and state["port"] == port
    api(launcher_ui, "start", cfg, 400)
    api(launcher_ui, "quit", {}, 400)
    api(launcher_ui, "rescan", cfg, 400)
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
        knobs = client.get("/api/settings").json()["knobs"]
        assert {k["name"]: k["effective"] for k in knobs}["sam3_track_fps"] == 5
    if stop_in_browser:
        api(launcher_ui, "stop")
        assert idle(launcher_ui)["running"] is False
    else:
        proc.terminate()
        assert proc.wait(timeout=14) == 0
    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", port)) != 0


def test_reserved_and_busy_launcher_ports(tmp_path, machine):
    for port in ("555", "8105", "8004"):
        run(tmp_path, machine, "web", "--port", port, code=2)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        run(tmp_path, machine, "web", "--port", str(sock.getsockname()[1]), code=2)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux desktop entries")
def test_desktop_entry(tmp_path, machine):
    base = tmp_path / "100% app"
    base.mkdir()
    run(base, machine, "install-desktop")
    path = tmp_path / ".local/share/applications/parallax-launcher.desktop"
    assert os.access(path, os.X_OK)
    assert f'Exec="{tmp_path}/100%% app/parallax" desktop' in path.read_text()


@pytest.mark.parametrize("launcher_ui", ["check"], indirect=True)
def test_startup_policy_runs_once_per_process(launcher_ui, tmp_path):
    for _ in range(2):
        assert api(launcher_ui, "load")["settings"]["startup_updates"] == "check"
        status = idle(launcher_ui)
        assert status["available"] == "2099.1.2.3"
        assert "2099.1.2.3" in status["update_notice"]
    api(launcher_ui, "update", {"version": "2099.1.2.2"}, 400)
    assert (tmp_path / "checks.count").read_text().splitlines() == ["x"]
