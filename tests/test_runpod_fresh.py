"""Deployment defaults for a fresh checkout, without a provider or GPU."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

RUNPOD = Path(__file__).resolve().parents[1] / "deploy" / "runpod"
sys.path.insert(0, str(RUNPOD))
import runpod_cli as cli


@pytest.mark.parametrize("command", [["up"], ["push"], ["swarm", "up", "--name", "example"]])
def test_bundle_ref_follows_detached_checkout_only(monkeypatch, command):
    monkeypatch.setattr(cli, "git", lambda *args: "feature")
    assert cli.parse_args(command).ref == "main"
    monkeypatch.setattr(cli, "git", lambda *args: "")
    assert cli.parse_args(command).ref == "HEAD"
    assert cli.parse_args(command + ["--ref", "other"]).ref == "other"


@pytest.mark.parametrize("host, expected", [(None, "127.0.0.1"), ("127.0.0.2", "127.0.0.2")])
def test_serve_exports_loopback_by_default(tmp_path, host, expected):
    env = {"PATH": os.environ["PATH"], "FRC_WS": str(tmp_path), "FRC_APP": str(tmp_path)}
    if host:
        env["FRC_HOST"] = host
    # Exercise checkout ownership and the pod launcher with an already built
    # fixture. No network request, compiler, or scorer process runs here.
    (tmp_path / "web/host").mkdir(parents=True)
    (tmp_path / "web/scorer_process.sh").symlink_to(RUNPOD.parents[1] / "web/scorer_process.sh")
    (tmp_path / "web/host/build.sh").write_text("exit 0\n")
    # Capture the server environment without starting a process on the real port.
    script = """
        setsid() { printenv FRC_HOST > "$FRC_APP/host"; }
        curl() { echo 200; }
        source "$1" start
        wait
    """
    subprocess.run(["bash", "-c", script, "bash", RUNPOD / "serve.sh"],
                   env=env, timeout=10, check=True)
    assert (tmp_path / "host").read_text().strip() == expected
