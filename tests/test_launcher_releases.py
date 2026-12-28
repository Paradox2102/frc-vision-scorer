"""Exercise the updater against real git history in temporary directories."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from launcher import updates
from launcher.config import Hardware, Store
from launcher.runtime import Runtime, docker_environment, docker_gpu_access
from launcher.server import LauncherServer

GPU = Hardware("Linux", "x86_64", "NVIDIA RTX 3090", 24576, 12, 32)


def test_version_order_and_filter(monkeypatch):
    monkeypatch.setattr(updates, "VERSION", "2026.1.2.0")
    for value in (
        "2026.1.0",
        "v2026.1.1.0",
        "2026.01.1.0",
        "2026.1.1.0-rc1",
        "2026.1.0.0;echo",
    ):
        with pytest.raises(ValueError):
            updates.number(value)
    for tag, result in (
        ("v2026.1.10.0", "2026.1.10.0"),
        ("v2026.1.2.0", None),
        ("v2025.3.2.0", None),
    ):
        monkeypatch.setattr(updates, "github", lambda path, tag=tag: {"tag_name": tag})
        assert updates.latest() == result
    monkeypatch.setattr(updates, "github", lambda path: {})
    assert updates.latest() is None
    monkeypatch.setattr(
        updates, "github", lambda path: {"tag_name": "v2027.1.0.0", "prerelease": True}
    )
    with pytest.raises(ValueError):
        updates.latest()


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    git(upstream, "init", "-q", "-b", "main")
    git(upstream, "config", "user.email", "test@example.org")
    git(upstream, "config", "user.name", "Test")
    for version in ("2026.1.0.0", "2026.1.1.0"):
        (upstream / "pyproject.toml").write_text(f'[project]\nversion = "{version}"\n')
        git(upstream, "add", "pyproject.toml")
        git(upstream, "commit", "-qm", version)
        git(upstream, "tag", "v" + version)
        if version == "2026.1.0.0":
            git(tmp_path, "clone", "-q", str(upstream), "local")
    root = tmp_path / "local"
    sha = git(upstream, "rev-parse", "HEAD")
    git(root, "remote", "set-url", "origin", updates.REMOTE)
    git(root, "config", "lfs.url", upstream.as_uri())
    monkeypatch.setattr(updates, "REMOTE", upstream.as_uri())
    monkeypatch.setattr(updates, "VERSION", "2026.1.0.0")
    monkeypatch.setattr(
        updates, "github", lambda path: {"sha": sha, "tag_name": "v2026.1.1.0"}
    )
    return root, sha


@pytest.mark.parametrize("detached", [True, False])
def test_fast_forward_releases_only(checkout, detached):
    root, sha = checkout
    if detached:
        git(root, "checkout", "-q", "--detach")
    (root / ".env").write_text("unchanged")
    assert "Installed" in updates.install(root, "2026.1.1.0")
    assert git(root, "rev-parse", "HEAD") == sha
    assert (root / ".env").read_text() == "unchanged"


@pytest.mark.parametrize(
    "problem", ["dirty", "branch", "origin", "sha", "stale", "diverged"]
)
def test_refuses_unsafe_or_stale_update(checkout, monkeypatch, problem):
    root, _ = checkout
    if problem == "dirty":
        (root / "pyproject.toml").write_text("editing")
    if problem == "branch":
        git(root, "switch", "-qc", "feature")
    if problem == "origin":
        git(root, "remote", "set-url", "origin", "https://example.org/fork")
    if problem == "sha":
        monkeypatch.setattr(
            updates, "github", lambda path: {"sha": "0" * 40, "tag_name": "v2026.1.1.0"}
        )
    if problem == "stale":
        monkeypatch.setattr(updates, "latest", lambda: "2026.1.2.0")
    if problem == "diverged":
        git(
            root,
            "-c",
            "user.email=test@example.org",
            "-c",
            "user.name=Test",
            "commit",
            "--allow-empty",
            "-qm",
            "other",
        )
    before = git(root, "rev-parse", "HEAD")
    with pytest.raises(ValueError):
        updates.install(root, "2026.1.1.0")
    assert git(root, "rev-parse", "HEAD") == before


def test_check_then_install_and_require_restart(tmp_path, monkeypatch):
    runtime = Runtime(Store(tmp_path, tmp_path / "prefs"), GPU)
    monkeypatch.setattr(updates, "latest", lambda: "2026.2.0.0")
    monkeypatch.setattr(
        updates, "install", lambda root, version: f"Installed {version}"
    )
    monkeypatch.setattr("launcher.runtime.free_port", lambda port: True)
    with LauncherServer(runtime) as server:
        server.api("updates", {})
        server.worker.join(2)
        assert server.api("status", {})["available"] == "2026.2.0.0"
        with pytest.raises(ValueError):
            server.api("update", {"version": "2026.1.0.0"})
        server.api("update", {"version": "2026.2.0.0"})
        server.worker.join(2)
        assert server.api("status", {})["updated"]
        with pytest.raises(ValueError, match="Reopen"):
            server.api("start", {"settings": {}})
        server.api("quit", {})


def test_docker_access(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setattr("launcher.runtime.shutil.which", lambda _: None)
    monkeypatch.setattr(Path, "exists", lambda p: str(p) != "/dev/nvidia1")
    monkeypatch.setattr(
        "launcher.runtime.probe",
        lambda *a: "default" if "context" in a else '{"runc":{}}',
    )
    assert docker_gpu_access(GPU, {}) == "host"
    assert docker_gpu_access(GPU, {"PARALLAX_GPU_ACCESS": "toolkit"}) == "toolkit"
    monkeypatch.setattr(
        "launcher.runtime.probe",
        lambda *a: "default" if "context" in a else '{"nvidia":{}}',
    )
    assert docker_gpu_access(GPU, {}) == "toolkit"
    monkeypatch.setenv("DOCKER_HOST", "ssh://example")
    assert docker_gpu_access(GPU, {}) == "toolkit"
    with pytest.raises(ValueError):
        docker_gpu_access(GPU, {"PARALLAX_GPU_ACCESS": "unsafe"})


def test_amd_device_groups(monkeypatch):
    from types import SimpleNamespace

    amd = Hardware("Linux", "x86_64", "AMD Instinct MI350 OAM", 294896, 28, 264)
    monkeypatch.setattr(Path, "glob", lambda *_: iter([Path("/dev/dri/renderD128")]))
    monkeypatch.setattr(Path, "exists", lambda _: True)
    monkeypatch.setattr(
        Path, "stat", lambda p: SimpleNamespace(st_gid=44 if p.name == "kfd" else 109)
    )
    shared = docker_environment(amd, {"PARALLAX_KFD_GID": "109"})
    assert shared["PARALLAX_GPU_ACCESS"] == "rocm"
    assert docker_environment(amd, {}) == {
        "PARALLAX_GPU_ACCESS": "rocm-kfd",
        "PARALLAX_KFD_GID": "44",
        "PARALLAX_RENDER_GID": "109",
    }
    assert (
        docker_environment(amd, {"PARALLAX_KFD_GID": "75"})["PARALLAX_KFD_GID"] == "75"
    )


def test_compose_gpu_paths_are_mutually_exclusive():
    def service(access):
        output = subprocess.check_output(
            ["docker", "compose", "-f", "compose.yaml", "config", "--format", "json"],
            cwd=Path(__file__).resolve().parents[1],
            env=os.environ
            | {
                "PARALLAX_GPU_ACCESS": access,
                "PARALLAX_RENDER_GID": "109",
                "PARALLAX_KFD_GID": "44",
                "ROCR_VISIBLE_DEVICES": "1",
            },
        )
        return json.loads(output)["services"]["parallax"]

    toolkit = service("toolkit")
    assert toolkit["gpus"] and not toolkit.get("devices")
    host = service("host")
    assert not host.get("gpus") and not host.get("privileged")
    assert {entry["source"] for entry in host["devices"]} == {
        "/dev/nvidia0",
        "/dev/nvidiactl",
        "/dev/nvidia-uvm",
        "/dev/nvidia-uvm-tools",
    }
    drivers = {
        v["target"]: v for v in host["volumes"] if v["target"].startswith("/usr/")
    }
    assert drivers["/usr/local/nvidia/lib64/libcuda.so.1"]["read_only"]
    assert drivers["/usr/bin/nvidia-smi"]["read_only"]
    assert all(
        v["read_only"] and not v.get("bind", {}).get("create_host_path")
        for v in drivers.values()
    )
    assert host["ports"][0]["host_ip"] == "127.0.0.1"
    amd = service("rocm")
    assert not amd.get("gpus") and not amd.get("privileged")
    assert amd["environment"]["ROCR_VISIBLE_DEVICES"] == "1"
    assert "ROCR_VISIBLE_DEVICES" not in toolkit["environment"]
    assert {e["source"] for e in amd["devices"]} == {"/dev/kfd", "/dev/dri"}
    assert amd["build"]["dockerfile"] == "docker/Dockerfile.rocm"
    assert amd["command"][-1] == "--serve-rocm"
    assert amd["build"]["context"] == toolkit["build"]["context"]
    assert amd["image"] != toolkit["image"]
    assert amd["group_add"] == ["109"]
    split = service("rocm-kfd")
    assert set(split["group_add"]) == {"109", "44"}
    assert split["devices"] == amd["devices"] and split["image"] == amd["image"]
    assert not any("nvidia" in v["target"] for v in amd["volumes"])


def test_update_rechecks_checkout_after_download(checkout, monkeypatch):
    root, _ = checkout
    before = git(root, "rev-parse", "HEAD")
    run = subprocess.run

    def edit_during_download(args, **kwargs):
        result = run(args, **kwargs)
        if args[:3] == ["git", "lfs", "fetch"]:
            (root / "pyproject.toml").write_text("local edit")
        return result

    monkeypatch.setattr(subprocess, "run", edit_during_download)
    with pytest.raises(ValueError, match="tracked changes"):
        updates.install(root, "2026.1.1.0")
    assert (root / "pyproject.toml").read_text() == "local edit"
    assert git(root, "rev-parse", "HEAD") == before


@pytest.mark.parametrize("policy", ["manual", "check", "install"])
def test_update_policy_is_per_checkout_and_runs_once(checkout, monkeypatch, policy):
    root, sha = checkout
    store = Store(root, root.parent / "prefs")
    other = Store(root.parent / "other", store.directory)
    assert store.load()["startup_updates"] == "manual"
    store.save({"startup_updates": policy}, {})
    assert other.load()["startup_updates"] == "manual"
    runtime = Runtime(store, GPU)
    monkeypatch.setattr("launcher.runtime.free_port", lambda port: True)
    with LauncherServer(runtime) as server:
        server.startup()
        if policy == "manual":
            assert server.worker is None
            return
        worker = server.worker
        worker.join(10)
        assert not worker.is_alive()
        assert server.api("load", {})["settings"]["startup_updates"] == policy
        server.startup()
        assert server.worker is worker
        status = server.api("status", {})
        if policy == "install":
            assert status["updated"], status["message"]
            assert git(root, "rev-parse", "HEAD") == sha
            assert "Reopen" in status["message"]
        else:
            assert git(root, "rev-parse", "HEAD") != sha
            assert status["available"] == "2026.1.1.0"
            assert "2026.1.1.0" in status["update_notice"]
        store.save({}, {})
        assert store.load()["startup_updates"] == "manual"


@pytest.mark.parametrize("failure", ["offline", "busy", "edited"])
def test_automatic_update_failure_keeps_checkout_and_launcher_usable(
    checkout, monkeypatch, failure
):
    root, _ = checkout
    before = git(root, "rev-parse", "HEAD")
    store = Store(root, root.parent / "prefs")
    store.save({"startup_updates": "install"}, {})
    runtime = Runtime(store, GPU)
    monkeypatch.setattr("launcher.runtime.free_port", lambda port: failure != "busy")
    if failure == "offline":

        def offline():
            raise ValueError("Offline")

        monkeypatch.setattr(updates, "latest", offline)
    if failure == "edited":
        (root / "pyproject.toml").write_text("local edit")
    with LauncherServer(runtime) as server:
        server.startup()
        server.worker.join(10)
        status = server.api("status", {})
        assert status["update_notice"] and not status["task"] and not status["updated"]
        assert server.api("preview", {"settings": {}})["profile"] == "nvidia-24gb"
        assert git(root, "rev-parse", "HEAD") == before


@pytest.mark.skipif(os.name != "posix", reason="checkout locks use flock")
def test_update_refuses_another_launcher_scorer_even_on_a_different_port(
    tmp_path, monkeypatch
):
    runtime = Runtime(Store(tmp_path, tmp_path / "prefs"), GPU)
    runtime.available = "2027.1.0.0"
    monkeypatch.setattr("launcher.runtime.free_port", lambda port: True)
    monkeypatch.setattr(updates, "install", lambda *_: "Installed")
    with (
        updates.checkout_lock(tmp_path),
        pytest.raises(ValueError, match="checkout is in use"),
    ):
        runtime.update()
    runtime.update()
    assert runtime.updated
