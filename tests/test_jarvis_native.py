"""No GPU or real account access. Simulate the provider and disconnected scorer."""

import json
import subprocess
import sys
import time
from unittest.mock import Mock

import pytest

from deploy.runpod import cloud_provider, jarvis_guard
from deploy.runpod import jarvis_native as native

NAME = "frc-0123456789abcdef"


@pytest.fixture
def provider(tmp_path, monkeypatch):
    fake = Mock()
    fake.uid = "account"
    fake.rows = []
    fake.keys = []

    def call(*args):
        if args == ("status",):
            return {"user": {"user_id": fake.uid}}
        if args == ("list",):
            if fake.offline is True:
                raise subprocess.TimeoutExpired("jl", 1)
            return list(fake.rows)
        if args == ("ssh-key", "list"):
            return list(fake.keys)
        if args == ("destroy", 123, "--yes"):
            fake.rows = [m for m in fake.rows if m["machine_id"] != 123]
            return {}
        if args == ("ssh-key", "remove", "mine", "--yes"):
            fake.keys = [k for k in fake.keys if k["key_id"] != "mine"]
            return {}
        if args[:2] == ("ssh-key", "add"):
            return {}
        if args[0] == "create":
            raise TimeoutError("lost response")
        raise AssertionError(args)

    fake.side_effect = call
    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setattr(native, "jl", fake)
    monkeypatch.setattr(cloud_provider, "jl", fake)
    monkeypatch.setattr(native, "CONFIRMATION", tmp_path / "confirmation.json")
    monkeypatch.setenv("PARALLAX_JARVIS_GUARD_ARN", "invalid")
    native.confirm()
    return fake


@pytest.fixture
def orphan(provider, tmp_path):
    directory = tmp_path / NAME
    directory.mkdir()
    (directory / "worker.lock").touch()
    (directory / "identity").touch()
    (directory / "identity.pub").write_text("ssh-ed25519 fixture")
    provider.keys = [
        {"key_id": "mine", "key_name": NAME, "ssh_key": "ssh-ed25519 fixture"},
        {"key_id": "another", "key_name": "unrelated"},
    ]
    provider.rows = [
        {
            "machine_id": 123,
            "name": NAME,
            "status": "Paused",
            "gpu_type": "L4",
            "is_spot": False,
        },
        {"machine_id": 567, "name": "frc-aaaaaaaaaaaaaaaa", "status": "Paused"},
    ]
    job = {
        "id": NAME,
        "stage": "Cleanup required",
        "native_account": native.account(),
        "key_pending": True,
        "machine": 123,
        "rental_start": 1,
        "deadline": 3601,
        "offer": {"provider": "Jarvis Labs", "gpu": "L4", "spot": False},
    }
    path = directory / "job.json"
    path.write_text(json.dumps(job))
    return path


def test_native_before_create_without_aws_or_ssh(provider, tmp_path, monkeypatch):
    assert jarvis_guard.guard_host() == "native"
    job = {
        "id": NAME,
        "stage": "Queued",
        "deadline": time.time() + 3600,
        "offer": {"gpu": "L4", "region": "IN2", "spot": False},
    }
    worker = cloud_provider.Jarvis(job, tmp_path)
    monkeypatch.setattr(worker, "generate_key", lambda update: None)
    monkeypatch.setattr(worker, "rates", lambda: [job["offer"]])
    with pytest.raises(TimeoutError):
        worker.create(job.update)
    assert job["native_account"] == native.account() and job["autopause_minutes"] == 60
    assert sum(c.args[0] == "create" for c in provider.call_args_list) == 1
    with pytest.raises(ValueError):
        jarvis_guard.arm("native", NAME, time.time() + 5400)
    provider.uid = "different"
    with pytest.raises(RuntimeError):
        jarvis_guard.arm("native", NAME, time.time() + 3600)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX cloud worker lock")
@pytest.mark.parametrize("status", ["Running", "Paused"])
def test_disconnect_then_reconnect(status, provider, orphan, tmp_path):
    provider.rows[0].update(status=status, cost=0.49)
    job = json.loads(orphan.read_text())
    job["stage"] = "Processing"
    orphan.write_text(json.dumps(job))
    import fcntl

    with (orphan.parent / "worker.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        native.reconcile(tmp_path)
        assert provider.rows[0]["name"] == NAME
    provider.offline = True
    native.reconcile(tmp_path)
    assert len(provider.rows) == 2
    provider.offline = False
    native.reconcile(tmp_path)
    result = json.loads(orphan.read_text())
    assert (
        result["released"] and result["cleanup_failed"] and result["stage"] == "Failed"
    )
    if status == "Running":
        assert result["session_cost"] == 0.49
    assert sum(c.args[0] == "destroy" for c in provider.call_args_list) == 1
    assert not result["key_pending"] and not list(orphan.parent.glob("identity*"))
    assert [r["machine_id"] for r in provider.rows] == [567]
    assert [k["key_id"] for k in provider.keys] == ["another"]
    provider.reset_mock()
    native.reconcile(tmp_path)
    provider.assert_not_called()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX cloud worker lock")
@pytest.mark.parametrize(
    "case",
    [
        "transition",
        "missing-lock",
        "early-cleanup",
        "spot",
        "missing-spot",
        "invalid-deadline",
        "name",
        "gpu",
        "id",
        "account",
        "ambiguous",
        "unknown",
        "unmarked",
        "unexpired",
        "wrong-key",
    ],
)
def test_skip_unsafe_recovery(case, provider, orphan, tmp_path):
    job = json.loads(orphan.read_text())
    row = provider.rows[0]
    row["status"] = "Running"
    if case == "transition":
        row["status"] = "Provisioning"
    if case == "missing-lock":
        (orphan.parent / "worker.lock").unlink()
    if case == "early-cleanup":
        job["deadline"] = time.time() + 600
    if case == "invalid-deadline":
        job["deadline"] = 0
    if case == "missing-spot":
        row["is_spot"] = None
    if case == "spot":
        row["is_spot"] = True
    if case == "name":
        row["name"] = "renamed"
    if case == "gpu":
        row["gpu_type"] = "A100"
    if case == "id":
        row["machine_id"] = 888
    if case == "account":
        provider.uid = "another"
    if case == "ambiguous":
        provider.rows.append(row.copy())
    if case == "unknown":
        job["offer"]["provider"] = "Lambda Cloud"
    if case == "unmarked":
        job.pop("native_account")
    if case == "unexpired":
        job.update(stage="Working", deadline=time.time() + 60)
    if case == "wrong-key":
        job.pop("machine")
        provider.keys[0]["ssh_key"] = "ssh-ed25519 different"
    orphan.write_text(json.dumps(job))
    native.reconcile(tmp_path)
    assert all(
        c.args[0] in ("list", "status") or c.args == ("ssh-key", "list")
        for c in provider.call_args_list
    )
    assert not json.loads(orphan.read_text()).get("released")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX cloud worker lock")
@pytest.mark.parametrize("status", ["Running", "Paused"])
def test_lost_create_requires_matching_public_key(status, provider, orphan, tmp_path):
    provider.rows[0]["status"] = status
    job = json.loads(orphan.read_text())
    job.pop("machine")
    orphan.write_text(json.dumps(job))
    native.reconcile(tmp_path)
    assert json.loads(orphan.read_text())["machine"] == 123
    assert len(provider.rows) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX cloud worker lock")
def test_worker_process_must_exit_before_recovery(provider, orphan, tmp_path):
    provider.rows[0]["status"] = "Running"
    script = """
import fcntl, sys
with open(sys.argv[1], "a") as handle:
    fcntl.flock(handle, fcntl.LOCK_EX)
    print("locked", flush=True)
    sys.stdin.read()
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, str(orphan.parent / "worker.lock")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as worker:
        assert worker.stdout.readline().strip() == "locked"
        provider.reset_mock()
        native.reconcile(tmp_path)
        provider.assert_not_called()
        assert worker.poll() is None
        worker.communicate(timeout=5)
    assert worker.returncode == 0
    native.reconcile(tmp_path)
    native.reconcile(tmp_path)
    assert sum(c.args == ("destroy", 123, "--yes") for c in provider.call_args_list) == 1


def test_recovery_outside_monitor_cannot_destroy_running_job(provider, orphan):
    job = json.loads(orphan.read_text())
    provider.rows[0]["status"] = "Running"
    worker = cloud_provider.Jarvis(job, orphan.parent)
    with pytest.raises(RuntimeError):
        worker.release(job, job.update)
    assert len(provider.rows) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX cloud worker lock")
def test_worker_exit_before_deadline_recheck(provider, orphan, tmp_path, monkeypatch):
    import fcntl

    provider.rows[0]["status"] = "Running"
    flock = fcntl.flock

    def acquire(fd, flags):
        # The worker saved a later deadline before releasing the lock.
        job = json.loads(orphan.read_text())
        job.update(stage="Working", deadline=time.time() + 60)
        orphan.write_text(json.dumps(job))
        flock(fd, flags)

    monkeypatch.setattr(fcntl, "flock", acquire)
    provider.reset_mock()
    native.reconcile(tmp_path)
    provider.assert_not_called()


def test_immediate_release_of_running_job(provider, orphan):
    job = json.loads(orphan.read_text())
    job["stage"] = "Queued"
    worker = cloud_provider.Jarvis(job, orphan.parent)
    provider.rows[0].update(status="Running", cost=0.10)
    worker.release(job, job.update)
    assert job["released"] and job["session_cost"] == 0.10
    assert not job["key_pending"] and len(provider.rows) == 1


def test_monitor_retries_after_reconnect(monkeypatch):
    import asyncio

    attempts = []

    def check():
        attempts.append("scan")
        if len(attempts) == 1:
            raise OSError("offline")

    async def delay(seconds):
        assert seconds == 60
        if len(attempts) == 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(native, "reconcile", check)
    monkeypatch.setattr(asyncio, "sleep", delay)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(native.monitor())
    assert len(attempts) == 2


def test_reject_long_job_before_upload(provider, tmp_path):
    job = {"id": NAME, "stage": "Queued", "deadline": time.time() + 5400, "offer": {}}
    provider.reset_mock()
    with pytest.raises(ValueError, match="longer jobs"):
        cloud_provider.Jarvis(job, tmp_path).create(job.update)
    provider.assert_not_called()
    assert not (tmp_path / "identity").exists()
