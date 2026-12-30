"""Offline Lambda Cloud lifecycle contracts. No real key, network or rental."""

import os
import shlex
import subprocess

import httpx
import pytest

from deploy.runpod import cloud_provider
from deploy.runpod import lambda_cloud as lc
from deploy.runpod.jarvis import remote_cmd


def hardware(name="gpu_1x_a10", **changes):
    return {
        "name": name,
        "architecture": "x86_64",
        "gpu_description": "A10 (24 GB PCIe)",
        "specs": {"gpus": 1, "storage_gib": 1400, "memory_gib": 200},
        "price_cents_per_hour": 75,
        **changes,
    }


def inventory(*rows):
    return {
        "data": {
            r["name"]: {
                "instance_type": r,
                "regions_with_capacity_available": [{"name": "us-west-1"}],
            }
            for r in rows
        }
    }


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(lc.cloud_accounts, "ROOT", tmp_path)

    def unexpected(*args, **kw):
        pytest.fail("Unexpected network request or subprocess")

    monkeypatch.setattr(lc.httpx, "request", unexpected)
    monkeypatch.setenv("LAMBDA_API_KEY", "test-only")
    monkeypatch.setattr(lc, "throttle", lambda path: None)


def test_credential_precedence(monkeypatch, tmp_path):
    monkeypatch.setattr(lc, "ROOT", tmp_path)
    monkeypatch.setattr(
        lc.subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected Keychain lookup")
    )
    monkeypatch.setattr(lc.sys, "platform", "darwin")
    private = tmp_path / ".env"
    private.write_text("LAMBDA_API_KEY=local-fixture\n")
    assert lc.token() == "test-only"
    monkeypatch.delenv("LAMBDA_API_KEY")
    assert lc.token() == "local-fixture"
    private.write_text("LAMBDA_API_KEY=\n")

    def lookup(command, **kwargs):
        assert command == [
            "/usr/bin/security",
            "find-generic-password",
            "-s",
            "org.parallax.frc-vision-scorer.lambda",
            "-a",
            "LAMBDA_API_KEY",
            "-w",
        ]
        assert kwargs["check"] and kwargs["timeout"] > 0
        assert kwargs["stdout"] == subprocess.PIPE
        assert kwargs["stderr"] == subprocess.DEVNULL
        return subprocess.CompletedProcess(command, 0, stdout=b"shared-fixture\n")

    monkeypatch.setattr(lc.subprocess, "run", lookup)
    assert lc.token() == "shared-fixture"
    private.unlink()
    assert lc.token() == "shared-fixture"
    assert not private.exists() and "LAMBDA_API_KEY" not in os.environ


@pytest.mark.parametrize(
    "failure",
    [
        FileNotFoundError(),
        subprocess.CalledProcessError(44, "security", output=b"private diagnostic"),
        subprocess.TimeoutExpired("security", 5, output=b"private diagnostic"),
    ],
)
def test_unavailable_keychain(monkeypatch, tmp_path, failure, capsys):
    monkeypatch.setattr(lc, "ROOT", tmp_path)
    monkeypatch.setattr(
        lc.subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected Keychain lookup")
    )
    monkeypatch.delenv("LAMBDA_API_KEY")
    monkeypatch.setattr(lc.sys, "platform", "linux")
    assert lc.token() == ""

    def unavailable(*args, **kwargs):
        raise failure

    monkeypatch.setattr(lc.sys, "platform", "darwin")
    monkeypatch.setattr(lc.subprocess, "run", unavailable)
    assert lc.rates() == []
    assert capsys.readouterr() == ("", "")


def test_transport_hides_errors(monkeypatch):
    def denied(method, url, headers, **kw):
        assert url == "https://cloud.lambda.com/api/v1/instance-types"
        assert (
            headers["Authorization"] == "Bearer test-only"
            and not kw["follow_redirects"]
        )
        return httpx.Response(401, text="private diagnostic")

    monkeypatch.setattr(lc.httpx, "request", denied)
    with pytest.raises(lc.Unavailable, match="401") as err:
        lc.rates()
    assert "private" not in str(err.value) and "test-only" not in str(err.value)


def test_inventory_filters_and_normalizes(monkeypatch):
    data = inventory(
        hardware(),
        hardware("arm", architecture="arm64"),
        hardware("small", gpu_description="T4 (16 GB)"),
        hardware("multi", specs={"gpus": 8}),
        hardware("empty"),
        hardware("unknown", gpu_description="RTX"),
        hardware("v100", gpu_description="V100 (32 GB)"),
        hardware("gpu_1x_rtx6000", gpu_description="RTX 6000 (24 GB)"),
    )
    data["data"]["empty"]["regions_with_capacity_available"] = []
    monkeypatch.setattr(lc, "request", lambda method, path: data)
    assert lc.rates() == [
        {
            "provider": "Lambda Cloud",
            "region": "us-west-1",
            "rate": 0.75,
            "currency": "USD",
            "vram": 24,
            "gpu": "A10",
            "sku": "gpu_1x_a10",
            "spot": False,
            "available": 1,
        }
    ]


@pytest.mark.parametrize(
    "outcome",
    ["success", "lost", "rate", "wrong-owner", "private-ip", "late", "late-key"],
)
def test_lifecycle_never_retries_launch_or_deletes_foreign_instances(
    tmp_path, monkeypatch, outcome
):
    name = "frc-0123456789abcdef"
    calls = []
    state = {"id": name}
    machine = "a" * 32
    kid = "b" * 32
    keys = []
    active = []
    issued = 0

    visible = outcome not in ("late", "late-key")

    def fake(method, path, body=None, params=None, *, before_send=None):
        nonlocal issued
        if before_send:
            before_send()
        calls.append((method, path))
        if (method, path) == ("GET", "/instance-types"):
            issued += 1
            return inventory(
                hardware(
                    price_cents_per_hour=100 if issued > 1 and outcome == "rate" else 75
                )
            )
        if (method, path) == ("POST", "/ssh-keys"):
            assert body["public_key"].startswith("ssh-ed25519 ")
            keys.append({"id": kid, **body})
            if outcome == "late-key":
                raise lc.Unavailable("key timeout")
            return {"data": keys[0]}
        if (method, path) == ("POST", lc.LAUNCH):
            assert body == {
                "name": name,
                "region_name": "us-west-1",
                "instance_type_name": "gpu_1x_a10",
                "ssh_key_names": [name],
            }
            active.append(
                {
                    "id": machine,
                    "name": name,
                    "ssh_key_names": [name],
                    "status": "active",
                    "region": {"name": "us-west-1"},
                    "instance_type": hardware(),
                    "ip": "127.0.0.1" if outcome == "private-ip" else "8.8.8.8",
                }
            )
            if outcome in ("lost", "late"):
                raise lc.Unavailable("timeout")
            return {"data": {"instance_ids": [machine]}}
        if path == "/instances/" + machine:
            return {"data": active[0]}
        if path == "/instances":
            if "page_token" not in params:
                return {
                    "data": [{"name": "someone-else", "id": "c" * 32}],
                    "page_token": "page-two",
                }
            return {"data": list(active) if visible else []}
        if path == lc.TERMINATE:
            assert body == {"instance_ids": [machine]}
            active.clear()
            return {}
        if method == "GET" and path == "/ssh-keys":
            return {"data": list(keys) if visible else []}
        if method == "DELETE" and path == "/ssh-keys/" + kid:
            keys.clear()
            return None
        pytest.fail("Unexpected Lambda API call")

    monkeypatch.setattr(lc, "request", fake)
    monkeypatch.setattr(lc.time, "sleep", lambda _: None)
    state["offer"] = cloud_provider.quote(lc.rates()[0])
    provider = cloud_provider.Lambda(state, tmp_path)
    monkeypatch.setattr(provider, "connect", lambda host: ["ssh", host])
    if outcome in ("success", "wrong-owner"):
        ssh = provider.create(state.update)
        assert ssh == ["ssh", "ubuntu@8.8.8.8"]
        command = "echo 'hello' && true"
        assert shlex.split(remote_cmd(ssh, command)[-1]) == [
            "sudo",
            "-n",
            "-H",
            "bash",
            "-c",
            command,
        ]
        assert remote_cmd(["ssh", "root@8.8.8.8"], command)[-1] == command
    else:
        with pytest.raises((lc.Unavailable, ValueError)):
            provider.create(state.update)
    if outcome == "wrong-owner":
        active[0]["ssh_key_names"] = ["foreign"]
        with pytest.raises(ValueError, match="ownership"):
            provider.release(state, state.update)
        assert ("POST", lc.TERMINATE) not in calls
        assert "released" not in state
        return
    if not visible:
        for _ in range(2):
            with pytest.raises(RuntimeError, match="still unknown"):
                provider.release(state, state.update)
            assert state["key_pending"] and keys and provider.key.exists()
            assert "released" not in state
        visible = True
        if outcome == "late":
            original = keys[0]["public_key"]
            keys[0]["public_key"] = "ssh-ed25519 foreign"
            with pytest.raises(ValueError, match="ownership mismatch"):
                provider.release(state, state.update)
            assert "machine" not in state and ("POST", lc.TERMINATE) not in calls
            keys[0]["public_key"] = original
    provider.release(state, state.update)
    assert not active and not keys and not provider.key.exists()
    n = 0 if outcome in ("rate", "late-key") else 1
    assert calls.count(("POST", lc.LAUNCH)) == calls.count(("POST", lc.TERMINATE)) == n
    assert bool(state.get("released")) == bool(n)


def test_last_approval_check_follows_throttle(monkeypatch):
    order = []
    monkeypatch.setattr(lc, "throttle", lambda path: order.append(path))

    def expired():
        order.append("expired")
        raise TimeoutError()

    with pytest.raises(TimeoutError):
        lc.request("POST", lc.LAUNCH, {}, before_send=expired)
    assert order == [lc.LAUNCH, "expired"]


@pytest.mark.parametrize("resource", ["instance", "key"])
def test_empty_inventory_is_not_release_proof(tmp_path, monkeypatch, resource):
    from types import SimpleNamespace

    monkeypatch.setattr(
        lc, "time", SimpleNamespace(time=lambda: 100, sleep=lambda _: None)
    )
    machine = "a" * 32
    key_id = "b" * 32
    key = tmp_path / "identity"
    key.touch()
    key.with_suffix(".pub").write_text("ssh-ed25519 fixture")
    job = {
        "id": "frc-0123456789abcdef",
        "lambda_key": key_id,
        "key_pending": True,
    }
    if resource == "instance":
        job.update(machine=machine, rental_start=1)

    def empty(method, path, **kwargs):
        assert method == "GET" and path in ("/instances", "/ssh-keys")
        return {"data": []}

    monkeypatch.setattr(lc, "request", empty)
    with pytest.raises(RuntimeError, match="still unknown"):
        lc.release(job, key, job.update)
    assert "released" not in job and job["key_pending"] and key.exists()
    # Simulate a previous verified termination and deletion, interrupted
    # before a follow-up inventory check could confirm absence.
    job.update(lambda_stopping=machine, lambda_deleted=key_id)
    lc.release(job, key, job.update)
    assert not job["key_pending"] and not key.exists()
    if resource == "instance":
        assert job["released"] == 100
