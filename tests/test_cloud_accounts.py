"""Local-only Studio account management and simulated marketplace rentals."""

import json
import subprocess
import time
from datetime import datetime
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from deploy.runpod import cloud_accounts as keys
from deploy.runpod import cloud_run as runs
from deploy.runpod import jarvis, lambda_cloud, marketplace
from deploy.runpod.cloud_provider import quote
from web import cloud

API = "/api/cloud/accounts"
SECRET = "fake-private-credential"
JOB = "frc-0123456789abcdef"


@pytest.fixture(autouse=True)
def private(tmp_path, monkeypatch):
    for _, names in keys.PROVIDERS.values():
        for name in names:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(keys, "ROOT", tmp_path)
    monkeypatch.setattr(runs, "BASE", tmp_path / ".parallax-dev/cloud")
    monkeypatch.setattr(lambda_cloud, "ROOT", tmp_path)
    monkeypatch.setattr(lambda_cloud, "keychain_token", lambda: "")
    monkeypatch.setattr(cloud.shutil, "which", lambda _: None)
    monkeypatch.setattr(cloud.watch, "timeouts", lambda _: {"guard": "unconfigured"})
    monkeypatch.setattr(
        httpx, "request", lambda *a, **kw: pytest.fail("Network access")
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("Real CLI"))


@pytest.fixture
def api():
    app = FastAPI()
    app.include_router(cloud.router)
    return TestClient(
        app,
        base_url="http://localhost:8004",
        client=("127.0.0.1", 12345),
        headers={"origin": "http://localhost:8004"},
    )


@pytest.mark.parametrize("slug", keys.PROVIDERS)
def test_save_replace_remove_and_fallback(api, slug, tmp_path, monkeypatch):
    _, names = keys.PROVIDERS[slug]
    (tmp_path / ".env").write_text(f"{names[0]}=fixture-file\n")
    assert keys.resolve(slug) == ("fixture-file", "Project .env")
    monkeypatch.setenv(names[0], "fixture-env")
    assert keys.resolve(slug)[0] == "fixture-env"
    for value in (SECRET, SECRET + "-new"):
        response = api.post(f"{API}/{slug}", json={"action": "save", "key": value})
        assert response.json() == {"ok": True}
        assert keys.resolve(slug) == (value, "Saved in Studio")
        if slug == "lambda":
            assert lambda_cloud.token() == value
        file = keys.keyfile(slug)
        assert file.stat().st_mode & 0o777 == 0o600
        assert file.parent.stat().st_mode & 0o777 == 0o700
        summary = api.get(API)
        assert SECRET not in summary.text and "fixture-" not in summary.text
        assert summary.headers["cache-control"] == "no-store"
        assert [r["slug"] for r in summary.json()["accounts"] if r["saved"]] == [slug]
    assert api.post(f"{API}/{slug}", json={"action": "remove"}).is_success
    assert not file.exists()
    assert keys.resolve(slug)[0] == "fixture-env"


def test_local_only_validation_and_no_echo(api, tmp_path):
    url = API + "/lambda"
    data = {"action": "save", "key": SECRET}
    for headers in (
        {"origin": "https://elsewhere.invalid"},
        {"sec-fetch-site": "cross-site"},
        {"host": "other.invalid"},
        {"content-type": "text/plain"},
    ):
        assert api.post(url, json=data, headers=headers).status_code == 403
    for value in ("", None, 5, SECRET + "\nsecond", SECRET * 4096, [SECRET]):
        r = api.post(url, json=data | {"key": value})
        assert r.status_code == 400 and SECRET not in r.text
    r = api.post(
        url, content='{"key":"' + SECRET, headers={"content-type": "application/json"}
    )
    assert r.status_code == 400 and SECRET not in r.text
    assert api.post(API + "/bogus", json=data).status_code == 404
    assert not keys.keyfile("lambda").exists()
    keys.keyfile("lambda").parent.mkdir(parents=True)
    keys.keyfile("lambda").symlink_to(tmp_path / "file")
    assert api.post(url, json=data).status_code == 503
    assert not (tmp_path / "file").exists()


@pytest.mark.parametrize("stage", ["Waiting", "Queued", "Cleanup required", "watch"])
def test_accounts_locked_during_rentals(api, stage):
    keys.store("vast", SECRET)
    offer = {"provider": "Vast.ai"}
    directory = runs.BASE / JOB
    directory.mkdir(parents=True)
    if stage == "watch":
        cloud.watch.write(
            {"enabled": True, "offer": offer, "expires": time.time() + 3600}
        )
    else:
        runs.save({"id": JOB, "created": 1, "offer": offer, "stage": stage})
    for action in ("save", "remove"):
        assert (
            api.post(API + "/vast", json={"action": action, "key": "other"}).status_code
            == 409
        )
    assert keys.resolve("vast")[0] == SECRET
    assert api.post(API + "/runpod", json={"action": "save", "key": "other"}).is_success


def test_explicit_read_only_access_checks(api, monkeypatch):
    for slug in keys.PROVIDERS:
        keys.store(slug, SECRET)

    def cli(args, **kw):
        assert args == ["jl", "status", "--json"] and kw["env"]["JL_API_KEY"] == SECRET
        return SimpleNamespace(stdout='{"user":{"user_id":"private-id"}}')

    def get(method, url, **opts):
        assert method == "GET" and not opts["follow_redirects"]
        assert opts["headers"]["Authorization"] == "Bearer " + SECRET
        if url == "https://console.vast.ai/api/v1/instances/":
            return httpx.Response(200, json={"instances": [], "next_token": None})
        if url.endswith("/pods"):
            return httpx.Response(
                200,
                json={
                    "pods": [],
                    "pagination": {"hasNextPage": False, "nextCursor": None},
                },
            )
        assert url.endswith("/instance-types")
        return httpx.Response(200, json={"data": {}})

    monkeypatch.setattr(jarvis.subprocess, "run", cli)
    monkeypatch.setattr(httpx, "request", get)
    for slug in keys.PROVIDERS:
        assert api.post(f"{API}/{slug}", json={"action": "check"}).json() == {
            "ok": True
        }
    monkeypatch.setattr(
        httpx, "request", lambda *a, **kw: httpx.Response(403, text=SECRET)
    )
    response = api.post(API + "/vast", json={"action": "check"})
    assert response.status_code == 503 and SECRET not in response.text
    assert "permissions" in response.json()["detail"]


def test_vast_redirect_is_not_followed_or_reported_as_capacity(api, monkeypatch):
    keys.store("vast", SECRET)
    calls = []

    def redirect(method, url, **opts):
        calls.append((method, url))
        assert opts["follow_redirects"] is False
        return httpx.Response(
            301, headers={"Location": "https://example.invalid/" + SECRET}
        )

    monkeypatch.setattr(httpx, "request", redirect)
    response = api.post(API + "/vast", json={"action": "check"})
    assert calls == [("GET", "https://console.vast.ai/api/v1/instances/")]
    assert response.status_code == 503 and SECRET not in response.text
    assert "redirected" in response.text and "capacity" not in response.text


@pytest.fixture(params=["vast", "runpod"])
def rental(request, monkeypatch):
    slug = request.param
    keys.store(slug, SECRET)
    state = SimpleNamespace(
        slug=slug,
        price=0.44,
        creates=[],
        deletes=[],
        visible=False,
        timeout=False,
        fail_delete=False,
        after_price=None,
        pod_details={},
        name=JOB,
        ip="8.8.8.8",
        machine=123 if slug == "vast" else "pod-123",
    )
    gpu = "NVIDIA GeForce RTX 4090"

    def provider(method, url, *, json, params, headers, **kw):
        assert headers["Authorization"] == "Bearer " + SECRET
        assert SECRET not in str(json) + str(params) + url
        assert url.startswith(marketplace.API[slug])
        path = url.removeprefix(marketplace.API[slug])

        def ok(**body):
            return httpx.Response(200, json=body)

        if path == "/v0/bundles/":
            assert method == "POST" and json["verified"] == {"eq": True}
            row = {
                "id": 456,
                "machine_id": 345,
                "gpu_name": "RTX 4090",
                "num_gpus": 1,
                "verification": "verified",
                "rentable": True,
                "rented": False,
                "gpu_ram": 24564,
                "direct_port_count": 1,
                "compute_cap": 890,
                "cpu_arch": "amd64",
                "dph_total": state.price,
                "geolocation": "US",
                "inet_down_cost": 0.001,
                "inet_up_cost": 0.003,
            }
            return ok(
                offers=[
                    row,
                    row | {"verification": "unverified"},
                    row | {"num_gpus": 2},
                ]
            )
        if path == "/catalog/gpus":
            assert method == "GET" and params["cloud"] == "SECURE"
            return ok(
                gpus=[
                    {
                        "id": gpu,
                        "name": "RTX 4090",
                        "manufacturer": "NVIDIA",
                        "memory": 24,
                        "secure": True,
                        "price": {"secure": state.price},
                        "dataCenters": [
                            {"id": "US-KS-2", "availability": "HIGH"},
                            {"id": "DE", "availability": "NONE"},
                        ],
                    }
                ]
            )
        if method == "GET":
            # Target lives on page two. Keep unrelated rentals out of cleanup.
            if slug == "vast":
                assert path == "/v1/instances/"
                if not params:
                    return ok(
                        instances=[{"label": "other", "id": 42}], next_token="next"
                    )
                assert params == {"after_token": "next"}
                row = {
                    "id": state.machine,
                    "label": state.name,
                    "machine_id": 345,
                    "num_gpus": 1,
                    "gpu_name": "RTX 4090",
                    "actual_status": "running",
                    "public_ipaddr": state.ip,
                    "ports": {"22/tcp": [{"HostPort": "16000"}]},
                    "dph_total": state.after_price or state.price,
                }
                return ok(instances=[row] if state.visible else [], next_token=None)
            if path == "/pods" and not params:
                return ok(
                    pods=[{"name": "other", "id": "abc"}],
                    pagination={"hasNextPage": True, "nextCursor": "next"},
                )
            row = {
                "id": state.machine,
                "name": state.name,
                "status": "RUNNING",
                "gpu": {"id": gpu, "count": 1},
                "cloud": "SECURE",
                "dataCenterId": "US-KS-2",
                "cost": state.after_price or state.price,
                "ssh": {"direct": None, "proxy": None},
                "runtime": None,
            }
            if path == "/pods/pod-123":
                assert state.visible and not params
                return ok(
                    **(
                        row
                        | {"ssh": {"direct": {"host": state.ip, "port": 16000}}}
                        | state.pod_details
                    )
                )
            assert path == "/pods" and params == {"cursor": "next"}
            return ok(
                pods=[row] if state.visible else [],
                pagination={"hasNextPage": False, "nextCursor": None},
            )
        if method == "DELETE":
            assert path == ("/v0/instances/123/" if slug == "vast" else "/pods/pod-123")
            state.deletes.append(path)
            if not state.fail_delete:
                state.visible = False
            return httpx.Response(204)
        if path == "/v0/instances/123/ssh/":
            assert json == {"ssh_key": "ssh-ed25519 fixture"}
            return ok(success=True)
        assert state.job.get("rental_start")
        state.creates.append(path)
        if slug == "vast":
            assert path == "/v0/asks/456/" and method == "PUT" and json["label"] == JOB
        else:
            assert method == "POST" and path == "/pods" and json["gpu"]["id"] == gpu
            assert (
                json["env"] == {"PUBLIC_KEY": "ssh-ed25519 fixture"}
                and "mounts" not in json
            )
            assert (
                int(state.job["deadline"])
                == datetime.fromisoformat(json["stopAt"]).timestamp()
            )
        state.visible = True
        if state.timeout:
            raise httpx.ReadTimeout(SECRET)
        return ok(id=state.machine, success=True, new_contract=state.machine)

    monkeypatch.setattr(httpx, "request", provider)
    monkeypatch.setattr(marketplace.time, "sleep", lambda *_: None)
    name = keys.PROVIDERS[slug][0]
    [offer] = cloud.offers(name)
    assert offer["available"] == 1
    state.job = {"id": JOB, "offer": quote(offer), "deadline": time.time() + 3600}
    folder = runs.BASE / JOB
    folder.mkdir(parents=True)
    state.worker = runs.PROVIDERS[name](state.job, folder)

    def generate(update):
        state.worker.key.write_text("local private fixture")
        state.worker.key.with_suffix(".pub").write_text("ssh-ed25519 fixture")
        update(key_pending=True)

    monkeypatch.setattr(state.worker, "generate_key", generate)
    monkeypatch.setattr(state.worker, "connect", lambda ip, port: (ip, port))
    state.release = lambda: state.worker.release(state.job, state.job.update)
    return state


def test_marketplace_lifecycle(rental):
    r = rental
    assert r.worker.create(r.job.update) == ("root@8.8.8.8", 16000)
    assert r.job["machine"] == r.machine and SECRET not in json.dumps(r.job)
    r.release()
    r.release()
    assert len(r.creates) == len(r.deletes) == 1
    assert r.job["released"] and not r.job["key_pending"] and not r.worker.key.exists()


def test_marketplace_closed_ssh_releases_once(rental, monkeypatch):
    r = rental
    attempts = []

    def closed(cmd, **kwargs):
        assert cmd[0] == "ssh" and cmd[-1] == "true"
        attempts.append(cmd)
        return subprocess.CompletedProcess(cmd, 255)

    monkeypatch.delattr(r.worker, "connect")
    monkeypatch.setattr(subprocess, "run", closed)
    with pytest.raises(RuntimeError, match="SSH not ready"):
        r.worker.create(r.job.update)
    assert len(attempts) == 20 and r.job["stage"] == "Connecting over SSH"
    r.release()
    r.release()
    assert len(r.creates) == len(r.deletes) == 1
    assert r.job["released"] and not r.worker.key.exists()


@pytest.mark.parametrize("rental", ["runpod"], indirect=True)
@pytest.mark.parametrize(
    "change", [{"id": "unrelated"}, {"name": "another-run"}, {"cost": 1.0}]
)
def test_runpod_checks_identity_and_rate_on_detail_response(rental, change):
    rental.pod_details = change
    with pytest.raises(RuntimeError, match="different rental|rate changed"):
        rental.worker.create(rental.job.update)
    rental.release()
    assert rental.deletes == ["/pods/pod-123"]


def test_reprice_before_or_after_launch(rental):
    r = rental
    r.price = 0.51
    with pytest.raises(ValueError, match="expired"):
        r.worker.create(r.job.update)
    r.release()
    assert not r.creates and not r.deletes
    r.price = 0.44
    r.after_price = 0.52
    with pytest.raises(RuntimeError, match="rate changed"):
        r.worker.create(r.job.update)
    r.release()
    assert len(r.creates) == len(r.deletes) == 1


def test_lost_create_no_retry_or_blind_delete(rental):
    r = rental
    r.timeout = True
    with pytest.raises(marketplace.Unavailable) as err:
        r.worker.create(r.job.update)
    assert SECRET not in str(err.value)
    r.visible = False
    with pytest.raises(RuntimeError, match="unknown"):
        r.release()
    assert not r.deletes and not r.job.get("released")
    r.visible = True
    r.release()
    assert r.job["released"] and len(r.creates) == len(r.deletes) == 1


def test_wrong_owner_private_ssh_and_unconfirmed_release(rental):
    r = rental
    r.ip = "127.0.0.1"
    with pytest.raises(ValueError, match="direct SSH"):
        r.worker.create(r.job.update)
    r.name = "different-job"
    with pytest.raises(RuntimeError, match="identity"):
        r.release()
    assert not r.deletes
    r.name = JOB
    r.fail_delete = True
    with pytest.raises(RuntimeError, match="release pending"):
        r.release()
    assert not r.job.get("released")
    r.fail_delete = False
    r.release()
    assert r.job["released"] and len(r.creates) == 1


def test_missing_key_does_not_contact_provider(api):
    for name in ("Vast.ai", "RunPod"):
        response = api.get("/api/cloud/offers", params={"provider": name})
        assert response.status_code == 503 and "GPU accounts" in response.text


def test_cancel_before_create_cannot_rent(rental):
    r = rental

    def cancel(**fields):
        if "rental_start" in fields:
            raise runs.Stopped()
        r.job.update(fields)

    with pytest.raises(runs.Stopped):
        r.worker.create(cancel)
    r.release()
    assert not r.creates and not r.deletes and not r.job["key_pending"]


def test_ambiguous_cleanup_retains_key(rental, monkeypatch):
    r = rental
    r.worker.create(r.job.update)
    rows = marketplace.instances(r.slug)
    monkeypatch.setattr(marketplace, "instances", lambda _: [*rows, rows[-1]])
    with pytest.raises(RuntimeError, match="ambiguous"):
        r.release()
    assert not r.deletes and r.worker.key.exists() and not r.job.get("released")


def test_marketplace_reselects_before_one_paid_request(rental):
    r = rental
    live = r.job["offer"]
    r.worker.approval = r.job["approval"] = dict(live, region="US West", flexible=True)
    r.worker.offer = r.job["offer"] = dict(live, region="US-CA-1")
    r.price = 0.4
    r.worker.create(r.job.update)
    assert r.job["offer"] == dict(live, rate=0.4)
    r.release()
    assert len(r.creates) == len(r.deletes) == 1


def test_marketplace_rejects_fallback_over_ceiling(rental):
    r = rental
    r.worker.approval = dict(r.job["offer"], region="US West", flexible=True)
    r.price = 0.51
    with pytest.raises(ValueError, match="expired"):
        r.worker.create(r.job.update)
    r.release()
    assert not r.creates and not r.deletes
