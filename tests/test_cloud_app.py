"""Offline app + event feed + queue + detached worker + transactional replay import.

Use the scorer environment. All job, database, model and provider boundaries are
isolated before entering the real application lifespan.
"""

import asyncio
import json
import sqlite3
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from deploy.runpod import cloud_provider, jarvis, jarvis_native, lambda_cloud
from deploy.runpod import cloud_run as runs
from launcher import dev
from web import cloud, database
from web.field.ground_truth import video_fingerprint

ROOT = Path(__file__).resolve().parents[1]
EVENT = "2026cur"
JARVIS = {
    "provider": "Jarvis Labs",
    "gpu": "L4",
    "region": "IN2",
    "rate": 0.44,
    "vram": 24,
    "spot": False,
    "currency": "USD",
}
LAMBDA = {
    "provider": "Lambda Cloud",
    "gpu": "A10",
    "region": "test",
    "rate": 0.75,
    "vram": 24,
    "spot": False,
    "currency": "USD",
    "sku": "gpu_1x_a10",
}


VAST = JARVIS | {
    "provider": "Vast.ai",
    "gpu": "RTX 4090",
    "region": "US",
    "download_per_gb": 0.001,
    "upload_per_gb": 0.002,
}
RUNPOD = JARVIS | {
    "provider": "RunPod",
    "gpu": "RTX 4090",
    "region": "US-KS-2",
    "sku": "NVIDIA GeForce RTX 4090",
}


def row(n, *, video=True, score=0, level="qm"):
    return {
        "key": f"{EVENT}_{level}{n}" + ("m1" if level != "qm" else ""),
        "comp_level": level,
        "match_number": n if level == "qm" else 1,
        "set_number": 1 if level == "qm" else n,
        "actual_time": n,
        "videos": [{"type": "youtube", "key": "abcdefghijk"}] if video else [],
        "alliances": {
            "red": {"team_keys": ["frc1", "frc2", "frc3"], "score": score},
            "blue": {"team_keys": ["frc4", "frc5", "frc6"], "score": 1},
        },
    }


def archive(root, job, labels):
    """Match the stable files returned by jarvis.pull, including a remote DB."""
    match, name = job["match"], job["id"]
    rid = str(uuid.uuid4())
    remote = root / "pod" / name
    replay = remote / "web/replays" / rid
    replay.mkdir(parents=True)
    summary = {
        "window_labels": labels,
        "tracking_backend_used": "sam3",
        "timings": {"sam3_tracking": 1},
    }
    (replay / "meta.json").write_text(json.dumps({"summary": summary}))
    (replay / "hud.mp4").write_bytes(b"test")
    clip = root / "data/videos" / (match + ".mp4")
    clip.parent.mkdir(exist_ok=True, parents=True)
    clip.write_bytes(b"local recording")
    run = remote / ".parallax-dev/runs" / name
    run.mkdir(parents=True)
    (run / "input.json").write_text(
        json.dumps(
            {
                "match": match,
                "fingerprint": video_fingerprint(clip),
                "settings": {"tracking_backend": "sam3", "window_labels": True},
            }
        )
    )
    (run / "job.json").write_text(
        json.dumps(
            {
                "status": "done",
                "job_id": rid,
                "match_key": match,
                "replay": {"status": "complete", "match_key": match},
                "wall_final_s": 15,
            }
        )
    )
    with sqlite3.connect(remote / "frc_scorer.db") as db:
        db.execute(
            "CREATE TABLE replays(id TEXT PRIMARY KEY, match_key TEXT, status TEXT, render_status TEXT, source_video_path TEXT, meta_path TEXT)"
        )
        db.execute(
            "INSERT INTO replays VALUES(?,?, 'complete', NULL, '/home/remote.mp4','/home/meta.json')",
            (rid, match),
        )
    folder = root / ".parallax-dev/jarvis" / name
    folder.mkdir(parents=True)
    with tarfile.open(folder / "complete.tar", "w") as tar:
        tar.add(remote, arcname=".")


@pytest.fixture
def offline(tmp_path, monkeypatch):
    # App startup sets local judge defaults. Isolate them from both the host
    # and later tests, including processes where neither variable was set.
    for key in ("JEV_URL", "WINDOW_LABELS_LINEUP_MIN_P"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    monkeypatch.syspath_prepend(str(ROOT / "web"))
    monkeypatch.syspath_prepend(str(ROOT / "deploy/runpod"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setitem(sys.modules, "database", database)
    import swarm

    from web import app as scorer

    monkeypatch.setattr(scorer, "current_event", None)
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "frc_scorer.db")
    monkeypatch.setattr(runs, "ROOT", tmp_path)
    monkeypatch.setattr(cloud.cloud_accounts, "ROOT", tmp_path)
    monkeypatch.setattr(jarvis, "ROOT", tmp_path)
    monkeypatch.setattr(runs, "BASE", tmp_path / ".parallax-dev/cloud")
    monkeypatch.setattr(jarvis_native, "BASE", runs.BASE)
    monkeypatch.setattr(jarvis_native, "CONFIRMATION", tmp_path / "native.json")
    monkeypatch.setenv("PARALLAX_JARVIS_GUARD_HOST", "offline")
    monkeypatch.setattr(swarm, "local_active_job", lambda: None)
    monkeypatch.setattr(swarm, "_post_render", lambda *_: None)
    monkeypatch.setattr(dev, "check_calibration", lambda *args: None)
    state = SimpleNamespace(
        monitor=cloud.watch.monitor,
        rows=[],
        queue=[],
        calls=[],
        labels={"ready": True},
        bad_create=False,
        bad_release=False,
        video_pending=False,
    )

    async def matches(event):
        assert event == EVENT
        return state.rows

    async def blocked(*args):
        # Tests drive poll/tick explicitly without sleeping for two minutes.
        await asyncio.Event().wait()

    monkeypatch.setattr(cloud.watch.tba, "get_event_matches", matches)
    monkeypatch.setattr(cloud.watch, "INTERVAL", 0)
    monkeypatch.setattr(cloud, "pump", blocked)
    monkeypatch.setattr(cloud.watch, "monitor", blocked)
    monkeypatch.setattr(runs, "launch", lambda j: state.queue.append(j["id"]))
    monkeypatch.setattr(lambda_cloud, "token", lambda: "fake")

    def forbidden(*args, **kwargs):
        raise AssertionError("real provider boundary reached")

    for module in (jarvis, cloud_provider, jarvis_native):
        monkeypatch.setattr(module, "jl", forbidden)
    monkeypatch.setattr(lambda_cloud, "request", forbidden)

    class Fake:
        def __init__(self, job, directory):
            self.job = job

        def create(self, update):
            update(rental_start=time.time(), stage="Provisioning GPU", key_pending=True)
            state.calls.append(("create", self.job["match"]))
            if state.bad_create:
                raise TimeoutError("lost create")
            return []

        def release(self, job, update):
            if job.get("rental_start") and not job.get("released"):
                state.calls.append(("release", job["match"]))
                if state.bad_release:
                    raise OSError("offline")
                update(released=time.time(), key_pending=False, session_cost=0.12)

    for offer in (JARVIS, LAMBDA, VAST, RUNPOD):
        fake = type(
            "FakeProvider",
            (Fake,),
            {"rates": staticmethod(lambda o=offer: [dict(o, available=1)])},
        )
        monkeypatch.setitem(runs.PROVIDERS, offer["provider"], fake)

    state.cdn = True
    checkpoint = tmp_path / "fake-model"
    checkpoint.write_bytes(b"synthetic model" * 10000)
    monkeypatch.setattr(
        runs,
        "model_url",
        lambda digest: "https://test.hf.co/file?private-fixture" if state.cdn else None,
    )
    monkeypatch.setattr(runs, "probe_checkpoint", lambda url, path: True)

    def prepare(job, folder):
        if state.video_pending:
            raise runs.VideoPending()
        return ([], checkpoint, "fake")

    def process(job, ssh, bundle, update):
        archive(tmp_path, job, state.labels)

    def run(cmd, **kwargs):
        assert cmd[1:4] == ["deploy/runpod/jarvis.py", "import", "--name"]
        assert cmd[5] == "--expected-match"
        assert ("release", cmd[6]) in state.calls
        jarvis.import_run(cmd[4], expected_match=cmd[6])

    monkeypatch.setattr(runs, "prepare", prepare)
    monkeypatch.setattr(runs, "process", process)
    monkeypatch.setattr(
        runs,
        "subprocess",
        SimpleNamespace(run=run, SubprocessError=subprocess.SubprocessError),
    )

    def worker():
        folder = runs.BASE / state.queue.pop(0)
        with runs.lock(folder / "worker.lock"):
            runs.work(json.loads((folder / "job.json").read_text()))

    def client():
        return TestClient(
            scorer.app,
            base_url="http://localhost:8004",
            client=("127.0.0.1", 12345),
            headers={"origin": "http://localhost:8004"},
        )

    state.worker = worker
    state.client = client

    def poll(api):
        api.portal.call(cloud.watch.poll, api.app, cloud.offers, cloud.enqueue)
        return api.get("/api/cloud/watch").json()

    state.poll = poll
    return state


def start(api, offer, **opts):
    return api.post(
        "/api/cloud/watch",
        json={
            "event": EVENT,
            "offer": offer,
            "minutes": 60,
            "budget_cents": 1000,
            "hours": 6,
            "authorize": True,
            "backlog": True,
        }
        | opts,
    )


@pytest.mark.parametrize("offer", [JARVIS, LAMBDA])
def test_single_backfill_late_playoffs_restart_and_stop(offline, offer):
    f = offline
    f.rows = [row(2), row(1), row(3, video=False), row(4, score=-1), None, {}, row(2)]
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert api.get(
            "/api/cloud/offers", params={"provider": offer["provider"]}
        ).json() == [dict(offer, available=1)]
        response = api.post(
            "/api/cloud/jobs",
            json={"match": "2026cur_qm1", "offer": offer, "minutes": 60},
        )
        assert response.json()["stage"] == "Queued"
        f.worker()
        single = api.get("/api/cloud/jobs").json()[0]
        assert single["stage"] == "Complete" and single["final_labels"]
        assert api.get("/api/replays/" + single["replay"]).json()["summary"][
            "window_labels"
        ]
        preview = api.get("/api/cloud/watch/2026cur/preview").json()
        assert preview["eligible"] == ["2026cur_qm2"] and preview["waiting_video"] == [
            "2026cur_qm3"
        ]
        policy = start(api, offer).json()
        assert f.poll(api)["active"] == "2026cur_qm2"
        assert f.poll(api)["submitted"] == 1
        f.worker()
    with f.client() as api:
        assert api.get("/api/cloud/watch").json()["id"] == policy["id"]
        f.rows[2] = row(3)
        f.rows.append(row(5, level="sf"))
        f.video_pending = True
        assert f.poll(api)["active"] == "2026cur_qm3"
        f.worker()
        retry = api.get("/api/cloud/jobs").json()[0]
        assert retry["stage"] == "Waiting" and retry["video_retries"] == 1
        cloud.tick()
        assert not f.queue
        f.video_pending = False
        runs.save(retry, retry_after=0)
        cloud.tick()
        f.worker()
        assert f.poll(api)["active"] == "2026cur_sf5m1"
        f.worker()
        done = f.poll(api)
        assert done["completed"] == done["submitted"] == len(done["replays"]) == 3
        assert done["remaining_cents"] == 1000 - 3 * policy["reserve_cents"]
        assert done["pending"] == [] and f.queue == []
        assert (
            api.portal.call(database.get_match_by_key, "2026cur_sf5m1")["tba_video_key"]
            == "abcdefghijk"
        )
        assert {r["match_key"] for r in api.get("/api/replays").json()} == {
            "2026cur_qm1",
            "2026cur_qm2",
            "2026cur_qm3",
            "2026cur_sf5m1",
        }
        assert not api.post("/api/cloud/watch/stop", json={"id": policy["id"]}).json()[
            "enabled"
        ]
        f.rows[3] = row(4)
        assert not f.poll(api)["enabled"] and not f.queue
        assert len(f.calls) == 8


@pytest.mark.parametrize("offer", [JARVIS, LAMBDA])
def test_provider_failure_then_cleanup_only(offline, offer):
    f = offline
    f.rows = [row(1)]
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(api, offer).is_success
        f.bad_create = f.bad_release = True
        f.poll(api)
        f.worker()
        job = api.get("/api/cloud/jobs").json()[0]
        assert job["stage"] == "Cleanup required" and job["key_pending"]
        assert not f.poll(api)["enabled"]
        f.bad_release = False
        cloud.tick()
        assert not f.queue
        runs.save(job, cleanup_retry_at=1)
        cloud.tick()
        cloud.tick()
        assert len(f.queue) == 1
        f.worker()
        result = api.get("/api/cloud/jobs").json()[0]
        assert (
            result["stage"] == "Failed"
            and result["released"]
            and not result["key_pending"]
        )
        assert [action for action, _ in f.calls] == ["create", "release", "release"]
        assert not f.poll(api)["enabled"] and not f.queue


@pytest.mark.parametrize(
    "labels", [{}, {"aborted": True}, {"request_errors": 1}, {"lineup_failed": True}]
)
def test_degraded_result_never_imported(offline, labels):
    f = offline
    f.labels = labels
    with f.client() as api:
        assert api.post(
            "/api/cloud/jobs",
            json={"match": "2026cur_qm1", "offer": JARVIS, "minutes": 60},
        ).is_success
        f.worker()
        j = api.get("/api/cloud/jobs").json()[0]
        assert j["stage"] == "Failed" and j["released"] and not j.get("replay")
        assert not api.get("/api/replays").json()


def test_unavailable_recording_exhausts_preflight_only(offline):
    f = offline
    f.rows = [row(1)]
    f.video_pending = True
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(api, JARVIS, budget_cents=44).is_success
        assert f.poll(api)["submitted"] == 1
        for n in (1, 2):
            f.worker()
            job = api.get("/api/cloud/jobs").json()[0]
            assert job["video_retries"] == n and job["retry_after"] > time.time()
            assert f.poll(api)["enabled"]
            runs.save(job, retry_after=0)
            cloud.tick()
        f.worker()
        stopped = f.poll(api)
        assert stopped["failed"] == stopped["submitted"] == 1
        assert not stopped["enabled"] and not f.calls and not f.queue


def test_stop_waiting_video_and_restart_cannot_requeue(offline):
    f = offline
    f.rows = [row(1)]
    f.video_pending = True
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(api, LAMBDA).is_success
        p = f.poll(api)
        f.worker()
        response = api.post("/api/cloud/watch/stop", json={"id": p["id"]})
        assert response.json()["cancelled"] == 1
    with f.client() as api:
        cloud.tick()
        assert not f.poll(api)["enabled"] and not f.queue and not f.calls


def test_event_larger_than_manual_queue(offline):
    """Backfill 24, add six delayed videos and a playoff, then exhaust exactly 31 slots."""
    f = offline
    f.rows = [row(i, video=i <= 24) for i in range(1, 31)]
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(api, JARVIS, budget_cents=31 * 44).json()["limit"] == 31
        for n in range(1, 32):
            if n == 12:
                f.rows[:] = [row(i) for i in range(1, 31)] + [
                    row(31, level="sf"),
                    row(32),
                ]
            p = f.poll(api)
            assert p["submitted"] == n and len(f.queue) == 1
            assert p["active"] == f.rows[n - 1]["key"]
            f.worker()
        p = f.poll(api)
        assert not p["enabled"] and p["remaining_cents"] == 0
        assert p["pending"] == ["2026cur_qm32"]
        assert (
            p["completed"]
            == len(p["replays"])
            == len(api.get("/api/replays").json())
            == 31
        )
        assert len({m for a, m in f.calls if a == "create"}) == 31 and not f.queue


def test_app_lifespan_polls_without_browser(offline, monkeypatch):
    from threading import Event

    f = offline
    f.rows = [row(1)]
    submitted = Event()

    async def short_sleep(seconds):
        await asyncio.sleep(0.05)

    def submit(job):
        f.queue.append(job["id"])
        submitted.set()

    monkeypatch.setattr(cloud.watch, "monitor", f.monitor)
    monkeypatch.setattr(
        cloud.watch,
        "asyncio",
        SimpleNamespace(sleep=short_sleep, to_thread=asyncio.to_thread),
    )
    monkeypatch.setattr(runs, "launch", submit)
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(api, LAMBDA).is_success
        assert submitted.wait(5)
        assert len(f.queue) == 1
        assert api.get("/api/cloud/jobs").json()[0]["match"] == "2026cur_qm1"


def simulate_transfer(f, monkeypatch, tmp_path, route, on_progress=None):
    """Run transfer and telemetry code with a local child standing in for SSH."""
    import hashlib

    samples = []
    original = runs.process
    checkpoint = tmp_path / "fake-model"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    real_save = runs.save

    def save(job, **fields):
        real_save(job, **fields)
        if "sam3_bytes" in fields:
            samples.append(dict(job))
            if (
                on_progress
                and 0 < job["sam3_bytes"] < job["sam3_total"]
                and len(samples) == 2
            ):
                on_progress(job)

    monkeypatch.setattr(runs, "save", save)
    monkeypatch.setattr(runs.subprocess, "Popen", subprocess.Popen, raising=False)
    for name in ("TimeoutExpired", "PIPE", "DEVNULL"):
        monkeypatch.setattr(
            runs.subprocess, name, getattr(subprocess, name), raising=False
        )

    def remote(ssh, cmd):
        assert "private-fixture" not in cmd
        if "curl" in cmd:
            return [
                sys.executable,
                "-c",
                "import sys;assert b'private-fixture' in sys.stdin.buffer.read();sys.exit("
                + str(int(route.startswith("remote_")))
                + ")",
            ]
        assert "sha256sum" in cmd
        return [
            sys.executable,
            "-c",
            "import sys,time,hashlib;f=sys.stdin.buffer;a=f.read(65536);time.sleep(1.3);assert hashlib.sha256(a+f.read()).hexdigest()=="
            + repr(digest),
        ]

    monkeypatch.setattr(runs, "remote_cmd", remote)

    def process(job, ssh, inputs, update):
        assert job["sam3_probe"] == ("verified" if f.cdn else "unavailable")
        runs.send_inputs(ssh, inputs, update)
        original(job, ssh, inputs, update)

    monkeypatch.setattr(runs, "process", process)
    return samples


@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize(
    "route", ["cdn", "blocked", "local", "remote_failure", "remote_blocked"]
)
def test_checkpoint_gate_and_upload(offline, monkeypatch, automatic, route, tmp_path):
    """Exercise API approval through worker setup without real SSH or provider access."""
    f = offline
    f.rows = [row(1)]
    f.cdn = route in {"cdn", "remote_failure", "remote_blocked"}
    allow = route in {"local", "remote_failure"}
    samples = simulate_transfer(f, monkeypatch, tmp_path, route)
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        if automatic:
            assert start(api, JARVIS, allow_local_sam3=allow).is_success
            assert f.poll(api)["active"] == "2026cur_qm1"
        else:
            assert api.post(
                "/api/cloud/jobs",
                json={
                    "match": "2026cur_qm1",
                    "offer": JARVIS,
                    "minutes": 60,
                    "allow_local_sam3": allow,
                },
            ).is_success
        f.worker()
        response = api.get("/api/cloud/jobs")
        assert "private-fixture" not in response.text
        job = response.json()[0]
        if route == "blocked":
            assert job["stage"] == "Failed" and job["sam3_probe"] == "unavailable"
            assert "rental_start" not in job and not f.calls
            if automatic:
                assert not f.poll(api)["enabled"]
            return
        assert [x[0] for x in f.calls] == ["create", "release"]
        if route == "remote_blocked":
            assert (
                job["stage"] == "Failed"
                and job["failed_at"] == "Remote SAM 3 download failed"
            )
            assert job["released"] and not samples
            return
        assert job["stage"] == "Complete" and job["sam3_verified"]
        if allow:
            assert job["model_source"] == "Local"
            assert samples[0]["sam3_bytes"] == 0
            assert any(
                0 < s["sam3_bytes"] < s["sam3_total"]
                and s["sam3_mbps"] > 0
                and not s["sam3_verified"]
                for s in samples
            )
            assert (
                job["sam3_bytes"]
                == job["sam3_total"]
                == (tmp_path / "fake-model").stat().st_size
            )
        else:
            assert job["model_source"] == "Verified CDN" and not samples


# Rounded elapsed minutes from the archived 2026 San Diego public match schedule.
# No team identities, recordings, credentials or result data.
# fmt: off
EVENT_MINUTES = (
    0, 13, 21, 31, 42, 56, 67, 79, 87, 97,
    106, 114, 122, 131, 142, 150, 165, 173, 182, 217,
    226, 235, 244, 253, 260, 269, 279, 288, 296, 305,
    320, 330, 340, 348, 356, 366, 376, 385, 394, 405,
    413, 422, 432, 440, 450, 461, 470, 479, 486, 495,
    504, 512, 520, 529, 537, 545, 557, 566, 1344, 1352,
    1360, 1368, 1376, 1384, 1393, 1400, 1408, 1417, 1427, 1437,
    1445, 1453, 1461, 1469, 1477, 1486, 1504, 1512, 1520, 1529,
    1653, 1663, 1673, 1684, 1694, 1709, 1719, 1729, 1742, 1758,
    1783, 1792, 1816, 1846, 1873,
)
# fmt: on


def schedule(minute):
    rows = []
    for i, at in enumerate(EVENT_MINUTES, 1):
        if at > minute:
            break
        if i <= 80:
            item = row(i)
        elif i <= 93:
            item = row(i - 80, level="sf") | {"set_number": i - 80, "match_number": 1}
        else:
            item = row(1, level="f") | {
                "key": f"{EVENT}_f1m{i - 93}",
                "match_number": i - 93,
            }
        item.update(event_key=EVENT, actual_time=1000000 + at * 60)
        delay = {5: 150, 59: 40, 81: 34, 94: 45}.get(i, 4)
        item["videos"] = (
            [{"type": "youtube", "key": f"{i:011d}"}] if minute >= at + delay else []
        )
        if i == 2 and minute >= 330:
            item["videos"][0]["key"] = "corrected02"
            item["alliances"]["red"]["score"] = 42
        rows.append(item)
    return list(reversed(rows)) + [
        rows[0],
        row(999, score=-1),
        row(999) | {"key": "2026other_qm999"},
    ]


@pytest.mark.parametrize("service,slots", [(8, 1), (28, 1), (28, 2), (38, 1), (38, 2)])
def test_whole_event_offline(offline, monkeypatch, service, slots):
    """Rehearse the server without a browser. Advance a simulated clock at poll boundaries."""
    from collections import Counter

    import httpx

    f = offline
    watch = cloud.watch
    minute = 120
    fake = SimpleNamespace(time=lambda: 1800000000 + minute * 60)
    for module in (cloud, watch, runs):
        monkeypatch.setattr(module, "time", fake)
    monkeypatch.setattr(watch, "INTERVAL", 120)
    app = f.client().app
    outages = []

    async def feed(event):
        if minute == 124:
            outages.append("feed")
            raise httpx.ConnectError("offline")
        return schedule(minute)

    monkeypatch.setattr(watch.tba, "get_event_matches", feed)
    real = cloud.offers

    def rates(provider, **kw):
        offers = real(provider, **kw)
        if minute == 122:
            outages.append("inventory")
            raise OSError()
        if minute == 126:
            outages.append("price")
            return [o | {"rate": 1.25} for o in offers]
        return [o | {"available": 1 if minute < 134 else slots} for o in offers]

    monkeypatch.setattr(cloud, "offers", rates)
    fast = service == 8
    day1_limit = 58 if fast else 95
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert api.get(f"/api/cloud/watch/{EVENT}/preview").json()["ready"] == 11
        response = start(
            api,
            JARVIS,
            budget_cents=day1_limit * 44,
            slots=slots,
            hours=12 if fast else (72 if service == 38 else 48),
        )
        assert response.json()["limit"] == day1_limit
    finish = {}
    peak = 0
    policies = []
    checkpoints = {}
    retries = []
    for minute in range(122, 4001, 2):
        while f.queue and finish[f.queue[0]] <= minute:
            del finish[f.queue[0]]
            f.worker()
        if minute == 132:
            # Re-enter the actual scorer lifespan during a deferred video retry.
            with f.client() as api:
                assert api.get("/api/cloud/watch").json()["submitted"] == 1
        if fast and minute == 1344:
            with f.client() as api:
                policies.append(api.get("/api/cloud/watch").json())
                assert not policies[0]["enabled"]
                assert (
                    start(api, LAMBDA, budget_cents=37 * 75, hours=12).json()["limit"]
                    == 37
                )
        # No browser, no manual job dispatch. Skip idle time between days after the cap.
        if fast and 840 <= minute < 1344:
            continue
        asyncio.run(watch.poll(app, cloud.offers, cloud.enqueue))
        if len(retries) < 2 or minute == 134:
            cloud.tick()
        assert len(f.queue) <= slots
        for jid in list(f.queue):
            if jid in finish:
                continue
            assert minute >= 128
            if len(retries) < 2:
                f.video_pending = True
                retries.append(minute)
                f.worker()
                f.video_pending = False
                assert not f.calls
            else:
                finish[jid] = minute + service
        p = watch.read()
        peak = max(peak, len(p["pending"]))
        if minute in (586, 1344, 1892):
            checkpoints[minute] = len(f.calls) // 2
        if len(f.calls) == 190 and not p["enabled"]:
            break
    assert outages == ["inventory", "feed", "price"]
    assert retries == [128, 130]
    expected_timing = {
        (8, 1): ([56, 58, 94], 12, 1900),
        (28, 1): ([16, 43, 62], 42, 2794),
        (28, 2): ([32, 58, 93], 26, 1920),
        (38, 1): ([11, 31, 46], 48, 3744),
        (38, 2): ([22, 58, 85], 34, 2078),
    }
    assert (list(checkpoints.values()), peak, minute) == expected_timing[service, slots]
    with f.client() as api:
        policies.append(api.get("/api/cloud/watch").json())
        assert len(api.get("/api/replays").json()) == 95
        assert not api.get(f"/api/cloud/watch/{EVENT}/preview").json()["eligible"]
    jobs = runs.history()
    assert len(jobs) == 95 and not f.queue
    assert all(j["watch"] in {p["id"] for p in policies} for j in jobs)
    assert sum(j.get("video_retries", 0) for j in jobs) == 2
    for policy in policies:
        own = [j for j in jobs if j["watch"] == policy["id"]]
        assert len(own) * policy["reserve_cents"] == policy["budget_cents"]
        assert (
            sum(round(100 * j["session_cost"]) for j in own) <= policy["budget_cents"]
        )
        assert all(
            j["offer"] == policy["offer"] and j["started"] < policy["expires"]
            for j in own
        )
    expected = {x["key"] for x in schedule(3000) if watch.completed_video(x, EVENT)}
    assert len(expected) == 95
    assert Counter(f.calls) == Counter(
        (action, key) for key in expected for action in ("create", "release")
    )
    assert all(
        j["released"]
        and not j["key_pending"]
        and j["final_labels"]
        and j["stage"] == "Complete"
        for j in jobs
    )
    assert all(
        p["remaining_cents"] == 0
        and p["completed"] == p["limit"] == p["submitted"]
        and not p["enabled"]
        for p in policies
    )
    assert [p["offer"]["provider"] for p in policies] == (
        ["Jarvis Labs", "Lambda Cloud"] if fast else ["Jarvis Labs"]
    )
    with sqlite3.connect(database.DB_PATH) as db:
        assert db.execute("SELECT count(*) FROM matches").fetchone() == (95,)
        assert db.execute(
            "SELECT tba_video_key,tba_red_score FROM matches WHERE tba_match_key=?",
            (EVENT + "_qm2",),
        ).fetchone() == ("corrected02", 42)
        assert db.execute("SELECT count(*) FROM match_robots").fetchone() == (570,)
    print(
        "service, slots, checkpoints, peak pending, drained at",
        service,
        slots,
        checkpoints,
        peak,
        minute,
    )


def test_watch_rejects_wrong_event_incomplete_and_duplicate_lineups(offline):
    f = offline
    duplicate = row(2)
    duplicate["alliances"]["blue"]["team_keys"][1] = "frc1"
    malformed = row(3)
    del malformed["match_number"]
    f.rows = [
        row(1) | {"event_key": "2026other"},
        duplicate,
        malformed,
        row(4) | {"match_number": 3},
        row(5) | {"score_breakdown": {"blue": None}},
        row(6),
        row(7) | {"key": EVENT + "_f1m2"},
    ]
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert api.get(f"/api/cloud/watch/{EVENT}/preview").json()["eligible"] == [
            EVENT + "_qm6"
        ]
        assert start(api, JARVIS).is_success
        assert f.poll(api)["active"] == EVENT + "_qm6"
        f.worker()
        assert not f.poll(api)["pending"]
        assert f.calls == [("create", EVENT + "_qm6"), ("release", EVENT + "_qm6")]


def test_watch_orphan_cleanup_no_paid_relaunch(offline):
    f = offline
    f.rows = [row(1)]
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(api, JARVIS).is_success
        f.poll(api)
        job = runs.history()[0]
        assert f.queue.pop() == job["id"]
        # A hard worker exit after starting a rental, before returning a replay.
        runs.save(
            job, stage="Provisioning GPU", rental_start=time.time(), key_pending=True
        )
        f.calls.append(("create", job["match"]))
    with f.client() as api:
        assert f.queue == [job["id"]]
        f.worker()
        assert not f.poll(api)["enabled"] and not f.queue
        assert f.calls == [("create", job["match"]), ("release", job["match"])]
        failed = runs.history()[0]
        assert (
            failed["released"]
            and not failed["key_pending"]
            and failed["stage"] == "Failed"
        )
        assert not api.get("/api/replays").json()
        # Retrying a failed paid attempt requires a fresh, separate approval.
        assert start(api, LAMBDA, budget_cents=75).is_success
        assert f.poll(api)["submitted"] == 1
        f.worker()
        assert f.poll(api)["completed"] == 1
        assert [a for a, m in f.calls] == ["create", "release", "create", "release"]
        assert len(api.get("/api/replays").json()) == 1


@pytest.mark.parametrize("fail", [False, True])
def test_watch_concurrent_workers_release_before_import(offline, monkeypatch, fail):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    f = offline
    f.rows = [row(1), row(2), row(3)]
    monkeypatch.setattr(cloud, "offers", lambda *_: [dict(JARVIS, available=2)])
    # The production workers are separate processes. Only substitute signal
    # registration here, since Python prevents it in non-main threads.
    monkeypatch.setattr(
        runs,
        "signal",
        SimpleNamespace(SIGALRM=0, alarm=lambda _: None, signal=lambda *_: None),
    )
    barrier = threading.Barrier(2, timeout=10)
    old = runs.process

    def concurrent(job, *args):
        barrier.wait()
        if fail and job["match"].endswith("qm1"):
            raise TimeoutError("interrupted")
        old(job, *args)

    monkeypatch.setattr(runs, "process", concurrent)
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(api, JARVIS, slots=2, budget_cents=88).is_success
        assert len(f.poll(api)["in_flight"]) == 2
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(f.worker) for _ in range(2)]
            for future in futures:
                future.result(timeout=20)
        state = f.poll(api)
        assert not state["enabled"] and state["remaining_cents"] == 0 and not f.queue
        assert (
            state["completed"] == len(api.get("/api/replays").json()) == 2 - int(fail)
        )
        assert state["failed"] == int(fail) and state["pending"] == [EVENT + "_qm3"]
        assert [k for k, m in f.calls] == ["create", "create", "release", "release"]
        assert all(j["released"] and not j["key_pending"] for j in runs.history())


@pytest.mark.parametrize("reason", ["failure", "stop", "cleanup", "overrun", "restart"])
def test_watch_second_unpaid_worker_revalidates(offline, monkeypatch, reason):
    f = offline
    f.rows = [row(1), row(2), row(3)]
    monkeypatch.setattr(cloud, "offers", lambda *_: [dict(JARVIS, available=2)])
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(api, JARVIS, slots=2, budget_cents=88).is_success
        state = f.poll(api)
        assert len(state["in_flight"]) == 2
        if reason == "restart":
            f.queue.clear()
        else:
            f.bad_create = reason == "failure"
            f.bad_release = reason == "cleanup"
            f.worker()
            if reason == "overrun":
                runs.save(runs.history()[-1], session_cost=0.45)
            elif reason == "stop":
                cloud.watch.disable(state["id"])
            f.bad_create = f.bad_release = False
            f.worker()
            assert len([k for k, m in f.calls if k == "create"]) == 1
            assert runs.history()[0]["stage"] == "Cancelled"
    with f.client() as api:
        if reason == "cleanup":
            f.worker()
        assert not f.poll(api)["enabled"] and not f.queue
        assert all(j["stage"] in runs.END for j in runs.history())
        if reason == "restart":
            assert not f.calls


@pytest.mark.parametrize("source", ["local", "cloud"])
def test_watch_backfills_auto_only_but_skips_full_replays(offline, source):
    f = offline
    f.rows = [row(1), row(2), row(3)]
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        with sqlite3.connect(database.DB_PATH) as db:
            for number, auto in ((1, True), (2, True), (2, False), (3, False)):
                match = f"{EVENT}_qm{number}"
                rid = str(uuid.uuid4())
                meta = database.DB_PATH.parent / rid / "meta.json"
                config = {"auto_period_only": auto}
                if source == "local":
                    meta.parent.mkdir()
                    meta.write_text(json.dumps({"summary": {"config": config}}))
                else:
                    name = "frc-" + uuid.uuid4().hex[:16]
                    (runs.BASE / name).mkdir(parents=True)
                    runs.save(
                        {
                            "id": name,
                            "match": match,
                            "config": config,
                            "replay": rid,
                            "stage": "Complete",
                            "created": time.time(),
                        }
                    )
                db.execute(
                    "INSERT INTO replays(id, match_key, meta_path, status) VALUES(?,?,?,'complete')",
                    (rid, match, str(meta)),
                )
        preview = api.get(f"/api/cloud/watch/{EVENT}/preview").json()
        assert preview["eligible"] == [EVENT + "_qm1"] and preview["processed"] == 2
        assert start(api, JARVIS).is_success
        assert f.poll(api)["active"] == EVENT + "_qm1"
        f.worker()
        assert f.poll(api)["completed"] == 1 and not f.queue
        assert not api.get(f"/api/cloud/watch/{EVENT}/preview").json()["eligible"]


def test_late_full_replay_releases_unpaid_watch_reservation(offline, tmp_path):
    f = offline
    f.rows = [row(1), row(2)]
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(api, JARVIS, budget_cents=44).is_success
        f.poll(api)
        f.video_pending = True
        f.worker()
        job = cloud.jobs()[0]
        assert job["stage"] == "Waiting"
        meta = tmp_path / "local.json"
        meta.write_text(
            json.dumps(
                {
                    "summary": {
                        "config": {"auto_period_only": False},
                        "periods": [{"label": "teleop"}],
                    }
                }
            )
        )
        with sqlite3.connect(database.DB_PATH) as db:
            db.execute(
                "INSERT INTO replays(id,match_key,meta_path,status) VALUES(?,?,?,'complete')",
                (str(uuid.uuid4()), job["match"], str(meta)),
            )
        f.poll(api)
        runs.save(job, retry_after=1)
        f.video_pending = False
        cloud.tick()
        f.worker()
        assert f.calls == [] and cloud.jobs()[0]["stage"] == "Skipped"
        assert cloud.watch.status()["remaining_cents"] == 44
        assert f.poll(api)["active"] == EVENT + "_qm2"
        f.worker()
        assert f.calls == [("create", EVENT + "_qm2"), ("release", EVENT + "_qm2")]


@pytest.mark.parametrize("retry", ["restart", "tick", "button"])
def test_busy_import_never_rerents(offline, monkeypatch, retry):
    import swarm

    f = offline
    f.rows = [row(1)]
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(api, JARVIS).is_success
        f.poll(api)
        monkeypatch.setattr(swarm, "local_active_job", lambda: "busy")
        f.worker()
        job = cloud.jobs()[0]
        assert job["stage"] == runs.WAIT_IMPORT and job["released"]
        assert f.poll(api)["enabled"]
        monkeypatch.setattr(swarm, "local_active_job", lambda: None)
        url = "/api/cloud/jobs/" + job["id"] + "/import"
        if retry == "restart":
            cloud.recover()
        elif retry == "button":
            assert api.post(url, json={}).is_success
        else:
            runs.save(job, import_retry_at=1)
            cloud.tick()
        assert f.queue == [job["id"]]
        f.worker()
        assert cloud.jobs()[0]["stage"] == "Complete"
        assert len(api.get("/api/replays").json()) == 1
        assert api.post(url, json={}).status_code == 409
        assert len(f.calls) == 2 and not f.queue
        assert f.poll(api)["completed"] == 1


@pytest.fixture
def warm(offline, monkeypatch, tmp_path):
    f = offline
    f.setups = []
    f.scored = []
    f.refreshes = []

    def process_one(task, ssh, update):
        f.scored.append(task["match"])
        update(stage="Processing match", phase="Tracking pipeline", progress=20)
        archive(tmp_path, task, f.labels)

    def refresh(job, task, ssh, directory):
        f.refreshes.append(task["match"])

    def run(cmd, **kwargs):
        # A session publishes each result independently of the rental's lifetime.
        assert cmd[1:4] == ["deploy/runpod/jarvis.py", "import", "--name"]
        jarvis.import_run(cmd[4], expected_match=cmd[6])

    monkeypatch.setattr(runs.subprocess, "run", run)
    monkeypatch.setattr(runs, "setup", lambda *args: f.setups.append("setup"))
    monkeypatch.setattr(runs, "refresh_match", refresh)
    monkeypatch.setattr(runs, "process_one", process_one)
    return f


@pytest.mark.parametrize("offer", [JARVIS, LAMBDA, VAST, RUNPOD])
def test_reuse_one_setup_and_budget_for_multiple_replays(warm, offer):
    f = warm
    f.rows = [row(n) for n in range(1, 5)]
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(
            api,
            offer,
            reuse_gpu=True,
            idle_minutes=0,
            budget_cents=round(offer["rate"] * 100),
        ).is_success
        assert f.poll(api)["submitted"] == 1
        f.worker()
        status = f.poll(api)
        assert f.scored == [r["key"] for r in f.rows]
        assert f.refreshes == f.scored[1:]
        assert len(f.calls) == 2 and len(f.setups) == 1
        assert status["completed"] == 4 and status["submitted"] == 1
        assert status["remaining_cents"] == 0 and not status["pending"]
        assert sorted(status["replays"]) == f.scored
        assert len(api.get("/api/replays").json()) == 4
        assert cloud.jobs()[0]["stage"] == "Complete"


def test_reuse_prefers_idle_worker_for_late_playoff_then_stops(warm, monkeypatch):
    f = warm
    f.rows = [row(1)]
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        policy = start(api, JARVIS, slots=2, reuse_gpu=True).json()
        f.poll(api)
        calls = []

        def wake(_):
            assert cloud.watch.status()["idle"] == 1
            if not calls:
                f.rows.append(row(1, level="sf"))
                assert f.poll(api)["submitted"] == 1
            else:
                assert api.post(
                    "/api/cloud/watch/stop", json={"id": policy["id"]}
                ).is_success
            calls.append(1)

        monkeypatch.setattr(runs, "time", SimpleNamespace(time=time.time, sleep=wake))
        f.worker()
        assert len(calls) == 2
        assert f.scored == [r["key"] for r in f.rows]
        assert not f.queue and len(f.calls) == 2
        assert not cloud.watch.status()["enabled"]


def test_reuse_four_slots_and_unique_claims(warm, monkeypatch):
    f = warm
    f.rows = [row(n) for n in range(1, 9)]
    monkeypatch.setattr(cloud, "offers", lambda *a: [JARVIS | {"available": 10}])
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        for opts in (
            {"idle_minutes": 31},
            {"idle_minutes": -1},
            {"reuse_gpu": "True"},
            {"slots": 5},
            {"slots": 4, "budget_cents": 175},
        ):
            assert start(api, JARVIS, **({"reuse_gpu": True} | opts)).status_code == 400
        assert start(
            api, JARVIS, slots=4, reuse_gpu=True, idle_minutes=0, budget_cents=176
        ).is_success
        assert f.poll(api)["submitted"] == 4 and len(f.queue) == 4
        for _ in range(4):
            f.worker()
        status = f.poll(api)
        assert status["completed"] == 8
        assert sorted(f.scored) == sorted(r["key"] for r in f.rows)
        assert len(f.calls) == 8 and len(f.setups) == 4
        assert not f.queue


def test_reuse_removes_new_local_replays_from_pending(warm):
    f = warm
    f.rows = [row(1), row(2)]
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(api, JARVIS, reuse_gpu=True, idle_minutes=0).is_success
        assert f.poll(api)["pending"] == [f.rows[1]["key"]]
        with sqlite3.connect(database.DB_PATH) as db:
            db.execute(
                "INSERT INTO replays(id,match_key,status) VALUES(?,?,'complete')",
                (str(uuid.uuid4()), f.rows[1]["key"]),
            )
        f.worker()
        assert f.scored == [f.rows[0]["key"]]
        assert cloud.watch.status()["pending"] == []
        assert len(f.calls) == 2


def test_reuse_drain_when_next_match_will_not_fit(warm):
    f = warm
    f.rows = [row(1), row(2)]
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(api, JARVIS, reuse_gpu=True, idle_minutes=0).is_success
        f.poll(api)
        runs.save(cloud.jobs()[0], deadline=time.time() + 180)
        f.worker()
        assert f.scored == [EVENT + "_qm1"] and len(f.calls) == 2
        assert f.poll(api)["submitted"] == 2
        f.worker()
        assert len(f.setups) == 2 and len(f.calls) == 4


@pytest.mark.parametrize("cause", ["stop", "delayed", "failure", "expiry"])
def test_warm_drain_preserves_earlier_imports(warm, monkeypatch, cause):
    f = warm
    f.rows = [row(1), row(2)]
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        policy = start(api, JARVIS, reuse_gpu=True, idle_minutes=0).json()
        f.poll(api)

        def interrupt(job, task, *args):
            assert task["match"] == EVENT + "_qm2"
            if cause == "stop":
                cloud.watch.disable(policy["id"])
            elif cause == "delayed":
                raise runs.VideoPending()
            elif cause == "expiry":
                cloud.watch.write(cloud.watch.read() | {"expires": 1})
            else:
                raise RuntimeError("transfer failed")

        monkeypatch.setattr(runs, "refresh_match", interrupt)
        f.worker()
        job = cloud.jobs()[0]
        assert job["released"] and len(f.calls) == 2
        assert f.scored == [EVENT + "_qm1"]
        assert job["tasks"][0]["replay"]
        assert len(api.get("/api/replays").json()) == 1
        assert job["stage"] == ("Failed" if cause == "failure" else "Complete")
        if cause == "delayed":
            assert f.poll(api)["active"] == EVENT + "_qm2"
        else:
            assert not f.poll(api)["enabled"] and not f.queue


def test_watch_late_completion_during_preflight(offline, monkeypatch, tmp_path):
    f = offline
    f.rows = [row(1)]
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(api, JARVIS).is_success
        f.poll(api)
        prepare = runs.prepare

        def complete(job, folder):
            with sqlite3.connect(database.DB_PATH) as db:
                db.execute(
                    "INSERT INTO replays(id,match_key,status) VALUES(?,?,'complete')",
                    (str(uuid.uuid4()), job["match"]),
                )
            return prepare(job, folder)

        monkeypatch.setattr(runs, "prepare", complete)
        f.worker()
        assert cloud.jobs()[0]["stage"] == "Skipped"
        assert not f.calls and f.poll(api)["submitted"] == 0


def test_import_receipt_recovered_after_db_commit(offline):
    f = offline
    f.rows = [row(1)]
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(api, JARVIS).is_success
        f.poll(api)
        f.worker()
        job = cloud.jobs()[0]
        original = job.pop("replay")
        runs.save(job, stage="Importing results")
        cloud.recover()
        f.worker()
        assert cloud.jobs()[0]["replay"] == original
        assert len(f.calls) == 2 and len(api.get("/api/replays").json()) == 1


def test_watch_claims_are_serialized(warm, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    f = warm
    f.rows = [row(i) for i in range(1, 8)]
    monkeypatch.setattr(cloud, "offers", lambda *a: [JARVIS | {"available": 4}])
    with f.client() as api:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        assert start(api, JARVIS, slots=4, reuse_gpu=True).is_success
        f.poll(api)
        jobs = runs.history()
        assert len(jobs) == 4
        for j in jobs:
            runs.save(
                j,
                rental_start=time.time(),
                tasks=[{"match": j["match"], "id": j["id"]}],
            )
        barrier = Barrier(4)

        def claim(job):
            barrier.wait(timeout=5)
            return cloud.watch.claim_next(job, time.time() + 60, 300)

        with ThreadPoolExecutor(max_workers=4) as pool:
            claimed = list(pool.map(claim, jobs))
        assert sorted(t["match"] for t in claimed if t) == [
            r["key"] for r in f.rows[4:]
        ]
        assert len({m for j in runs.history() for m in runs.matches(j)}) == 7
        assert not f.poll(api)["pending"]
