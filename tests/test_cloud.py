"""The cloud lifecycle tests never create real machines or provider keys."""

import subprocess

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from deploy.runpod import cloud_provider as provider
from deploy.runpod import cloud_run as runs
from web import cloud

RATE = {
    "provider": "Jarvis Labs",
    "gpu": "L4",
    "rate": 0.29,
    "spot": True,
    "currency": "USD",
    "vram": 24,
    "region": "IN2",
}


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("PARALLAX_JARVIS_GUARD_HOST", "test-guard")
    from deploy.runpod import jarvis_native

    monkeypatch.setattr(jarvis_native, "CONFIRMATION", tmp_path / "missing.json")
    monkeypatch.setattr(runs, "BASE", tmp_path)
    monkeypatch.setattr(runs, "launch", lambda job: None)
    monkeypatch.setattr(cloud, "offers", lambda provider=None: [RATE])
    app = FastAPI()
    app.include_router(cloud.router)
    return TestClient(
        app,
        base_url="http://localhost:8004",
        client=("127.0.0.1", 12345),
        headers={"origin": "http://localhost:8004"},
    )


def submit(api, n=8, **opts):
    return api.post(
        "/api/cloud/jobs",
        json=dict({"match": f"2026cur_qm{n}", "minutes": 90, "offer": RATE}, **opts),
    )


def test_guard_approval_and_slots(api):
    assert submit(api, offer=RATE | {"rate": 0.01}).status_code == 409
    assert submit(api, match="../bad").status_code == 400
    assert submit(api, minutes=999).status_code == 400
    first = submit(api).json()
    assert submit(api, 9).status_code == 409
    assert submit(api, alongside=[first["id"]]).status_code == 409
    second = submit(api, 9, alongside=[first["id"]]).json()
    assert (
        submit(api, 10, alongside=sorted([first["id"], second["id"]])).status_code
        == 409
    )
    assert len(runs.history()) == 2
    api.headers["origin"] = "https://elsewhere.example"
    assert submit(api).status_code == 403


@pytest.mark.parametrize(
    "outcome", ["success", "failure", "cancel", "cleanup", "timeout"]
)
def test_lifecycle(api, monkeypatch, outcome):
    job = submit(api).json()
    events = []

    class Fake:
        def __init__(self, *args):
            pass

        def create(self, update):
            events.append("create")
            update(rental_start=1)
            return []

        def release(self, job, update):
            events.append("release")
            if outcome == "cleanup":
                raise RuntimeError()
            update(released=2)

    def process(*args):
        events.append("process")
        if outcome == "failure":
            raise subprocess.TimeoutExpired("ssh", 1)

    monkeypatch.setitem(runs.PROVIDERS, "Jarvis Labs", Fake)
    monkeypatch.setattr(runs, "prepare", lambda *_: None)
    monkeypatch.setattr(runs, "verify_download", lambda *_: None)
    monkeypatch.setattr(runs, "process", process)
    monkeypatch.setattr(runs, "import_result", lambda *_: events.append("import"))
    if outcome == "cancel":
        assert api.post("/api/cloud/jobs/" + job["id"] + "/stop", json={}).is_success
    if outcome == "timeout":
        job["deadline"] = 0
    runs.work(job)
    assert runs.history()[0].get("timed_out", False) == (outcome == "timeout")
    assert (
        events
        == (
            {
                "success": ["create", "process", "release", "import"],
                "failure": ["create", "process", "release"],
                "cancel": ["release"],
                "cleanup": ["create", "process", "release"],
                "timeout": ["release"],
            }[outcome]
        )
    )
    assert (
        runs.history()[0]["stage"]
        == {
            "success": "Complete",
            "failure": "Failed",
            "cancel": "Cancelled",
            "cleanup": "Cleanup required",
            "timeout": "Failed",
        }[outcome]
    )


def test_reconcile_lost_create_response_and_verify_release(api, monkeypatch):
    job = submit(api).json()
    job.update(rental_start=1, key_pending=True)
    machines = [
        {"name": "another-job", "machine_id": 100},
        {"name": job["id"], "machine_id": 200, "status": "Running", "cost": 0.22},
    ]
    calls = []

    def fake(*args):
        calls.append(args)
        if args == ("list",):
            return machines
        if args == ("destroy", 200, "--yes"):
            machines.pop()
            return
        if args == ("ssh-key", "list"):
            return [
                {"key_name": job["id"], "key_id": "mine"},
                {"key_name": "other", "key_id": "other"},
            ]
        if args == ("ssh-key", "remove", "mine", "--yes"):
            return
        raise AssertionError(args)

    monkeypatch.setattr(provider, "jl", fake)
    monkeypatch.setattr(provider.time, "sleep", lambda s: None)
    provider.Jarvis(job, runs.BASE / job["id"]).release(job, job.update)
    assert (
        job["session_cost"] == 0.22 and job["released"] > 0 and not job["key_pending"]
    )
    assert len(machines) == 1 and calls.count(("list",)) == 3
    assert ("ssh-key", "remove", "mine", "--yes") in calls


@pytest.mark.parametrize("slots", [1, 2])
def test_five_match_fifo(api, monkeypatch, slots):
    launched = []
    monkeypatch.setattr(runs, "launch", lambda j: launched.append(j))
    assert submit(
        api, more=[f"2026cur_qm{i}" for i in range(9, 13)], slots=slots
    ).is_success
    assert len(launched) == slots
    assert sum(j["stage"] == "Waiting" for j in runs.history()) == 5 - slots
    assert all("deadline" not in j for j in runs.history() if j["stage"] == "Waiting")
    for i in range(5):
        assert launched[i]["match"] == f"2026cur_qm{8 + i}"
        runs.save(launched[i], stage="Complete", finished=1)
        cloud.tick()
        assert len(launched) == min(5, slots + i + 1)


def test_cancel_and_price_change(api, monkeypatch):
    first = submit(api, more=["2026cur_qm9", "2026cur_qm10"], slots=1).json()
    last, second, _ = runs.history()
    assert api.post("/api/cloud/jobs/" + second["id"] + "/stop", json={}).is_success
    runs.save(first, stage="Complete", finished=1)
    monkeypatch.setattr(cloud, "offers", lambda provider=None: [RATE | {"rate": 1}])
    cloud.tick()
    assert [j["stage"] for j in runs.history()] == ["Waiting", "Cancelled", "Complete"]
    monkeypatch.setattr(cloud, "offers", lambda provider=None: [RATE])
    cloud.tick()
    assert (
        runs.history()[0]["id"] == last["id"] and runs.history()[0]["stage"] == "Queued"
    )


def test_only_one_device_available(api, monkeypatch):
    monkeypatch.setattr(
        cloud, "offers", lambda provider=None: [RATE | {"available": 1}]
    )
    first = submit(api, slots=2, more=["2026cur_qm9"]).json()
    assert first["stage"] == "Queued"
    assert runs.history()[0]["stage"] == "Waiting"
    cloud.tick()
    assert runs.history()[0]["stage"] == "Waiting"
    runs.save(first, stage="Complete", finished=1)
    cloud.tick()
    assert runs.history()[0]["stage"] == "Queued"


def test_worker_reuses_reviewed_cameras(monkeypatch, tmp_path):
    monkeypatch.setattr(runs, "ROOT", tmp_path)
    folder = tmp_path / "web/uploads"
    folder.mkdir(parents=True)
    expected = {"composite_layout_2026cur.json"}
    for cam in ("main", "corner_left", "corner_right"):
        expected.update(
            [
                f"calibration_2026cur_{cam}__v1.json",
                f"calibration_auto_2026cur_{cam}.json",
            ]
        )
    for name in expected | {
        "calibration_auto_2026xyz_main.json",
        "calibration_2026xyz_main__v1.json",
    }:
        (folder / name).touch()
    assert {p.name for p in runs.calibration_files("2026cur")} == expected
    assert "AUTO_CALIB_ON_LOAD=0" in runs.ENV
    with pytest.raises(ValueError):
        runs.calibration_files("2026missing")


def test_parallel_archives_round_trip(tmp_path):
    members = {}
    for n in range(16):
        path = tmp_path / str(n)
        path.write_bytes(bytes(n * 512))
        members["frc/models/" + path.name] = path
    paths = runs.pack_inputs(tmp_path, members)
    assert len(paths) == 4
    assert len({p.stat().st_size for p in paths}) == 1
    # A local stand-in for the four independent remote tar processes.
    runs.upload_inputs(["sh", "-c", 'tar -xf - -C "$0"', str(tmp_path)], paths)
    for key, path in members.items():
        assert (tmp_path / key).read_bytes() == path.read_bytes()


def test_failed_transfer_reaps_siblings(tmp_path, monkeypatch):
    paths = runs.pack_inputs(tmp_path, {})
    workers = []

    class Transfer:
        def __init__(self, args, stdin):
            self.status = 1 if not workers else None
            workers.append(self)

        def wait(self, **kw):
            return self.status

        def poll(self):
            return self.status

        def kill(self):
            self.status = -9

    monkeypatch.setattr(subprocess, "Popen", Transfer)
    with pytest.raises(RuntimeError, match="transfer"):
        runs.upload_inputs(["ssh"], paths)
    assert [p.status for p in workers] == [1, -9, -9, -9]


def result(number, video=True, score=10):
    return {
        "key": f"2026cur_qm{number}",
        "actual_time": number,
        "comp_level": "qm",
        "match_number": number,
        "set_number": 1,
        "alliances": {
            "red": {"score": score, "team_keys": ["frc1", "frc2", "frc3"]},
            "blue": {"score": 0, "team_keys": ["frc4", "frc5", "frc6"]},
        },
        "videos": [{"type": "youtube", "key": "abc-XYZ_123"}] if video else [],
    }


@pytest.fixture
def watcher(api, monkeypatch):
    import asyncio

    from launcher import dev

    watch = cloud.watch
    data = [result(8), result(9, video=False), result(10, score=-1)]
    saved = set()
    synced = []

    async def matches(event):
        assert event == "2026cur"
        return data

    async def replays(event):
        return set(saved)

    async def sync(event, rows):
        synced.extend(r["key"] for r in rows)

    api.app.state.refresh_watch_matches = sync
    monkeypatch.setattr(watch.tba, "get_event_matches", matches)
    monkeypatch.setattr(watch, "completed_replays", replays)
    monkeypatch.setattr(watch, "INTERVAL", 0)
    monkeypatch.setattr(dev, "check_calibration", lambda *args: None)

    def tick():
        asyncio.run(watch.poll(api.app, cloud.offers, cloud.enqueue))
        return api.get("/api/cloud/watch").json()

    return data, saved, synced, tick


def enable(api, **opts):
    body = {
        "event": "2026cur",
        "authorize": True,
        "offer": RATE,
        "budget_cents": 58,
        "minutes": 60,
        "hours": 24,
    }
    return api.post("/api/cloud/watch", json=body | opts)


def test_watch_requires_consent_and_uses_new_videos_only(api, watcher):
    data, _, synced, tick = watcher
    assert not tick()["enabled"]
    assert api.get("/api/cloud/watch/2026cur/preview").json()["eligible"] == [
        "2026cur_qm8"
    ]
    assert enable(api, authorize=False).status_code == 400
    assert enable(api, budget_cents=28).status_code == 400
    assert enable(api, event="../abc").status_code == 400
    assert enable(api, offer=RATE | {"rate": 0.01}).status_code == 409
    assert not runs.history()
    assert enable(api).json()["limit"] == 2
    assert enable(api).status_code == 409
    assert tick()["pending"] == []
    assert synced == ["2026cur_qm8"]
    data[1] = result(9)
    assert tick()["active"] == "2026cur_qm9"
    assert tick()["submitted"] == 1
    assert synced == ["2026cur_qm8", "2026cur_qm9"]
    job = runs.history()[0]
    assert job["watch"] == tick()["id"]
    assert job["analysis_mode"] == "standard" and not job["config"]["parallel_analysis"]
    assert job["config"]["tracking_backend"] == "sam3"
    assert "whole_match" not in job["config"]
    runs.save(job, stage="Complete", finished=1, session_cost=0.21)
    data[2] = result(10)
    data.append(result(11))
    assert tick()["active"] == "2026cur_qm10"
    assert tick()["reported"] == 0.21
    runs.save(runs.history()[0], stage="Complete", finished=1)
    assert not tick()["enabled"]
    assert len(runs.history()) == 2


def test_watch_backlog_skips_processed_and_waits_for_manual_queue(
    api, watcher, monkeypatch
):
    data, saved, _, tick = watcher
    data.extend([result(12), result(11)])
    saved.add("2026cur_qm8")
    manual = submit(api, 9).json()
    assert enable(api, backlog=True).is_success
    assert tick()["pending"] == ["2026cur_qm11", "2026cur_qm12"]
    assert len(runs.history()) == 1
    runs.save(manual, stage="Complete", finished=1)
    monkeypatch.setattr(cloud, "offers", lambda provider=None: [RATE | {"rate": 0.30}])
    assert "rate" in tick()["message"]
    assert len(runs.history()) == 1
    monkeypatch.setattr(cloud, "offers", lambda provider=None: [RATE])
    assert tick()["active"] == "2026cur_qm11"
    runs.save(runs.history()[0], stage="Failed", finished=1)
    assert not tick()["enabled"]
    assert len(runs.history()) == 2


@pytest.mark.parametrize("stop", ["disable", "expire"])
def test_watch_late_provider_response_cannot_spend(api, watcher, monkeypatch, stop):
    _, _, _, tick = watcher
    name = enable(api, backlog=True).json()["id"]

    def late(provider):
        p = cloud.watch.read()
        if stop == "disable":
            cloud.watch.disable(name)
        else:
            cloud.watch.write(p | {"expires": 1})
        return [RATE]

    monkeypatch.setattr(cloud, "offers", late)
    assert not tick()["enabled"]
    assert not runs.history()


def test_watch_bad_feed_is_safe_and_does_not_reveal_diagnostics(
    api, watcher, monkeypatch
):
    _, _, _, tick = watcher
    name = enable(api, backlog=True).json()["id"]

    async def outage(event):
        raise ValueError("sensitive credential detail")

    monkeypatch.setattr(cloud.watch.tba, "get_event_matches", outage)
    assert "Retrying" in tick()["message"]
    assert "sensitive" not in api.get("/api/cloud/watch/2026cur/preview").text
    assert not runs.history()
    assert api.post("/api/cloud/watch/stop", json={"id": name}).is_success
    assert not tick()["enabled"]


def test_watch_rejects_unreviewed_camera(api, watcher, monkeypatch):
    from launcher import dev

    def incomplete(*args):
        raise ValueError()

    monkeypatch.setattr(dev, "check_calibration", incomplete)
    assert enable(api).status_code == 409
    assert not cloud.watch.status()["enabled"]


@pytest.mark.parametrize("fail_transfer", [True, False])
def test_bootstrap_waits_for_verified_input(tmp_path, monkeypatch, fail_transfer):
    import sys

    root = tmp_path / "source"
    root.mkdir()
    files = {
        "frc/deploy/runpod/bootstrap.sh": "setup",
        "frc/web/cloud_watch.py": "application",
        "frc/data/teacher/models/frc_judge_e4b_v3.tar": "adapter",
        "frc/data/videos/test.mp4": "recording",
        "frc/models/detector.pt": "weights",
    }
    members = {}
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        members[name] = path
    paths = runs.stage_inputs(tmp_path, members)
    # Local SSH stand-in checks file ordering and only starts the scorer on
    # an explicit readiness message. Never contacts a real cloud account.
    remote = tmp_path / "ssh.py"
    remote.write_text("""
import os, sys, subprocess
from pathlib import Path
os.chdir(Path(__file__).parent)
cmd = sys.argv[-1]
if cmd.startswith("tar"):
    subprocess.run(["tar", "-xf", "-"], check=True)
elif "bootstrap.sh" in cmd:
    assert "--wait-for-inputs 3<&0 </dev/null" in cmd
    assert Path("frc/web/cloud_watch.py").exists()
    assert Path("frc/data/teacher/models/frc_judge_e4b_v3.tar").exists()
    Path("installing").touch()
    if sys.stdin.readline().strip() == "ready":
        assert Path("frc/data/videos/test.mp4").exists()
        assert Path("verified").exists()
        Path("started").touch()
else:
    raise AssertionError(cmd)
""")

    def send(ssh, bundle, update):
        import time

        for _ in range(100):
            if (tmp_path / "installing").exists():
                break
            time.sleep(0.02)
        assert (tmp_path / "installing").exists()
        assert not (tmp_path / "frc/models/detector.pt").exists()
        runs.upload_inputs(ssh, bundle[0])
        if fail_transfer:
            raise RuntimeError("Checksum mismatch")
        (tmp_path / "verified").touch()

    monkeypatch.setattr(runs, "send_inputs", send)
    args = ([sys.executable, str(remote)], (paths, None, "digest"), {}.update)
    if fail_transfer:
        with pytest.raises(RuntimeError, match="Checksum"):
            runs.setup(*args)
    else:
        runs.setup(*args)
    assert (tmp_path / "started").exists() is not fail_transfer


def test_lambda_both_entry_points_stay_on_selected_provider(api, watcher, monkeypatch):
    data, _, _, tick = watcher
    chosen = RATE | {
        "provider": "Lambda Cloud",
        "spot": False,
        "sku": "gpu_1x_a10",
        "gpu": "A10",
        "rate": 0.75,
    }

    def prices(name):
        assert name == "Lambda Cloud"
        return [chosen]

    monkeypatch.setattr(cloud, "offers", prices)
    manual = submit(api, offer=chosen).json()
    assert manual["offer"] == chosen
    runs.save(manual, stage="Complete", finished=1)
    assert enable(api, offer=chosen, budget_cents=200).is_success
    data[1] = result(9)
    assert tick()["active"] == "2026cur_qm9"
    assert runs.history()[0]["offer"] == chosen


def test_missing_lambda_key_does_not_disable_jarvis(api, monkeypatch):
    monkeypatch.setattr(cloud.lambda_cloud, "token", lambda: "")
    monkeypatch.setattr(provider.Jarvis, "rates", lambda: [RATE])
    assert api.get("/api/cloud/offers?provider=Jarvis%20Labs").json() == [RATE]
    missing = api.get("/api/cloud/offers?provider=Lambda%20Cloud")
    assert missing.status_code == 503 and "LAMBDA_API_KEY" in missing.json()["detail"]


@pytest.mark.parametrize("mode", ["batch", "parallel"])
def test_parallel_analysis_requires_explicit_opt_in(api, mode):
    assert submit(api).json()["config"]["parallel_analysis"] is False
    alongside = [runs.history()[0]["id"]]
    job = submit(api, 9, slots=1, alongside=alongside, analysis_mode=mode).json()
    assert job["analysis_mode"] == mode
    assert job["config"]["parallel_analysis"] == (mode == "parallel")


BLACKWELL = RATE | {"gpu": "RTX-PRO6000", "vram": 96, "rate": 1.15}


def test_benchmark_without_guard_never_queues_a_rental(
    api, monkeypatch, capsys, tmp_path
):
    import sys

    from deploy.runpod import benchmark_pool, jarvis_native

    monkeypatch.delenv("PARALLAX_JARVIS_GUARD_HOST", raising=False)
    monkeypatch.delenv("PARALLAX_JARVIS_GUARD_ARN", raising=False)
    monkeypatch.setattr(jarvis_native, "CONFIRMATION", tmp_path / "missing.json")
    offer = BLACKWELL | {"spot": False, "rate": 2.19, "available": 1}
    monkeypatch.setattr(provider.Jarvis, "rates", lambda **_: [offer])
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark_pool", "--vm", "--four", "--balanced", "--rent", "2.19"],
    )
    with pytest.raises(SystemExit) as stopped:
        benchmark_pool.main()
    assert stopped.value.code == 2
    assert "guard" in capsys.readouterr().err
    assert not runs.history()


@pytest.mark.parametrize("guard,minutes", [("native", 60), ("test-guard", 90)])
@pytest.mark.parametrize(
    "mode",
    [
        "--shared",
        "--balanced",
        "--predictive",
        "--adaptive",
        "--continuity",
        "--pipeline",
    ],
)
def test_benchmark_respects_guard_deadline(api, monkeypatch, guard, minutes, mode):
    import sys

    from deploy.runpod import benchmark_pool as bench

    offer = BLACKWELL | {"spot": False, "rate": 2.19, "available": 1}
    monkeypatch.setattr(provider.Jarvis, "rates", lambda **_: [offer])
    monkeypatch.setattr(bench.jarvis_guard, "guard_host", lambda: guard)
    monkeypatch.setattr(bench.dev.Store, "inputs", lambda self: {"TBA_API_KEY": "test"})
    monkeypatch.setenv("TBA_API_KEY", "test")
    monkeypatch.setattr(bench.dev, "request", lambda *args: {"enabled": False})
    monkeypatch.setattr(bench, "jl", lambda *args: [])
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark_pool", "--vm", "--four", mode, "--rent", "2.19"],
    )
    bench.main()
    (job,) = runs.history()
    assert job["minutes"] == minutes
    assert job["deadline"] - job["started"] == minutes * 60
    assert job["balanced"] and len(job["tasks"]) == 4
    assert job.get("shared_sam3", False) == (mode != "--balanced")
    assert job.get("predictive_sam3", False) == (
        mode in ("--predictive", "--adaptive", "--continuity", "--pipeline")
    )
    assert job.get("adaptive_sam3", False) == (
        mode in ("--adaptive", "--continuity", "--pipeline")
    )
    assert job.get("continuity", False) == (mode in ("--continuity", "--pipeline"))
    assert job.get("pipeline", False) == (mode == "--pipeline")
    assert job["config"]["sam3_frame_load_workers"] == 4
    assert job["config"]["tracking_backend"] == "sam3"
    assert job["config"]["whole_match"] is False


def test_pool_one_rental_reserves_all_matches(api, monkeypatch):
    monkeypatch.setattr(cloud, "offers", lambda provider=None: [BLACKWELL])
    launched = []
    monkeypatch.setattr(runs, "launch", launched.append)
    more = [f"2026cur_qm{i}" for i in range(9, 13)]
    group = submit(api, more=more, offer=BLACKWELL, workers=2).json()
    assert len(launched) == len(runs.history()) == 1
    assert runs.matches(group) == ["2026cur_qm8", *more]
    assert group["slots"] == 1 and group["workers"] == 2
    assert len({t["id"] for t in group["tasks"]}) == 5
    assert submit(api, 11, offer=BLACKWELL, alongside=[group["id"]]).status_code == 409
    assert (
        submit(
            api,
            13,
            offer=BLACKWELL,
            alongside=[group["id"]],
            slots=1,
            more=[f"2026cur_qm{i}" for i in range(14, 29)],
        ).status_code
        == 409
    )
    assert api.post("/api/cloud/jobs/" + group["id"] + "/stop", json={}).is_success
    assert (runs.BASE / group["id"] / "cancel").exists()


@pytest.mark.parametrize("workers", [True, -1, 0, 3, 4, "2", 1.5])
def test_pool_size_and_device_limits(api, monkeypatch, workers):
    more = ["2026cur_qm9"]
    assert submit(api, more=more, workers=2).status_code == 400
    monkeypatch.setattr(cloud, "offers", lambda provider=None: [BLACKWELL])
    assert submit(api, offer=BLACKWELL, more=more, workers=workers).status_code == 400
    assert (
        submit(api, offer=BLACKWELL, more=more, workers=2, slots=2).status_code == 400
    )
    assert not runs.history()


@pytest.mark.parametrize(
    "benchmark,fail", [(False, False), (True, False), (True, True)]
)
def test_pool_reuse_and_release_before_import(api, monkeypatch, benchmark, fail):
    from deploy.runpod import cloud_pool as pool

    monkeypatch.setattr(cloud, "offers", lambda provider=None: [BLACKWELL])
    keys = [f"2026cur_qm{i}" for i in range(8, 11 if benchmark else 13)]
    workers = 3 if benchmark else 2
    job = cloud.enqueue(
        keys, BLACKWELL, [BLACKWELL], 90, 1, {"workers": workers}, benchmark=benchmark
    )
    events = []
    active = set()

    class Fake:
        def __init__(self, *_):
            pass

        def create(self, update):
            events.append("create")
            return []

        def release(self, job, update):
            events.append("release")
            update(released=2)

    class Process:
        def __init__(self, task):
            self.task = task
            self.returncode = None
            self.delay = 2 if task["lane"] == 0 else 1

        def poll(self):
            self.delay -= 1
            if not self.delay:
                self.returncode = int(fail and self.task["lane"] == 1)
                active.remove(self.task["lane"])
            return self.returncode

    def launch(ssh, env, task, config):
        lane = task["lane"]
        assert lane not in active
        if benchmark and task["wave"] == 2 and lane == 0:
            assert not active and events.count("pull") == 2
        active.add(lane)
        events.append(("start", len(active)))
        return Process(task)

    def imported(task, parent):
        assert parent is job and "release" in events
        events.append("import")
        task["replay"] = task["id"]

    monkeypatch.setitem(runs.PROVIDERS, "Jarvis Labs", Fake)
    monkeypatch.setattr(runs, "prepare", lambda *_: None)
    monkeypatch.setattr(runs, "verify_download", lambda *_: None)
    monkeypatch.setattr(
        runs, "setup", lambda *a, **kw: events.append(("setup", kw["workers"]))
    )
    monkeypatch.setattr(pool, "launch_task", launch)
    monkeypatch.setattr(pool, "pull", lambda *a, **kw: events.append("pull"))
    monkeypatch.setattr(pool.time, "sleep", lambda *_: None)
    monkeypatch.setattr(runs, "import_result", imported)
    runs.work(job)
    assert events.count("create") == events.count("release") == 1
    assert events.count(("setup", workers)) == 1 and not active
    assert events.count("import") == events.count("pull") == (1 if fail else 5)
    assert job["stage"] == ("Failed" if fail else "Complete")
    if not fail:
        assert ("start", workers) in events
        if benchmark:
            assert [t["lane"] for t in job["tasks"]] == [0, 1, 0, 1, 2]
            assert [t["match"] for t in job["tasks"]] == [*keys[:2], keys[2], *keys[:2]]


@pytest.mark.parametrize("balanced", [True, False])
def test_isolated_scorers_share_only_read_only_assets(tmp_path, balanced):
    import os

    root = tmp_path / "frc"
    for folder in [
        "data/videos",
        "deploy/runpod",
        "web/replays",
        ".venv",
        ".venv-gemma4",
        "models",
        "runs",
    ]:
        (root / folder).mkdir(parents=True)
    (root / "profile.env").write_text("JUDGE_PHASE_EXCLUSIVE=0\n")
    (root / "frc_scorer.db").write_text("empty")
    (root / "deploy/runpod/serve.sh").write_text(
        'echo "${FRC_TORCH_THREADS:-unset} ${OMP_NUM_THREADS:-unset} ${OMP_WAIT_POLICY:-unset}" >&2\n'
        'echo "${FRC_APP:-$PWD} ${FRC_PORT:-8004}"\n'
    )
    fake = tmp_path / "nvidia-smi"
    fake.write_text(
        "#!/bin/bash\necho 'NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887'\n"
    )
    fake.chmod(0o700)
    script = (
        (runs.ROOT / "deploy/runpod/start_pool.sh")
        .read_text()
        .replace("/home/", str(tmp_path) + "/")
    )
    result = subprocess.run(
        ["bash", "-c", script, "pool", "4", *(["--balanced"] if balanced else [])],
        check=True,
        capture_output=True,
        text=True,
        env={"PATH": str(tmp_path) + ":" + os.environ["PATH"]},
    )
    expected = "1 1 PASSIVE" if balanced else "unset unset unset"
    assert result.stderr.splitlines().count(expected) == 4
    assert result.stdout.splitlines()[1:] == [
        f"{root} 8004",
        f"{root}-1 8005",
        f"{root}-2 8006",
        f"{root}-3 8007",
    ]
    for index in (1, 2, 3):
        lane = tmp_path / f"frc-{index}"
        assert (lane / "data/videos").samefile(root / "data/videos")
        assert not (lane / "web/replays").samefile(root / "web/replays")
        assert not (lane / "frc_scorer.db").samefile(root / "frc_scorer.db")


def test_balanced_loaders_only_for_explicit_four_way_benchmark(api, monkeypatch):
    from deploy.runpod.benchmark_pool import FOUR_KEYS

    monkeypatch.setattr(cloud, "dispatch", lambda rates: None)
    for enabled in (True, False):
        job = cloud.enqueue(
            FOUR_KEYS,
            BLACKWELL,
            [BLACKWELL],
            90,
            1,
            {"workers": 4, "balanced": enabled},
            benchmark=True,
        )
        assert job.get("balanced", False) is enabled
        assert job["config"].get("sam3_frame_load_workers") == (4 if enabled else None)


def test_four_worker_benchmark_runs_only_one_wave():
    from deploy.runpod import benchmark_pool, cloud_pool

    keys = benchmark_pool.FOUR_KEYS
    tasks = cloud_pool.plan("trial", keys, 4, benchmark=True)
    assert [t["match"] for t in tasks] == keys
    assert {t["wave"] for t in tasks} == {1}
    assert len({t["id"] for t in tasks}) == 4
    with pytest.raises(ValueError):
        cloud_pool.plan("trial", keys, 4)
    with pytest.raises(ValueError):
        cloud_pool.plan("trial", keys[:3] + keys[:1], 4, benchmark=True)


def test_shared_sam3_batching_counts_images_and_calls():
    from deploy.runpod.benchmark_pool import batching_stats

    stats = batching_stats({"1": 2, "2": 1, "3": 2, "4": 1})
    assert stats["calls"] == 6 and stats["images"] == 14
    assert stats["mean_batch"] == 14 / 6
    assert stats["batched_fraction"] == 12 / 14
    for invalid in (None, {}, {"2": 0}, {"5": 1}):
        with pytest.raises(ValueError):
            batching_stats(invalid)


def test_benchmark_counts_shared_wall_time_once():
    from deploy.runpod.benchmark_pool import summarize

    a = {"start": 20, "seconds": 900, "peak_mib": 21000}
    b = {"start": 25, "seconds": 800, "peak_mib": 23000}
    result = summarize([a, b], 1.2)
    assert result["time_to_all_labels_s"] == 900
    assert result["concurrent_s"] == 800
    assert result["matches_per_hour"] == 8
    assert result["processing_usd_per_match"] == 0.15
    assert result["peak_gpu_mib"] == 23000
    with pytest.raises(ValueError, match="concurrent"):
        summarize([a, b | {"start": 920}], 1.2)


def test_vm_launch_rechecks_vm_offer_and_binds_temporary_key(monkeypatch, tmp_path):
    offer = BLACKWELL | {"workload_type": "vm", "spot": False, "rate": 2.19}
    job = {"offer": offer, "id": "test-worker", "deadline": 1234567890}
    armed = []
    monkeypatch.setattr(provider.jarvis_guard, "guard_host", lambda: "test-guard")
    monkeypatch.setattr(provider.jarvis_guard, "arm", lambda *args: armed.append(args))
    machine = {
        "machine_id": 123,
        "name": job["id"],
        "gpu_type": offer["gpu"],
        "is_spot": False,
        "status": "Running",
        "ssh_command": "ssh cloud@192.0.2.3",
    }
    created = []

    def fake(*args):
        if args[0] == "ssh-key":
            return None
        if args == ("status",):
            return {"currency": "USD"}
        if args == ("gpus",):
            return [
                {
                    "workload_type": "vm",
                    "region": offer["region"],
                    "gpu_type": offer["gpu"],
                    "effective_num_free_devices": 1,
                    "spot_num_free_devices": 0,
                    "price_per_hour": 2.19,
                    "ram_per_gpu": 160,
                    "cpus_per_gpu": 28,
                    "vram": "96",
                }
            ]
        if args[0] == "create":
            assert armed == [("test-guard", job["id"], job["deadline"])]
            created.append(args)
            return machine
        if args == ("get", 123):
            return machine
        raise AssertionError(args)

    monkeypatch.setattr(provider, "jl", fake)
    worker = provider.Jarvis(job, tmp_path)
    monkeypatch.setattr(worker, "generate_key", lambda update: None)
    monkeypatch.setattr(worker, "connect", lambda h: h)
    assert worker.create(job.update) == "cloud@192.0.2.3"
    assert len(created) == 1 and "--vm" in created[0] and "--spot" not in created[0]
    assert not worker.rates()
    job["offer"]["rate"] = 2.00
    with pytest.raises(ValueError, match="expired"):
        worker.create(job.update)
    assert len(created) == 1
    assert len(armed) == 1


def test_benchmark_only_overlaps_named_independent_machine():
    from deploy.runpod.benchmark_pool import rental_slots

    running = {
        "id": "other",
        "machine": 100,
        "offer": RATE,
        "match": "2026cur_qm8",
        "stage": "Tracking robots and analyzing commentary",
    }
    assert rental_slots([], None) == 1
    assert rental_slots([running], "other") == 2
    assert rental_slots([running | {"match": "2026hop_qm1"}], "other") == 2
    for opt in (None, "different"):
        assert rental_slots([running], opt) == 0
    for field in [
        {"offer": BLACKWELL},
        {"machine": None},
        {"stage": "Waiting"},
        {"stage": "Cleanup required"},
        {"watch": "watch-1"},
    ]:
        assert rental_slots([running | field], "other") == 0
    assert rental_slots([running, running], "other") == 0


def test_last_reservation_survives_preparation(api, watcher):
    _, _, _, tick = watcher
    assert enable(api, budget_cents=29, backlog=True).json()["limit"] == 1
    assert tick()["submitted"] == 1
    assert tick()["enabled"] and tick()["remaining_cents"] == 0
    runs.save(runs.history()[0], stage="Complete", session_cost=0.10)
    assert not tick()["enabled"] and len(runs.history()) == 1


def test_watch_expensive_run_cannot_use_prior_savings(api, watcher):
    data, _, _, tick = watcher
    data.extend([result(11), result(12)])
    assert enable(api, budget_cents=87, backlog=True).is_success
    tick()
    runs.save(runs.history()[0], stage="Complete", session_cost=0.01)
    tick()
    runs.save(runs.history()[0], stage="Complete", session_cost=0.30)
    policy = tick()
    assert not policy["enabled"] and policy["remaining_cents"] == 28
    assert len(runs.history()) == 2


def test_expire_even_when_provider_unavailable(api, monkeypatch):
    first = submit(api, more=["2026cur_qm9"]).json()
    second = runs.history()[0]
    runs.save(second, expires=1)
    monkeypatch.setattr(cloud, "offers", lambda *_: pytest.fail("no lookup needed"))
    cloud.tick()
    assert runs.history()[0]["failed_at"] == "Queue approval expired"
    assert runs.history()[1]["id"] == first["id"]


def test_native_timer_rejected_before_submission(api, watcher, monkeypatch):
    monkeypatch.setattr(provider.jarvis_guard, "guard_host", lambda: "native")
    assert submit(api, minutes=90).status_code == 409
    assert enable(api, minutes=90, budget_cents=500).status_code == 409
    assert not runs.history() and not cloud.watch.status()["enabled"]


def test_completed_during_lookup_cannot_rent(api, watcher, monkeypatch):
    _, saved, _, tick = watcher
    assert enable(api, backlog=True).is_success

    def prices(*args):
        saved.add("2026cur_qm8")
        return [RATE]

    monkeypatch.setattr(cloud, "offers", prices)
    assert tick()["pending"] == []
    assert not runs.history()


def test_stop_during_key_setup_never_posts(api, watcher, monkeypatch):
    _, _, _, tick = watcher
    name = enable(api, backlog=True).json()["id"]
    tick()
    actions = []

    class SlowProvider:
        def __init__(self, *args):
            pass

        def create(self, update):
            update(key_pending=True)
            cloud.watch.disable(name)
            update(rental_start=1)
            pytest.fail("unexpected paid POST")

        def release(self, job, update):
            assert job["key_pending"] and not job.get("rental_start")
            actions.append("key cleanup")
            update(key_pending=False)

    monkeypatch.setitem(runs.PROVIDERS, "Jarvis Labs", SlowProvider)
    monkeypatch.setattr(runs, "prepare", lambda *_: None)
    monkeypatch.setattr(runs, "verify_download", lambda *_: None)
    runs.work(runs.history()[0])
    assert actions == ["key cleanup"]
    assert runs.history()[0]["stage"] == "Cancelled"


def test_malformed_feed_does_not_hide_usable_matches(api, watcher):
    data, _, _, _ = watcher
    data.extend(
        [
            None,
            {},
            result(14) | {"alliances": None},
            result(15) | {"videos": None},
            result(16),
        ]
    )
    preview = api.get("/api/cloud/watch/2026cur/preview").json()
    assert preview["eligible"] == ["2026cur_qm8", "2026cur_qm16"]
    assert preview["waiting_video"] == ["2026cur_qm15", "2026cur_qm9"]


@pytest.mark.parametrize("remains", [True, False])
def test_lambda_cleanup_needs_confirmed_key_removal(monkeypatch, tmp_path, remains):
    lc = cloud.lambda_cloud
    name = "frc-0123456789abcdef"
    key = tmp_path / "identity"
    key.touch()
    key.with_suffix(".pub").write_text("ssh-ed25519 test")
    row = {"name": name, "id": "a" * 32, "public_key": "ssh-ed25519 test"}
    state = {"id": name, "key_pending": True, "lambda_key": row["id"]}
    keys = [row]

    def request(method, path):
        if method == "DELETE":
            assert path == "/ssh-keys/" + row["id"]
            if not remains:
                keys.clear()
        else:
            assert (method, path) == ("GET", "/ssh-keys")
            return {"data": list(keys)}

    monkeypatch.setattr(lc, "request", request)
    if remains:
        with pytest.raises(RuntimeError, match="pending"):
            lc.release(state, key, state.update)
        assert state["key_pending"] and key.exists()
    else:
        lc.release(state, key, state.update)
        assert not state["key_pending"] and not key.exists()


def test_late_poll_after_restart_cannot_duplicate_job(api, watcher):
    _, _, _, tick = watcher
    name = enable(api, backlog=True).json()["id"]
    assert tick()["submitted"] == 1
    runs.save(runs.history()[0], stage="Complete", finished=1)
    cloud.watch.finish_check(name, {"pending": ["2026cur_qm8"]}, cloud.enqueue, [RATE])
    assert len(runs.history()) == 1


def test_partial_pool_results_exclude_only_imported_matches(api, watcher):
    data, _, _, _ = watcher
    data[1] = result(9)
    assert submit(api, offer=RATE, minutes=60).is_success
    job = runs.history()[0]
    runs.save(
        job,
        stage="Failed",
        tasks=[{"match": "2026cur_qm8", "replay": "valid"}, {"match": "2026cur_qm9"}],
    )
    assert api.get("/api/cloud/watch/2026cur/preview").json()["eligible"] == [
        "2026cur_qm9"
    ]


def test_cloud_origin_is_loopback_and_uses_scorer_port(monkeypatch, api, watcher):
    from launcher import dev

    monkeypatch.delenv("FRC_PORT", raising=False)
    assert runs.scorer_url() == "http://127.0.0.1:8004"
    monkeypatch.setenv("FRC_HOST", "0.0.0.0")
    monkeypatch.setenv("FRC_PORT", "17321")
    called = []

    def check(base, event):
        called.append((base, event))

    monkeypatch.setattr(dev, "check_calibration", check)
    assert enable(api).is_success
    assert called == [("http://127.0.0.1:17321", "2026cur")]
    for bad in ("-1", "123/path", "65536", "0"):
        monkeypatch.setenv("FRC_PORT", bad)
        with pytest.raises(ValueError):
            runs.scorer_url()


def test_bundle_blocks_missing_files_and_lfs_pointers(tmp_path):
    real = tmp_path / "hydrated"
    real.write_bytes(b"x" * 4096)
    pointer = tmp_path / "pointer"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\n")
    members = {"frc/" + rel: real for rel in runs.CLOUD_WEIGHTS}
    with pytest.raises(ValueError, match="runtime file"):
        runs.check_bundle(members, real)
    with pytest.raises(ValueError, match="SAM 3"):
        runs.check_bundle(members, pointer)
    for rel in (
        "runs/train/det_v5_yolo26l_1280/weights/best.pt",
        "runs/train/det_v5_rtdetrl_1024/weights/best.pt",
        "data/teacher/models/frc_judge_e4b_v3.tar",
        "models/fuel_yolo26s.pt",
        "models/fuel_launch_net.pt",
    ):
        key = "frc/" + rel
        assert key in members
        for missing in [None, pointer]:
            with pytest.raises(ValueError, match="unhydrated model"):
                runs.check_bundle(members | {key: missing}, real)


def test_swarm_import_uses_isolated_scorer_port(monkeypatch):
    import os
    import sys

    response = subprocess.check_output(
        [sys.executable, "-c", "import swarm; print(swarm.LOCAL_APP)"],
        cwd=runs.ROOT / "deploy/runpod",
        env={**os.environ, "FRC_PORT": "17321"},
        text=True,
    )
    assert response.strip() == "http://127.0.0.1:17321"


def test_vm_quote_stays_pinned_in_manual_queue_and_watch(api, watcher, monkeypatch):
    offer = RATE | {"workload_type": "vm", "spot": False, "rate": 0.44}
    inventory = []

    def prices(*, vm=False):
        inventory.append(vm)
        return [offer] if vm else [RATE]

    monkeypatch.setattr(provider.Jarvis, "rates", prices)
    monkeypatch.setattr(
        cloud,
        "offers",
        next(r.endpoint for r in cloud.router.routes if r.path.endswith("/offers")),
    )
    assert api.get("/api/cloud/offers?provider=Jarvis%20Labs&vm=true").json() == [offer]
    assert (
        api.get("/api/cloud/offers?provider=Lambda%20Cloud&vm=true").status_code == 400
    )
    first = submit(api, offer=offer, more=["2026cur_qm12"], slots=1).json()
    runs.save(first, stage="Complete")
    cloud.tick()
    second = next(j for j in runs.history() if j["match"] == "2026cur_qm12")
    assert second["stage"] == "Queued" and second["offer"] == offer
    runs.save(second, stage="Complete")
    data, _, _, tick = watcher
    assert enable(api, offer=offer).is_success
    data[1] = result(9)
    assert tick()["active"] == "2026cur_qm9"
    assert runs.history()[0]["offer"] == offer
    assert len(inventory) == 5 and all(inventory)


@pytest.mark.parametrize("route", ["jobs", "watch"])
def test_durable_concurrent_approval(api, watcher, monkeypatch, route):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    # Force two independent ASGI requests past initial receipt lookup.
    gate = Barrier(2, timeout=5)
    launches = []
    monkeypatch.setattr(runs, "launch", lambda job: launches.append(job["id"]))

    def simultaneous(provider):
        gate.wait()
        return [RATE]

    monkeypatch.setattr(cloud, "offers", simultaneous)
    api.headers["Idempotency-Key"] = "same-request"

    def post():
        if route == "jobs":
            return submit(api, more=["2026cur_qm9"])
        return enable(api, expected_watch_id=None)

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = [task.result() for task in [pool.submit(post), pool.submit(post)]]
    assert all(r.status_code == 200 for r in responses)
    original = responses[0].json()["id"]
    assert responses[1].json()["id"] == original
    if route == "jobs":
        assert launches == [original] and len(runs.history()) == 2
        assert submit(api, auto=True).status_code == 409
        assert enable(api).status_code == 409
        job = next(j for j in runs.history() if j["id"] == original)
        runs.save(job, stage="Cancelled")
    else:
        assert enable(api, backlog=True, expected_watch_id=None).status_code == 409
        assert submit(api).status_code == 409
        assert api.post("/api/cloud/watch/stop", json={"id": original}).is_success

    # A fresh FastAPI instance, no in-memory cache or current inventory.
    monkeypatch.setattr(cloud, "offers", lambda *_: pytest.fail("rechecked provider"))
    app = FastAPI()
    app.include_router(cloud.router)
    api = TestClient(
        app,
        base_url="http://localhost:8004",
        client=("127.0.0.1", 12345),
        headers=dict(api.headers),
    )
    retry = post().json()
    assert retry["id"] == original
    if route == "jobs":
        assert retry["stage"] == "Cancelled" and len(runs.history()) == 2
    else:
        assert not retry["enabled"]


def test_expired_and_replaced_approval(api, watcher):
    api.headers["Idempotency-Key"] = "one"
    before = enable(api, expected_watch_id=None).json()
    cloud.watch.write(dict(cloud.watch.read(), expires=1))
    expired = enable(api, expected_watch_id=None).json()
    assert not expired["enabled"] and expired["id"] == before["id"]
    api.headers["Idempotency-Key"] = "two"
    assert enable(api, expected_watch_id=None).status_code == 409
    after = enable(api, expected_watch_id=before["id"]).json()
    assert after["enabled"] and after["id"] != before["id"]
    assert (
        api.post("/api/cloud/watch/stop", json={"id": before["id"]}).status_code == 409
    )
    api.headers["Idempotency-Key"] = "one"
    assert enable(api, expected_watch_id=None).status_code == 409
    assert cloud.watch.read()["id"] == after["id"]


def test_watch_changes_during_inventory(api, watcher, monkeypatch):
    def replace(provider):
        cloud.watch.write(
            {
                "budget_cents": 58,
                "enabled": False,
                "id": "new",
                "message": "Stopped by operator",
            }
        )
        return [RATE]

    monkeypatch.setattr(cloud, "offers", replace)
    assert enable(api).status_code == 409
    assert not cloud.watch.read()["enabled"]


def test_timeout_capabilities(api, monkeypatch):
    url = "/api/cloud/timeouts"

    def get(provider="Jarvis Labs"):
        return api.get(url, params={"provider": provider}).json()

    assert get() == {
        "guard": "external",
        "jobs": [45, 60, 90, 120],
        "watch": [60, 90, 120],
    }
    monkeypatch.setattr(cloud.watch.jarvis_guard, "guard_host", lambda: "native")
    assert get() == {"guard": "native", "jobs": [45, 60], "watch": [60]}
    assert get("Lambda Cloud")["watch"] == [60, 90, 120]

    def unavailable():
        raise ValueError("private")

    monkeypatch.setattr(cloud.watch.jarvis_guard, "guard_host", unavailable)
    assert get() == {"guard": "unconfigured", "jobs": [], "watch": []}
    assert submit(api).status_code == 409
    assert api.get(url, params={"provider": "other"}).status_code == 400
    api.headers["Idempotency-Key"] = "../bad"
    assert submit(api).status_code == 400


def test_different_keys_racing_watch_generation(api, watcher, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    gate = Barrier(2, timeout=5)

    def concurrent(provider):
        gate.wait()
        return [RATE]

    monkeypatch.setattr(cloud, "offers", concurrent)

    def request(key):
        return api.post(
            "/api/cloud/watch",
            headers={"Idempotency-Key": key},
            json={
                "expected_watch_id": None,
                "authorize": True,
                "event": "2026cur",
                "minutes": 60,
                "hours": 24,
                "offer": RATE,
                "budget_cents": 58,
            },
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(request, ["a", "b"]))
    assert sorted(r.status_code for r in results) == [200, 409]
    assert (
        next(r.json()["id"] for r in results if r.is_success)
        == cloud.watch.read()["id"]
    )


def test_interrupted_receipt_never_creates_replacement(api, monkeypatch):
    api.headers["Idempotency-Key"] = "interrupted"
    with monkeypatch.context() as patch:

        def fail_save(job):
            raise OSError("simulated interrupted publication")

        patch.setattr(runs, "save", fail_save)
        with pytest.raises(OSError, match="interrupted"):
            submit(api)
    assert submit(api).status_code == 409
    assert not runs.history()


def test_preflight_local_only(api, monkeypatch, tmp_path):
    import huggingface_hub

    endpoint = "/api/cloud/model-preflight"
    monkeypatch.setattr(runs, "ROOT", tmp_path)
    monkeypatch.setattr(runs, "model_url", lambda *_: pytest.fail("signed a download"))
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda *a, **k: pytest.fail("download")
    )
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *_: None)
    monkeypatch.delenv("SAM3_CHECKPOINT", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "true")
    assert api.get(endpoint).json()["blocked"] == ["weights", "checkpoint"]
    for rel in runs.CLOUD_WEIGHTS:
        weight = tmp_path / rel
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(bytes(4096))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    assert api.get(endpoint).json()["blocked"] == []
    assert not api.get(endpoint).json()["cache_ready"]
    for detector in ("det_v5_yolo26l_1280", "det_v5_rtdetrl_1024"):
        weight = tmp_path / "runs/train" / detector / "weights/best.pt"
        weight.write_text("version https://git-lfs.github.com/spec/v1\n")
        assert api.get(endpoint).json()["blocked"] == ["weights"]
        weight.write_bytes(bytes(4096))
    secret = tmp_path / "never-return-path.pt"
    monkeypatch.setenv("SAM3_CHECKPOINT", str(secret))
    result = api.get(endpoint)
    assert result.json()["blocked"] == ["checkpoint"]
    assert "never-return" not in result.text
    secret.write_bytes(bytes(8192))
    monkeypatch.setenv("HF_HUB_OFFLINE", "YES")
    ready = api.get(endpoint).json()
    assert ready["blocked"] == [] and ready["offline"] and ready["cache_ready"]
    assert ready["checkpoint_bytes"] == 8192
    assert ready["weights_bytes"] == 4096 * len(runs.CLOUD_WEIGHTS)
    monkeypatch.delenv("SAM3_CHECKPOINT")
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo, name: str(secret) if name == "sam3.pt" else None,
    )
    assert api.get(endpoint).json()["blocked"] == ["checkpoint"]
    assert not runs.history()


@pytest.mark.parametrize(
    "outcome",
    ["partial", "full", "digest", "size", "bytes", "redirect", "error", "host"],
)
def test_sam3_probe(tmp_path, monkeypatch, outcome):
    from types import SimpleNamespace

    import huggingface_hub

    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"a" * 70000)
    metadata = SimpleNamespace(
        etag="old" if outcome == "digest" else "expected",
        location="https://cdn.hf.co/file?secret-token"
        if outcome != "host"
        else "https://other.test/file?secret-token",
    )
    monkeypatch.setattr(
        huggingface_hub, "get_hf_file_metadata", lambda *a, **kw: metadata
    )
    packets = []

    class CDN:
        def __init__(self, host, timeout):
            assert host == "cdn.hf.co" and timeout == 8

        def request(self, method, path, headers):
            packets.append((method, headers))
            assert path == "/file?secret-token"
            if outcome == "error":
                raise OSError(path)

        def getresponse(self):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def close(self):
            pass

        status = 200 if outcome == "full" else 302 if outcome == "redirect" else 206

        def getheader(self, key):
            if key == "Content-Length":
                return "70000"
            return "bytes 0-65535/70001" if outcome == "size" else "bytes 0-65535/70000"

        def read(self, n):
            assert n == 65536
            return (b"b" if outcome == "bytes" else b"a") * n

    monkeypatch.setattr(runs.http.client, "HTTPSConnection", CDN)
    updates = {}
    inputs = ([], checkpoint, "expected")
    if outcome in {"partial", "full"}:
        assert (
            runs.verify_download(inputs, False, updates.update)[3] == metadata.location
        )
        assert updates["sam3_probe"] == "verified"
    else:
        with pytest.raises(RuntimeError, match="unavailable") as caught:
            runs.verify_download(inputs, False, updates.update)
        assert "secret-token" not in str(caught.value)
        assert updates["sam3_probe"] == "unavailable"
    assert "secret-token" not in str(updates)
    if outcome in {"digest", "host"}:
        assert not packets
    else:
        assert packets == [
            ("GET", {"Range": "bytes=0-65535", "Accept-Encoding": "identity"})
        ]


@pytest.mark.parametrize("code", [22, 28, 90, 255, 17])
def test_cdn_failure_only_reports_safe_diagnostic(tmp_path, monkeypatch, code):
    import sys

    def local_child(ssh, command):
        assert "private-fixture" not in command
        assert "--max-time 900" in command and "--speed-time 60" in command
        assert "--retry 2" in command and "sha256sum --check" in command
        return [
            sys.executable,
            "-c",
            (
                "import sys; assert b'private-fixture' in "
                f"sys.stdin.buffer.read(); sys.exit({code})"
            ),
        ]

    monkeypatch.setattr(runs, "remote_cmd", local_child)
    status = {}
    inputs = (
        [],
        tmp_path / "unused",
        "digest",
        "https://cdn.hf.co/file?private-fixture",
        False,
    )
    with pytest.raises(RuntimeError, match="fallback not approved"):
        runs.send_inputs([], inputs, status.update)
    assert status["stage"] == "Remote SAM 3 download failed"
    assert status["sam3_download_error"] == runs.CDN_ERRORS.get(
        code, "Remote model download failed."
    )
    assert "private-fixture" not in str(status)


@pytest.mark.parametrize("outcome", ["timeout", "checksum", "cancel"])
def test_local_upload_failure_reaps_ssh(tmp_path, monkeypatch, outcome):
    import sys

    checkpoint = tmp_path / "model"
    checkpoint.write_bytes(b"test" * 1024)
    children = []
    popen = subprocess.Popen

    def launch(*args, **kwargs):
        child = popen(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(runs.subprocess, "Popen", launch)
    monkeypatch.setattr(runs, "LOCAL_UPLOAD_TIMEOUT", 0.15)
    script = (
        "import sys; sys.stdin.buffer.read();sys.exit(1)"
        if outcome == "checksum"
        else "import time;time.sleep(20)"
    )
    monkeypatch.setattr(runs, "remote_cmd", lambda *_: [sys.executable, "-c", script])
    job = {}

    def update(**fields):
        job.update(fields)
        if outcome == "cancel" and fields.get("sam3_mbps") is not None:
            raise runs.Stopped()

    with pytest.raises(
        {"timeout": TimeoutError, "checksum": RuntimeError, "cancel": runs.Stopped}[
            outcome
        ]
    ):
        runs.upload_checkpoint([], checkpoint, "", update)
    assert not job["sam3_verified"]
    assert len(children) == 1 and children[0].poll() is not None


def test_scorer_progress_scales_and_stale_polls(monkeypatch):
    import json

    from deploy.runpod import cloud_pool as pool

    task = {"id": "match-task", "match": "2026cur_qm8"}
    info = {
        "match_key": task["match"],
        "status": "running",
        "progress": 97.5,
        "message": "[SAM3] View 'main': tracking frame 1500/1600...",
        "updated_at": 123,
    }
    monkeypatch.setattr(
        pool.subprocess,
        "check_output",
        lambda *a, **kw: json.dumps(info).encode() + b"\0",
    )
    active = {0: (task, None)}
    pool.poll([], active)
    assert task["progress"] == 97 and task["phase"] == "Tracking pipeline"
    info.update(
        progress=55,
        message="Starting local Gemma 4 FRC Judge for bumper & lineup reads…",
        updated_at=124,
    )
    pool.poll([], active)
    assert task["progress"] is None and "Reader startup" in task["phase"]
    previous = task["progress_seen"]
    pool.poll([], active)
    assert task["progress_seen"] == previous and not task["poll_failed"]
    info["match_key"] = "other"
    pool.poll([], active)
    assert task["poll_failed"] and task["progress_seen"] == previous
    info.update(
        match_key=task["match"], status="finalizing", ws_status="closed", progress=100
    )
    pool.poll([], active)
    assert task["progress"] is None and "waiting for replay" in task["phase"]
    info.update(status="done")
    pool.poll([], active)
    assert task["phase"] == "Replay ready on GPU" and task["progress"] is None
    info.update(status="running", message="arbitrary private log", progress=55)
    pool.poll([], active)
    assert task["phase"] == "Processing" and "private" not in str(task)

    def failed(*args, **kwargs):
        raise subprocess.TimeoutExpired([], 10)

    monkeypatch.setattr(pool.subprocess, "check_output", failed)
    pool.poll([], active)
    assert task["poll_failed"]


@pytest.mark.parametrize(
    ("record", "hint"),
    [
        ('{"error":"submit failed: invalid load key private-data"}', "Git LFS"),
        ('{"error":"submit failed: private-data"}', "video submission"),
        ('{"error":"CUDA out of memory private-data"}', "VRAM"),
        ('{"status":"done"}', "could not be verified"),
        ("private-data", "stopped"),
        (None, "stopped"),
    ],
)
def test_fast_failure_reports_only_safe_diagnostics(monkeypatch, record, hint):
    import sys

    def read(*args, **kwargs):
        if record is None:
            raise subprocess.TimeoutExpired("private-data", 10)
        return record

    monkeypatch.setattr(
        runs, "remote_cmd", lambda *_: [sys.executable, "-c", "raise SystemExit(1)"]
    )
    monkeypatch.setattr(runs.subprocess, "check_output", read)
    job = {"match": "2026cur_qm8", "id": "test", "config": {}}
    with pytest.raises(RuntimeError, match="Remote scorer failed"):
        runs.process_one(job, [], job.update)
    assert hint in job["scorer_error"]
    assert "private-data" not in str(job)


def test_single_monitor_preserves_phase_on_missing_poll(monkeypatch):
    import json

    job = {"match": "2026cur_qm8", "id": "test", "config": {}}
    updates = []

    def update(**fields):
        job.update(fields)
        updates.append(dict(job))

    class Remote:
        returncode = 0
        count = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def poll(self):
            return None if self.count < 4 else 0

        def wait(self, timeout=None):
            self.count += 1
            raise subprocess.TimeoutExpired([], 15)

    records = iter(
        [
            json.dumps(
                {
                    "match_key": job["match"],
                    "message": "[SAM3] View 'main': tracking frame 97/100",
                    "progress": 97,
                }
            ),
            json.dumps(
                {
                    "match_key": job["match"],
                    "message": "Starting vLLM reader for the analysis phase",
                    "progress": 55,
                }
            ),
            "malformed",
            json.dumps(
                {"match_key": job["match"], "status": "finalizing", "progress": 100}
            ),
        ]
    )
    monkeypatch.setattr(runs, "setup", lambda *a, **kw: None)
    monkeypatch.setattr(runs, "pull", lambda *a: None)
    monkeypatch.setattr(runs.subprocess, "Popen", lambda *a, **kw: Remote())
    monkeypatch.setattr(runs.subprocess, "check_output", lambda *a, **kw: next(records))
    runs.process(job, [], None, update)
    assert updates[1]["progress"] == 97 and updates[2]["progress"] is None
    assert updates[3]["poll_failed"] and updates[3]["phase"] == updates[2]["phase"]
    assert (
        updates[4]["phase"] == "Waiting for final labels and replay"
        and not updates[4]["poll_failed"]
    )
    assert updates[-1]["stage"].startswith("Retrieving replay")


def test_watch_worker_transient_feed_error_is_retryable(
    api, watcher, monkeypatch, tmp_path
):
    import httpx

    async def unavailable(*args, **kwargs):
        raise httpx.ReadTimeout("offline")

    monkeypatch.setattr(runs, "roster", unavailable)
    with pytest.raises(runs.VideoPending):
        runs.prepare({"watch": "w", "match": "2026cur_qm8"}, tmp_path)

    async def denied(*args, **kwargs):
        raise httpx.HTTPStatusError(
            "denied",
            request=httpx.Request("GET", "https://example.invalid"),
            response=httpx.Response(403),
        )

    monkeypatch.setattr(runs, "roster", denied)
    with pytest.raises(httpx.HTTPStatusError):
        runs.prepare({"watch": "w", "match": "2026cur_qm8"}, tmp_path)


@pytest.mark.parametrize("published", ["Complete", "Waiting", "Provisioning GPU"])
def test_restart_uses_worker_state_after_lock(api, monkeypatch, published):
    assert submit(api).is_success
    queued = runs.history()[0]
    assert queued["stage"] == "Queued"
    # The old process committed a result or a changed stage between listing the
    # queue and the new process acquiring the worker lock.
    runs.save(dict(queued), stage=published)
    launched = []
    monkeypatch.setattr(cloud, "jobs", lambda: [queued])
    monkeypatch.setattr(runs, "launch", lambda j: launched.append(j["stage"]))
    cloud.recover()
    assert runs.history()[0]["stage"] == published
    assert launched == ([published] if published == "Provisioning GPU" else [])


@pytest.mark.parametrize("slots", [True, 0, 3, -1, "2", None, 1.5])
def test_watch_rejects_unapproved_concurrency(api, watcher, slots):
    assert enable(api, slots=slots).status_code == 400
    assert not cloud.watch.status()["enabled"] and not runs.history()


def test_watch_recovered_cleanup_never_reopens_approval(api, watcher):
    data, _, _, tick = watcher
    assert enable(api, backlog=True).is_success
    assert tick()["submitted"] == 1
    job = runs.history()[0]
    runs.save(job, stage="Cleanup required", key_pending=True)
    stopped = tick()
    assert not stopped["enabled"] and stopped["failed"] == 1
    runs.save(job, stage="Complete", failed_at="Cleanup required", released=1234)
    assert tick()["message"] == stopped["message"]  # Key still pending.
    runs.save(job, key_pending=False)
    data.append(result(11))
    recovered = tick()
    assert "Cleanup recovered" in recovered["message"]
    assert recovered["completed"] == 1 and not recovered["failed"]
    assert not recovered["enabled"] and recovered["submitted"] == 1
    assert cloud.watch.read()["message"] == stopped["message"]


def test_watch_two_slots_requires_room_and_fresh_capacity(api, watcher, monkeypatch):
    data, _, _, tick = watcher
    data.extend([result(11), result(12)])
    assert enable(api, slots=2, budget_cents=57).status_code == 400
    assert enable(api, slots=2, backlog=True).is_success
    monkeypatch.setattr(cloud, "offers", lambda *_: [RATE | {"available": 1}])
    first = tick()
    assert first["submitted"] == 1 and first["remaining_cents"] == 29
    assert tick()["submitted"] == 1  # First GPU still appears free during preflight.
    runs.save(runs.history()[0], machine=7)
    monkeypatch.setattr(
        cloud, "offers", lambda *_: [RATE | {"rate": 0.31, "available": 3}]
    )
    assert tick()["submitted"] == 1
    monkeypatch.setattr(cloud, "offers", lambda *_: [RATE | {"available": 1}])
    both = tick()
    assert both["submitted"] == 2 and len(both["in_flight"]) == 2
    assert tick()["pending"] == ["2026cur_qm12"]
    assert all(j["slots"] == 2 for j in runs.history())


def test_dual_watch_stale_poll_and_manual_run(api, watcher, monkeypatch):
    data, _, _, tick = watcher
    data.extend([result(11), result(12), result(13)])
    rates = [dict(RATE, available=2)]
    monkeypatch.setattr(cloud, "offers", lambda *_: rates)
    assert submit(api, 15).is_success
    name = enable(api, slots=2, backlog=True, budget_cents=87).json()["id"]
    assert not tick()["submitted"]
    runs.save(runs.history()[0], stage="Complete")
    stale = {"pending": ["2026cur_qm8", "2026cur_qm11", "2026cur_qm12", "2026cur_qm13"]}
    assert len(tick()["in_flight"]) == 2
    cloud.watch.finish_check(name, stale, cloud.enqueue, rates)
    assert len(runs.history()) == 3
    runs.save(runs.history()[0], stage="Complete")
    cloud.watch.finish_check(name, stale, cloud.enqueue, rates)
    policy = cloud.watch.status()
    assert policy["submitted"] == 3 and policy["pending"] == ["2026cur_qm13"]
    assert len(policy["in_flight"]) == 2 and policy["remaining_cents"] == 0
    assert len({j["match"] for j in runs.history()}) == 4


@pytest.mark.parametrize("pending", ["instance", "key"])
def test_lambda_worker_loss_reconciles_without_restart(api, monkeypatch, pending):
    from types import SimpleNamespace

    lc = cloud.lambda_cloud
    offer = RATE | {"provider": "Lambda Cloud", "sku": "gpu_1x_a10", "spot": False}
    monkeypatch.setattr(cloud, "offers", lambda *_: [offer])
    job = submit(api, offer=offer).json()
    directory = runs.BASE / job["id"]
    lock = directory / "worker.lock"
    key = directory / "identity"
    key.touch()
    key.with_suffix(".pub").write_text("ssh-ed25519 fixture")
    keys = [{"id": "b" * 32, "name": job["id"], "public_key": "ssh-ed25519 fixture"}]
    machine = "a" * 32
    active = []
    terminated = []
    launched = []
    monkeypatch.setattr(runs, "launch", lambda j: launched.append(j["id"]))
    monkeypatch.setattr(
        lc, "time", SimpleNamespace(time=lambda: 100, sleep=lambda _: None)
    )

    def request(method, path, body=None, params=None):
        if (method, path) == ("GET", "/instances"):
            return {"data": list(active)}
        if (method, path) == ("GET", "/ssh-keys"):
            return {"data": list(keys)}
        if (method, path) == ("POST", lc.TERMINATE):
            assert body == {"instance_ids": [machine]}
            terminated.append(machine)
            active.clear()
            return {}
        if (method, path) == ("DELETE", "/ssh-keys/" + "b" * 32):
            assert not active
            keys.clear()
            return
        pytest.fail("Unexpected provider operation")

    monkeypatch.setattr(lc, "request", request)
    runs.save(job, stage="Provisioning GPU", key_pending=True, lambda_key="b" * 32)
    if pending == "instance":
        runs.save(job, rental_start=1)
    # Never adopt a live worker, or manufacture a missing lock.
    cloud.tick()
    assert not launched and not lock.exists()
    with runs.lock(lock):
        cloud.tick()
        assert not launched
    cloud.tick()
    cloud.tick()
    assert launched == [job["id"]]
    with runs.lock(lock):
        runs.work(runs.history()[0])
    if pending == "instance":
        unresolved = runs.history()[0]
        assert unresolved["stage"] == "Cleanup required"
        assert "unverified" in unresolved["reason"]
        assert unresolved["key_pending"] and not unresolved.get("released")
        assert keys and key.exists() and not terminated
        assert submit(api, 9, offer=offer).status_code == 409
        active.append(
            {
                "id": machine,
                "name": job["id"],
                "status": "active",
                "region": {"name": offer["region"]},
                "instance_type": {"name": offer["sku"]},
                "ssh_key_names": [job["id"]],
            }
        )
        runs.save(unresolved, cleanup_retry_at=1)
        cloud.tick()
        cloud.tick()
        assert launched == [job["id"]] * 2
        with runs.lock(lock):
            runs.work(runs.history()[0])
        assert terminated == [machine] and runs.history()[0]["released"]
    done = runs.history()[0]
    assert done["stage"] == "Failed" and done["cleanup_failed"]
    assert not done["key_pending"] and not keys and not active
    assert not list(directory.glob("identity*")) and not done.get("reason")
    cloud.tick()
    assert len(launched) == (2 if pending == "instance" else 1)


@pytest.mark.parametrize("service", ["Lambda Cloud", "Jarvis Labs"])
def test_manual_expiry_at_paid_boundary(api, monkeypatch, service):
    from types import SimpleNamespace

    now = [1000]
    clock = SimpleNamespace(time=lambda: now[0])
    monkeypatch.setattr(cloud, "time", clock)
    monkeypatch.setattr(runs, "time", clock)
    offer = RATE | {"provider": service, "spot": False}
    monkeypatch.setattr(cloud, "offers", lambda *_: [offer | {"available": 0}])
    queued = submit(api, offer=offer).json()
    assert queued["stage"] == "Waiting"
    now[0] = queued["expires"] - 5
    monkeypatch.setattr(cloud, "offers", lambda *_: [offer | {"available": 1}])
    cloud.tick()
    job = runs.history()[0]
    assert job["stage"] == "Queued"
    calls = []

    class Fake:
        def __init__(self, *_):
            pass

        def create(self, update):
            update(key_pending=True)
            now[0] += 15
            update(stage="Provisioning GPU", rental_start=now[0])
            calls.append("paid")

        def release(self, job, update):
            calls.append("release")
            update(key_pending=False)

    monkeypatch.setitem(runs.PROVIDERS, service, Fake)
    monkeypatch.setattr(runs, "prepare", lambda *_: None)
    monkeypatch.setattr(runs, "verify_download", lambda *_: None)
    runs.work(job)
    assert calls == ["release"] and not job.get("rental_start")
    assert job["stage"] == "Failed" and job["failed_at"] == "Queue approval expired"


@pytest.mark.parametrize("count", [4, 5, 6])
def test_scale_trial_single_wave_is_benchmark_only(api, monkeypatch, count):
    from deploy.runpod import benchmark_pool, cloud_pool

    keys = benchmark_pool.SCALE_KEYS[:count]
    with pytest.raises(ValueError):
        cloud_pool.plan("test", keys, count)
    monkeypatch.setattr(cloud, "dispatch", lambda rates: None)
    body = {
        "workers": count,
        "balanced": True,
        "shared_sam3": True,
        "predictive_sam3": True,
        "adaptive_sam3": True,
        "continuity": True,
        "pipeline": True,
        "scheduled_memory": True,
    }
    job = cloud.enqueue(keys, BLACKWELL, [BLACKWELL], 60, 1, body, benchmark=True)
    assert job["scheduled_memory"]
    assert job["config"]["sam3_frame_load_workers"] == 4
    assert job["config"]["tracking_backend"] == "sam3"
    assert job["config"]["whole_match"] is False
    assert [task["match"] for task in job["tasks"]] == keys
    assert {task["wave"] for task in job["tasks"]} == {1}
    with pytest.raises(ValueError):
        cloud_pool.plan("test", keys + ["2026cur_qm14"], 7, benchmark=True)


def test_benchmark_ocr_version_is_numeric_only(tmp_path):
    from deploy.runpod.benchmark_pool import scoreboard_version

    path = tmp_path / "worker.log"
    assert scoreboard_version(path) is None
    path.write_text("unrelated\ntesseract: tesseract 4.1.1 extra\n")
    assert scoreboard_version(path) == "4.1.1"


def test_refresh_sends_new_footage_and_roster_without_bootstrap(monkeypatch, tmp_path):
    import tarfile
    from types import SimpleNamespace

    from launcher import dev

    match = "2026cur_qm42"
    files = [
        "data/videos/" + match + ".mp4",
        "web/uploads/calibration_2026cur_main.json",
    ]
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")

    async def roster(event, *, live):
        assert live and event == "2026cur"
        return {"matches": [result(42)]}

    monkeypatch.setattr(runs, "ROOT", tmp_path)
    monkeypatch.setattr(runs, "roster", roster)
    monkeypatch.setattr(dev, "check_calibration", lambda *a: None)
    monkeypatch.setattr(dev, "prepare", lambda *a: None)
    monkeypatch.setattr(
        "web.field.auto_calibrate.local_video_for", lambda key: tmp_path / files[0]
    )
    sent = []

    def upload(ssh, paths):
        for p in paths:
            with tarfile.open(p) as tar:
                sent.extend(tar.getnames())

    monkeypatch.setattr(runs, "upload_inputs", upload)
    calls = []
    monkeypatch.setattr(
        runs, "subprocess", SimpleNamespace(run=lambda cmd, **kw: calls.append(cmd))
    )
    runs.refresh_match({"watch": "w"}, {"match": match}, [], tmp_path)
    assert sorted(sent) == sorted(
        "frc/" + name for name in files + ["data/local_events/2026cur.json"]
    )
    assert len(calls) == 1 and "/api/event/load" in calls[0][-1]


def test_regional_offers_keep_worldwide_stock(api, monkeypatch):
    from deploy.runpod.cloud_selection import area

    assert [area(r) for r in ("us-west-2", "US-CA-1", "California, US")] == [
        "US West"
    ] * 3
    assert area("CA-MTL-2") == area("Quebec, CA") == "Canada"
    assert area("EU-CZ-1") == area("EUR-IS-1") == area("France, FR") == "Europe"
    assert area("IN2") == area("AP-JP-1") == area("China, CN") == "Asia"
    rows = [
        dict(RATE, region=region, rate=price)
        for region, price in [
            ("France, FR", 0.12),
            ("Texas, US", 0.20),
            ("Nevada, US", 0.28),
            ("California, US", 0.24),
        ]
    ]
    monkeypatch.setattr(
        runs.PROVIDERS["Jarvis Labs"], "rates", staticmethod(lambda: rows)
    )
    url = "/api/cloud/offers"
    params = {"provider": "Jarvis Labs"}
    assert api.get(url, params=params).json() == rows
    ordered = api.get(url, params=params | {"preferred": "US West"}).json()
    assert [o["rate"] for o in ordered] == [0.24, 0.28, 0.20, 0.12]
    assert ordered[0]["area"] == "US West" and "area" not in rows[3]
    lowest = api.get(url, params=params | {"preferred": "Anywhere"}).json()
    assert lowest[0]["rate"] == 0.12
    assert api.get(url, params=params | {"preferred": "bad"}).status_code == 400


def test_flexible_approval_keeps_identity_and_transfer_caps():
    from deploy.runpod.cloud_selection import approved_offer

    rate = dict(
        RATE,
        provider="Vast.ai",
        region="Japan, JP",
        spot=False,
        download_per_gb=0.002,
        upload_per_gb=0.004,
    )
    approved = dict(rate, flexible=True, region="US West", rate=0.30)
    assert approved_offer([rate], approved) == approved
    assert approved_offer([rate], dict(rate, region="US West")) is None
    for changes in (
        {"rate": 0.31},
        {"spot": True},
        {"currency": "EUR"},
        {"gpu": "RTX 4090"},
        {"vram": 22},
        {"sku": "another"},
        {"provider": "RunPod"},
        {"workload_type": "vm"},
        {"available": 0},
        {"download_per_gb": 0.003},
        {"upload_per_gb": 0.005},
    ):
        assert approved_offer([rate | changes], approved) is None
    for invalid in (True, float("inf"), float("nan"), -1, "0.3", None):
        assert approved_offer([rate], dict(approved, rate=invalid)) is None
    del approved["download_per_gb"]
    assert approved_offer([rate], approved) is None


def test_manual_reselects_location_from_original_approval(api, monkeypatch):
    rows = [dict(RATE, region="US-CA-1", available=1)]
    monkeypatch.setattr(cloud, "offers", lambda *_: rows)
    approval = dict(RATE, region="US West", flexible=True)
    assert submit(api, offer=approval, more=["2026cur_qm9"], slots=1).is_success
    jobs = {j["match"]: j for j in runs.history()}
    first = jobs["2026cur_qm8"]
    assert first["offer"]["region"] == "US-CA-1"
    assert first["approval"] == approval
    runs.save(first, stage="Complete")
    rows[:] = [dict(RATE, region="US-TX-2", rate=0.31)]
    cloud.tick()
    assert any(j["stage"] == "Waiting" for j in runs.history())
    rows.append(dict(RATE, region="IN1", rate=0.22))
    cloud.tick()
    queued = next(j for j in runs.history() if j["stage"] == "Queued")
    assert queued["approval"] == approval
    assert queued["offer"] == rows[-1]


def test_watch_multi_region_slots_and_fallback(api, watcher, monkeypatch):
    data, _, _, tick = watcher
    data.extend([result(11), result(12), result(13)])
    approval = dict(RATE, region="US West", rate=0.30, flexible=True)
    rows = [
        dict(RATE, region=region, rate=price, available=1)
        for region, price in [
            ("France, FR", 0.11),
            ("US-CA-1", 0.30),
            ("US-TX-1", 0.21),
            ("US-WA-1", 0.33),
        ]
    ]
    monkeypatch.setattr(cloud, "offers", lambda *_: rows)
    params = {"slots": 3, "reuse_gpu": True, "backlog": True, "offer": approval}
    assert enable(api, budget_cents=89, **params).status_code == 400
    assert enable(api, budget_cents=90, **params).is_success
    assert tick()["submitted"] == 3
    jobs = sorted(runs.history(), key=lambda j: j["created"])
    assert [j["offer"]["region"] for j in jobs] == ["US-CA-1", "US-TX-1", "France, FR"]
    assert all(cloud.watch.authorized_start(j) for j in jobs)
    assert all(j["approval"] == approval for j in jobs)
    assert not cloud.watch.authorized_start(dict(jobs[0], offer=rows[3]))
    assert not cloud.watch.authorized_start(
        dict(jobs[1], approval=dict(approval, rate=0.31))
    )
