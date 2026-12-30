"""Opt-in Chromium → real scorer router → simulated worker → transactional import."""

import os
import secrets
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

if os.environ.get("STUDIO_BROWSER") != "1":
    pytest.skip(
        "Requires a built Studio, Playwright and Chromium", allow_module_level=True
    )

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from tests.test_cloud_app import EVENT, cloud, database, row, runs, simulate_transfer
from tests.test_cloud_app import offline as offline_fixture  # noqa: F401


def test_scout_cloud(offline_fixture, tmp_path, monkeypatch):  # noqa: F811
    from deploy.runpod.runpod_cli import WEIGHTS
    from web import app as scorer
    from web import tba

    # Sparse, isolated inputs exercise the real metadata-only model check.
    checkpoint = tmp_path / "checkpoint.pt"
    with checkpoint.open("wb") as stream:
        stream.truncate(3450062241)
    monkeypatch.setenv("SAM3_CHECKPOINT", str(checkpoint))
    for spec in WEIGHTS:
        if spec.required:
            weight = tmp_path / spec.rel
            weight.parent.mkdir(parents=True, exist_ok=True)
            weight.write_bytes(bytes(4096))
    f = offline_fixture
    assert database.DB_PATH.parent == tmp_path and runs.BASE.is_relative_to(tmp_path)
    f.rows = [row(1), row(2), row(3, video=False), row(4), row(5, video=False)]
    frontend = Path(__file__).resolve().parents[1] / "frontend"
    dist = Path(os.environ.get("STUDIO_DIST", frontend / "dist/client")).resolve()
    assert (dist / "_shell.html").is_file()
    # Only the isolated asset root and the camera review result are supplied here.
    # All cloud requests and event reads hit the actual scorer via loopback.
    outer = FastAPI()
    proof = secrets.token_hex(32)

    @outer.get("/__isolated_test__")
    def isolated():
        return {"fixture": proof}

    # A normal build must exercise the scorer's own shell and asset routes.
    # Allow an explicit alternate build for isolated development.
    if dist != scorer.STUDIO.resolve():
        outer.mount("/assets", StaticFiles(directory=dist / "assets"))

        @outer.get("/analyze")
        @outer.get("/admin")
        def shell():
            return FileResponse(dist / "_shell.html")

    @outer.get("/api/calibration/auto/status")
    def reviewed():
        return {
            "running": False,
            "watch_ready": True,
            "cameras": {"main": {"status": "verified"}},
        }

    outer.mount("/", scorer.app)
    with f.client() as api, socket.socket() as sock:
        api.portal.call(database.upsert_event, EVENT, "Test", 2026)
        monkeypatch.setattr(
            scorer,
            "current_event",
            {
                "event_key": EVENT,
                "event_name": "Curie Division",
                "matches": tba.format_matches(f.rows),
                "teams": {},
            },
        )
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(
            uvicorn.Config(outer, log_level="error", lifespan="off")
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()

        def browser(step):
            subprocess.run(
                ["node", "cloud.integration.cjs", url, step],
                cwd=frontend,
                env={**os.environ, "TEST_SCORER_PROOF": proof},
                check=True,
                timeout=30,
            )

        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.05)
            assert server.started
            # Simulate a quote changing between selection and authorization.
            small = f.rows
            f.rows = [row(i) for i in range(1, 97)] + [
                dict(row(i, level="sf", video=i <= 7), actual_time=96 + i)
                for i in range(1, 14)
            ]
            with monkeypatch.context() as patch:

                def repriced(offers, offer):
                    time.sleep(0.5)
                    return [dict(offer, rate=0.52)]

                patch.setattr(cloud.watch, "inventory", repriced)
                browser("large")
            assert not cloud.watch.status()["enabled"] and not f.calls and not f.queue
            f.rows = small
            browser("single")
            assert len(f.queue) == 1
            real_import = runs.import_result

            def check_transfer(job):
                assert job["released"] and job["stage"] == "Importing results"
                browser("import")
                real_import(job)

            def local_worker(step):
                with monkeypatch.context() as patch:
                    patch.setattr(f, "cdn", False)
                    if step == "single-upload":
                        patch.setattr(runs, "import_result", check_transfer)
                    samples = simulate_transfer(
                        f, patch, tmp_path, "local", lambda job: browser(step)
                    )
                    f.worker()
                    assert len(samples) >= 3 and samples[-1]["sam3_verified"]

            local_worker("single-upload")
            single = cloud.jobs()[0]
            assert single["stage"] == "Complete" and single["final_labels"]
            assert api.get("/api/replays/" + single["replay"]).json()["summary"][
                "window_labels"
            ]
            browser("new")
            policy = f.poll(api)
            assert policy["enabled"] and not policy["backlog"] and not f.queue
            f.rows[2] = row(3)
            assert f.poll(api)["active"] == "2026cur_qm3"
            f.video_pending = True
            f.worker()
            job = cloud.jobs()[0]
            assert job["video_retries"] == 1 and job["retry_after"] > time.time()
            assert len(f.calls) == 2
            browser("reserved")
            browser("retry")
            f.video_pending = False
            runs.save(job, retry_after=1)
            cloud.tick()
            local_worker("watch-upload")
            assert f.poll(api)["completed"] == 1
            browser("stop")
            assert not f.poll(api)["enabled"]
            browser("backfill")
            cap = f.poll(api)
            assert (
                cap["backlog"] and cap["limit"] == 1 and cap["active"] == "2026cur_qm2"
            )
            f.worker()
            cap = f.poll(api)
            assert (
                not cap["enabled"]
                and cap["remaining_cents"] == 0
                and len(cap["replays"]) == 1
            )
            assert not f.queue and len(f.calls) == 6
            browser("cap")
            browser("exhausted")
            f.rows[4] = row(5)
            f.bad_create = f.bad_release = True
            assert f.poll(api)["active"] == "2026cur_qm5"
            f.worker()
            assert f.poll(api)["failed"] == 1 and not cloud.watch.status()["enabled"]
            f.bad_release = False
            browser("cleanup")
            f.worker()
            assert cloud.jobs()[0]["stage"] == "Failed" and cloud.jobs()[0]["released"]
            assert len([call for call in f.calls if call[0] == "create"]) == 4
            browser("failed")
            f.bad_create = False
            offers = cloud.offers
            monkeypatch.setattr(
                cloud,
                "offers",
                lambda *a, **kw: [dict(o, available=2) for o in offers(*a, **kw)],
            )
            browser("two")
            dual = f.poll(api)
            assert dual["slots"] == 2 and len(dual["in_flight"]) == len(f.queue) == 2
            assert dual["remaining_cents"] == 0 and not dual["pending"]
            browser("dual-active")
            f.worker()
            f.worker()
            assert f.poll(api)["completed"] == 2 and not f.queue
            browser("reuse")
            policy = cloud.watch.status()
            assert policy["slots"] == 4 and policy["reuse_gpu"]
            assert policy["idle_minutes"] == 5 and policy["limit"] == 4
            assert not f.queue
        finally:
            server.should_exit = True
            thread.join(5)
