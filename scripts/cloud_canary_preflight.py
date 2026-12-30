"""Non-billing single and event rehearsal. Run in a disposable scorer checkout only."""

import argparse
import asyncio
import contextlib
import hashlib
import io
import os
import re
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import uvicorn

MATCH = "2026casnd_qm14"
EVENT = MATCH.split("_")[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vm",
        action="store_true",
        help="Check Jarvis VM capacity instead of containers",
    )
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Preflight requires assertions")
    root = Path.cwd().resolve()
    if (root / "frc_scorer.db").exists() or not (root / ".git").is_file():
        raise SystemExit("Use a disposable linked checkout without a scorer DB")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    if port == 8004:
        raise SystemExit("Refusing to use the production port")
    os.environ.update(FRC_PORT=str(port), FRC_HOST="127.0.0.1", AUTO_CALIB_ON_LOAD="0")
    sys.path.insert(0, str(root / "web"))
    from deploy.runpod import cloud_provider, jarvis, jarvis_guard, jarvis_native
    from deploy.runpod import cloud_run as runs
    from launcher.config import Store, valid_key
    from web import database, tba

    token = Store().inputs()["TBA_API_KEY"]
    if not valid_key(token):
        raise SystemExit("Configure TBA through the existing local launcher")
    os.environ["TBA_API_KEY"] = token

    sys.modules["database"] = database
    sys.modules["tba"] = tba
    from web import app as scorer
    from web import cloud

    if root != runs.ROOT.resolve() or (root / ".parallax-dev/cloud").exists():
        raise SystemExit("Refusing a configured queue or mismatched checkout")
    original = jarvis.jl

    def read_only(*args):
        if args not in (("status",), ("gpus",), ("list",)):
            raise AssertionError("Blocked provider write")
        return original(*args)

    jarvis.jl = cloud_provider.jl = jarvis_native.jl = read_only
    if jarvis_guard.guard_host() != "native":
        raise SystemExit("Only the native guard can be rehearsed")
    jarvis_native.verify()

    class Boundary(Exception):
        pass

    receipts = []

    def before_key(worker, update):
        receipts.append(worker.name)
        raise Boundary("No key registration or rental in this rehearsal")

    cloud_provider.Jarvis.generate_key = before_key
    runs.PROVIDERS = {"Jarvis Labs": cloud_provider.Jarvis}

    async def no_background(*args):
        await asyncio.Event().wait()

    cloud.pump = cloud.watch.monitor = no_background
    queued = []
    runs.launch = lambda job: queued.append(job["id"])
    feed = tba.get_event_matches
    visible = False

    async def gate(event):
        if event != EVENT:
            raise ValueError("Unapproved event")
        rows = await feed(event)
        target = next(m for m in rows if m["key"] == MATCH)
        if not cloud.watch.completed_video(target, event):
            raise ValueError("TBA result or video is unavailable")
        return [target if visible else {**target, "videos": []}]

    original_prepare = runs.prepare
    bundles = []

    def inspect(job, directory):
        bundle = original_prepare(job, directory)
        paths, checkpoint, digest = bundle
        names = set()
        for path in paths:
            with tarfile.open(path) as archive:
                for item in archive:
                    if (
                        not item.isfile()
                        or Path(item.name).name.startswith(".env")
                        or item.name.endswith(".db")
                    ):
                        raise ValueError("Unexpected archive member")
                    names.add(item.name)
        required = {
            f"frc/data/videos/{MATCH}.mp4",
            f"frc/data/local_events/{EVENT}.json",
            f"frc/web/uploads/composite_layout_{EVENT}.json",
        }
        assert required <= names and len(paths) == 5 and len(digest) == 64
        assert (
            sum(n.startswith(f"frc/web/uploads/calibration_{EVENT}_") for n in names)
            >= 3
        )
        if not bundles:
            with tempfile.TemporaryDirectory() as temp:
                for path in paths:
                    with tarfile.open(path) as archive:
                        archive.extractall(temp, filter="data")
                check = (
                    "import sys;sys.path.insert(0,'web');import web.app;"
                    "from web.field.hindsight import whole_match;"
                    "from deploy.runpod import cloud_run,cloud_pool;"
                    "from web import tba;"
                    f"assert tba.load_local_event('{EVENT}')"
                )
                subprocess.run(
                    [sys.executable, "-c", check],
                    cwd=Path(temp) / "frc",
                    env={
                        k: v
                        for k, v in os.environ.items()
                        if k
                        in (
                            "PATH",
                            "HOME",
                            "USER",
                            "TMPDIR",
                            "LANG",
                            "HF_HUB_OFFLINE",
                            "YOLO_OFFLINE",
                            "SAM3_CHECKPOINT",
                            "AUTO_CALIB_ON_LOAD",
                        )
                    },
                    check=True,
                    timeout=90,
                )
                print("Staged app and event fixture imported", flush=True)
        bundles.append(
            (
                len(names),
                sum(p.stat().st_size for p in paths),
                checkpoint.stat().st_size,
            )
        )
        return bundle

    runs.prepare = inspect
    with tempfile.TemporaryDirectory() as scratch:
        runs.BASE = jarvis_native.BASE = Path(scratch) / "queue"
        database.DB_PATH = Path(scratch) / "db.sqlite"
        base = runs.scorer_url()
        server = uvicorn.Server(
            uvicorn.Config(scorer.app, host="127.0.0.1", port=port, log_level="warning")
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(0.1)
            assert server.started
            print("Isolated scorer ready", port, flush=True)
            with httpx.Client(
                base_url=base, headers={"Origin": base}, timeout=180, trust_env=False
            ) as api:

                def get(path):
                    return api.get("/api/" + path).raise_for_status().json()

                def post(path, body):
                    return api.post("/api/" + path, json=body).raise_for_status().json()

                rates = get(
                    "cloud/offers?provider=Jarvis%20Labs"
                    + ("&vm=true" if args.vm else "")
                )
                if not any(r["gpu"] == "L4" and not r["spot"] for r in rates):
                    raise SystemExit(
                        "No on-demand L4 capacity available. Nothing submitted."
                    )
                offer = next(
                    r
                    for r in rates
                    if r["gpu"] == "L4"
                    and not r["spot"]
                    and r["region"] == "IN2"
                    and r["rate"] == 0.44
                    and r["currency"] == "USD"
                    and r["vram"] == 24
                    and r["available"] > 0
                )

                def exercise(job):
                    assert (
                        queued == [job["id"]]
                        and job["match"] == MATCH
                        and job["analysis_mode"] == "standard"
                    )
                    queued.pop()
                    folder = runs.BASE / job["id"]
                    with (
                        runs.lock(folder / "worker.lock"),
                        contextlib.redirect_stderr(io.StringIO()) as errors,
                    ):
                        runs.work(job)
                    end = get("cloud/jobs")[0]
                    if end["stage"] == "Waiting" and end.get("video_retries"):
                        assert not end.get("rental_start") and end["video_retries"] <= 2
                        status = re.findall(
                            r"HTTP Error [0-9]{3}|timed out|Connection reset",
                            errors.getvalue(),
                        )
                        print(
                            "Video retry", end["video_retries"], status[-1:], flush=True
                        )
                        cloud.tick()
                        assert not queued
                        # Advance just this disposable queue's backoff, never a live policy.
                        runs.save(end, retry_after=0)
                        cloud.tick()
                        assert queued == [end["id"]]
                        return exercise(get("cloud/jobs")[0])
                    print(
                        "Boundary check",
                        end["stage"],
                        end.get("failed_at"),
                        len(receipts),
                        bundles[-1:],
                        flush=True,
                    )
                    assert (
                        end["stage"] == "Failed"
                        and end["failed_at"] == "Checking availability and rate"
                    )
                    assert (
                        receipts[-1] == end["id"]
                        and not end.get("rental_start")
                        and not end.get("key_pending")
                    )

                # The documented rehearsal disables Hub access. Permit its
                # local checkpoint only inside the isolated, no-key boundary.
                transfer = {"allow_local_sam3": os.environ.get("HF_HUB_OFFLINE") == "1"}
                exercise(
                    post(
                        "cloud/jobs",
                        {"match": MATCH, "minutes": 60, "offer": offer, **transfer},
                    )
                )
                assert get("status")["event_key"] == EVENT
                with patch.object(tba, "get_event_matches", gate):
                    policy = post(
                        "cloud/watch",
                        {
                            "authorize": True,
                            "offer": offer,
                            "event": EVENT,
                            "minutes": 60,
                            "hours": 6,
                            "budget_cents": 44,
                            "backlog": False,
                            **transfer,
                        },
                    )
                    assert policy["limit"] == 1 and policy["waiting_video"] == [MATCH]

                    def tick():
                        asyncio.run(
                            cloud.watch.poll(scorer.app, cloud.offers, cloud.enqueue)
                        )
                        return get("cloud/watch")

                    assert tick()["submitted"] == 0 and not queued
                    print("Delayed recording excluded before reveal", flush=True)
                    video = root / "data/videos" / (MATCH + ".mp4")
                    digest = hashlib.sha256(video.read_bytes()).digest()
                    # This is a disposable checkout. Keep the original until
                    # the fresh download has been checked and restore it even on error.
                    visible = True
                    cloud.watch.INTERVAL = 0
                    assert tick()["submitted"] == 1 and tick()["submitted"] == 1
                    assert asyncio.run(database.get_match_by_key(MATCH))[
                        "tba_video_key"
                    ]
                    with tempfile.TemporaryDirectory(dir=video.parent) as folder:
                        original_video = Path(folder) / video.name
                        video.rename(original_video)
                        try:
                            exercise(get("cloud/jobs")[0])
                            assert hashlib.sha256(video.read_bytes()).digest() == digest
                            print(
                                "Fresh arrival download matched original bytes",
                                flush=True,
                            )
                        finally:
                            original_video.replace(video)
                    assert not tick()["enabled"]
                    assert (
                        len(receipts) == 2
                        and len(set(receipts)) == 2
                        and len(bundles) == 2
                    )
                    print(
                        "PASS both provider boundaries, approvals exhausted, zero rentals",
                        flush=True,
                    )
        finally:
            server.should_exit = True
            thread.join(20)


if __name__ == "__main__":
    main()
