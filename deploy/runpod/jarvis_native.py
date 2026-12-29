"""Jarvis account-wide one-hour AutoPause and local orphan reconciliation."""

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from .jarvis import ROOT, jl

CONFIRMATION = Path.home() / ".config/parallax/jarvis-autopause.json"
BASE = ROOT / ".parallax-dev/cloud"
NAME = re.compile(r"frc-[0-9a-f]{16}")
LOG = logging.getLogger(__name__)


def account():
    uid = jl("status")["user"]["user_id"]
    if not isinstance(uid, str) or not uid.strip():
        raise RuntimeError("Jarvis account unavailable")
    return hashlib.sha256(uid.encode()).hexdigest()


def confirm():
    # jl exposes the account identity but not the dashboard timer setting.
    record = {"account": account(), "hours": 1, "confirmed": time.time()}
    CONFIRMATION.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=CONFIRMATION.parent, delete=False
    ) as f:
        json.dump(record, f)
    os.replace(f.name, CONFIRMATION)


def verify():
    config = json.loads(CONFIRMATION.read_text())
    if config.get("hours") != 1 or config.get("account") != account():
        raise RuntimeError(
            "Recheck one-hour Jarvis AutoPause for the active CLI account"
        )
    return config["account"]


def arm(name, deadline):
    if deadline - time.time() > 3600:
        raise ValueError("One-hour Jarvis AutoPause cannot accommodate longer jobs")
    identity = verify()
    if any(row["name"] == name for row in jl("list")):
        raise RuntimeError("Jarvis rental name already in use")
    if deadline - time.time() <= 60:
        raise RuntimeError("Too little time left to provision")
    return identity


def owned(row, job, directory):
    if (
        row["name"] != job["id"]
        or row["gpu_type"] != job["offer"]["gpu"]
        or bool(row["is_spot"]) != job["offer"]["spot"]
        or type(row["machine_id"]) is not int
        or row["machine_id"] <= 0
    ):
        return False
    if job.get("machine") is not None:
        return type(job["machine"]) is int and row["machine_id"] == job["machine"]
    # Lost create response. Require the original per-job public key as well
    # as the random name, offer and account before adopting an ID.
    keys = [k for k in jl("ssh-key", "list") if k["key_name"] == job["id"]]
    public = directory / "identity.pub"
    if not job.get("key_pending") or len(keys) != 1 or public.is_symlink():
        return False
    parts = public.read_text().split()
    return len(parts) >= 2 and parts[:2] == keys[0]["ssh_key"].split()[:2]


def pending(job, name):
    deadline = job.get("deadline")
    return (
        job.get("id") == name
        and job.get("offer", {}).get("provider") == "Jarvis Labs"
        and job.get("native_account")
        and job.get("rental_start")
        and (not job.get("released") or job.get("key_pending"))
        and type(deadline) in (int, float)
        and math.isfinite(deadline)
        and (deadline <= time.time() or job.get("stage") == "Cleanup required")
    )


def overdue(job):
    start = job.get("rental_start")
    deadline = job.get("deadline")
    return (
        type(start) in (int, float)
        and type(deadline) in (int, float)
        and 0 < start < deadline <= time.time()
    )


def _finish_locked(job, directory):
    from .cloud_provider import Jarvis

    def save(**fields):
        job.update(fields)
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as f:
            json.dump(job, f)
        os.replace(f.name, directory / "job.json")

    provider = Jarvis(job, directory)
    provider.recovering = True
    provider.release(job, save, locked_recovery=True)
    save(cleanup_failed=True, failed_at=job.get("failed_at") or "Interrupted rental")
    if job.get("downloaded") or any(t.get("downloaded") for t in job.get("tasks", [])):
        # A non-queued job can only be reconciled/imported by the worker.
        save(stage="Cleanup required")
        return True
    save(
        stage="Cancelled" if (directory / "cancel").exists() else "Failed",
        finished=time.time(),
    )
    return False


def reconcile(base=None):
    """Retry only abandoned native jobs. Never dispatch, rent or resume."""
    import fcntl

    base = BASE if base is None else base
    if not base.is_dir() or base.is_symlink() or base.parent.is_symlink():
        return
    for directory in base.glob("frc-*"):
        if not NAME.fullmatch(directory.name) or directory.is_symlink():
            continue
        path = directory / "job.json"
        lock = directory / "worker.lock"
        if path.is_symlink() or lock.is_symlink() or not path.is_file():
            continue
        try:
            if not pending(json.loads(path.read_text()), directory.name):
                continue
            # The worker holds this file exclusively for its entire lifetime.
            # Creating a replacement would not detect a locked, unlinked inode.
            if not lock.is_file():
                continue
            with lock.open("r+") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                job = json.loads(path.read_text())
                if not pending(job, directory.name):
                    continue
                reimport = _finish_locked(job, directory)
            if reimport and (ROOT / "deploy/runpod/cloud_run.py").is_file():
                from . import cloud_run

                cloud_run.launch(job)
        except BlockingIOError:
            continue
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            RuntimeError,
            ImportError,
            subprocess.SubprocessError,
        ) as exc:
            LOG.warning("Jarvis orphan check deferred (%s)", type(exc).__name__)


async def monitor():
    while True:
        try:
            await asyncio.to_thread(reconcile)
        except OSError:
            LOG.warning("Could not scan local Jarvis history")
        await asyncio.sleep(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--confirm-one-hour",
        action="store_true",
        help="Record an already verified dashboard setting for this CLI account",
    )
    if parser.parse_args().confirm_one_hour:
        confirm()
    verify()
    print(
        "Local 60-minute AutoPause confirmation matches the signed-in Jarvis account."
    )
