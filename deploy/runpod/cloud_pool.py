"""Bounded, persistent scorers on one disposable GPU. No provider calls here."""

import json
import shlex
import subprocess
import time
from collections import deque
from contextlib import suppress
from itertools import groupby

from .jarvis import pull, remote_cmd


def supported(offer):
    return (
        offer.get("provider") == "Jarvis Labs"
        and offer.get("gpu") == "RTX-PRO6000"
        and offer.get("vram") == 96
    )


def plan(name, keys, workers, *, benchmark=False):
    """Production fills free lanes immediately. Benchmark waves have a barrier."""
    if type(workers) is not int or not 1 <= workers <= min(
        6 if benchmark else 3, len(keys)
    ):
        raise ValueError("Invalid pool size")
    if benchmark and (
        workers not in (3, 4, 5, 6) or len(keys) != workers or len(set(keys)) != workers
    ):
        raise ValueError("Expected three to six distinct benchmark matches")
    # Rotate the second wave so neither repeated video has lane-local caches.
    # Each larger benchmark is a single wave, with no repeat rentals or jobs.
    groups = [keys[:2], keys[2:] + keys[:2]] if benchmark and workers == 3 else [keys]
    return [
        {"id": f"{name}-{wave}-{i}", "match": key, "wave": wave}
        for wave, group in enumerate(groups, 1)
        for i, key in enumerate(group, 1)
    ]


def root(lane):
    return f"/home/frc-{lane}" if lane else "/home/frc"


def launch_task(ssh, env, task, config):
    lane = task["lane"]
    cmd = (
        env
        + f"export FRC_APP={root(lane)}; cd $FRC_APP; "
        + f"./parallax dev run {shlex.quote(task['match'])} --name {shlex.quote(task['id'])} "
        + f"--port {8004 + lane} --config-json {shlex.quote(json.dumps(config))}"
    )
    return subprocess.Popen(remote_cmd(ssh, cmd), stdin=subprocess.DEVNULL)


def progress_fields(task, info):
    """Normalize pod_job records without forwarding logs, URLs or mixed scales."""
    if not isinstance(info, dict) or info.get("match_key") != task["match"]:
        return {"poll_failed": True}
    message = str(info.get("message", ""))
    status = info.get("status")
    value = info.get("progress")
    phase = "Processing"
    percent = None
    if status == "finalizing":
        phase = (
            "Waiting for final labels and replay"
            if info.get("ws_status") != "closed"
            else "Connection closed · waiting for replay"
        )
    elif status == "done":
        phase = "Replay ready on GPU"
    elif status == "error":
        phase = "Scorer reported an error"
    elif message.startswith(("Starting local Gemma", "Starting vLLM reader")):
        # The scorer emits 55 here regardless of how long analysis will take.
        phase = "Reader startup reported · awaiting analysis"
    elif message.startswith("Scanning match clock"):
        phase = "Scanning clock"
    elif message.startswith(("Pausing ", "Waiting for the previous job")):
        phase = "Preparing tracking"
    elif message.startswith("[") and (
        "] Exporting frames (" in message or "] View '" in message
    ):
        phase = "Tracking pipeline"
        if type(value) in (int, float) and 0 <= value <= 100:
            percent = int(value)
    now = time.time()
    stamp = info.get("updated_at")
    if type(stamp) not in (int, float) or not (0 < stamp < 1e12):
        stamp = None
    changed = (
        task.get("progress_record") != stamp
        or task.get("phase") != phase
        or task.get("progress") != percent
    )
    return {
        "phase": phase,
        "progress": percent,
        "poll_failed": False,
        "polled_at": now,
        "progress_record": stamp,
        "progress_seen": now if changed else task.get("progress_seen", now),
    }


def poll(ssh, active):
    """SSH monitoring can fail independently of the scorer."""
    paths = [
        f"{root(lane)}/.parallax-dev/runs/{t['id']}/job.json"
        for lane, (t, _) in active.items()
    ]
    command = (
        "for f in "
        + " ".join(map(shlex.quote, paths))
        + '; do cat "$f" 2>/dev/null; printf "\\0"; done'
    )
    for task, _ in active.values():
        task["poll_failed"] = True
    with suppress(subprocess.SubprocessError, OSError):
        records = subprocess.check_output(remote_cmd(ssh, command), timeout=10)
        for (task, _), raw in zip(active.values(), records.split(b"\0")):
            with suppress(ValueError, TypeError):
                task.update(progress_fields(task, json.loads(raw)))


def process_pool(job, ssh, update, env):
    tasks = job["tasks"]
    active = {}
    if job.get("adaptive_sam3"):
        profile = subprocess.check_output(
            remote_cmd(ssh, "cat /home/logs/sam3-profile.json"), timeout=15
        )
        update(gpu_profile=json.loads(profile))
    update(processing_start=time.time(), stage="Starting persistent scorers")
    try:
        for wave, group in groupby(tasks, key=lambda t: t["wave"]):
            pending = deque(group)
            next_poll = time.monotonic() + 15
            while pending or active:
                for lane in range(job["workers"]):
                    if not pending or lane in active:
                        continue
                    task = pending.popleft()
                    task.update(lane=lane, started=time.time(), phase="Starting scorer")
                    proc = launch_task(ssh, env, task, job["config"])
                    active[lane] = task, proc
                    update(stage=f"Processing on one GPU · wave {wave}")
                for lane, (task, proc) in list(active.items()):
                    if proc.poll() is None:
                        continue
                    del active[lane]
                    task["ended"] = time.time()
                    if proc.returncode:
                        task["error"] = "Scoring failed"
                        update(failed_at=task["match"])
                        # A disconnected scorer may still be running. Never
                        # assign more work after losing ownership of a lane.
                        pending.clear()
                        continue
                    task.update(
                        phase="Transferring replay", progress=None, poll_failed=False
                    )
                    update()
                    try:
                        pull(ssh, task["match"], task["id"], lane=lane)
                        task.update(downloaded=True, phase="Transferred")
                    except Exception:
                        task["error"] = "Transfer failed"
                        pending.clear()
                        raise
                    finally:
                        update()
                if active and time.monotonic() >= next_poll:
                    poll(ssh, active)
                    update()
                    next_poll = time.monotonic() + 15
                if active:
                    time.sleep(1)
            if any(t.get("error") for t in tasks):
                raise RuntimeError("One or more scorers failed")
        update(processing_end=time.time(), stage="Replays transferred")
        if job.get("shared_sam3"):
            stats = subprocess.check_output(
                remote_cmd(ssh, "cat /home/logs/sam3-batches.json"), timeout=15
            )
            counts = json.loads(stats)
            if job.get("adaptive_sam3"):
                update(consumed_features=counts.pop("consumed"))
            update(encoder_batches=counts)
    finally:
        for _, proc in active.values():
            if proc.poll() is None:
                proc.kill()
            proc.wait()
