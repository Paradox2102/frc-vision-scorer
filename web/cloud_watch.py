"""One opt-in, time-limited TBA event watch owned by the local FastAPI process."""

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from decimal import ROUND_CEILING, Decimal
from functools import lru_cache
from pathlib import Path

import aiosqlite
import httpx
from fastapi import HTTPException

from deploy.runpod import cloud_run as runs
from deploy.runpod import jarvis_guard
from deploy.runpod.cloud_selection import approved_offer, matching
from deploy.runpod.jarvis import MATCH
from web import tba

INTERVAL = 120
IDLE_STAGE = "Waiting for next match"


def completed_result(row, event):
    if not isinstance(row, dict):
        return False
    key = row.get("key")
    if (
        not isinstance(key, str)
        or not MATCH.fullmatch(key)
        or key.split("_")[0] != event
    ):
        return False
    # Reject partial schedule updates before they can poison an entire poll
    # or mix a playoff set with the wrong match during a paid run.
    level, number, group = (
        row.get("comp_level"),
        row.get("match_number"),
        row.get("set_number", 1),
    )
    if (
        row.get("event_key", event) != event
        or level not in ("qm", "ef", "qf", "sf", "f")
        or type(number) is not int
        or number < 1
        or type(group) is not int
        or group < 1
    ):
        return False
    suffix = f"qm{number}" if level == "qm" else f"{level}{group}m{number}"
    if key != f"{event}_{suffix}":
        return False
    breakdown = row.get("score_breakdown") or {}
    if not isinstance(breakdown, dict):
        return False
    teams_seen = set()
    alliances = row.get("alliances")
    if not isinstance(alliances, dict):
        return False
    for side in ("red", "blue"):
        details = breakdown.get(side, {})
        if not isinstance(details, dict) or not isinstance(
            details.get("hubScore", {}), dict
        ):
            return False
        a = alliances.get(side)
        if not isinstance(a, dict) or type(a.get("score")) is not int or a["score"] < 0:
            return False
        teams = a.get("team_keys")
        if (
            not isinstance(teams, list)
            or len(teams) != 3
            or not all(
                isinstance(k, str) and re.fullmatch(r"frc[1-9][0-9]*", k) for k in teams
            )
        ):
            return False
        teams_seen.update(teams)
    return len(teams_seen) == 6


def completed_video(row, event):
    if not completed_result(row, event):
        return False
    videos = row.get("videos")
    if not isinstance(videos, list):
        return False
    # The downloader uses the first YouTube entry. Do not approve a different one.
    for video in videos:
        if not isinstance(video, dict):
            return False
        if video.get("type") == "youtube":
            key = video.get("key")
            return isinstance(key, str) and bool(
                re.fullmatch(r"[a-zA-Z0-9_-]{11}", key)
            )
    return False


def inventory(offers, offer):
    # VM and container capacity are separate, even at the same hourly price.
    if offer.get("workload_type") == "vm":
        return offers(offer["provider"], vm=True)
    return offers(offer["provider"])


JOB_MINUTES = (45, 60, 90, 120)
WATCH_MINUTES = (60, 90, 120)


def timeouts(provider):
    guard = "provider"
    if provider == "Jarvis Labs":
        try:
            guard = "native" if jarvis_guard.guard_host() == "native" else "external"
        except (RuntimeError, ValueError):
            guard = "unconfigured"
    maximum = {"native": 60, "unconfigured": 0}.get(guard, 120)
    return {
        "guard": guard,
        "jobs": [m for m in JOB_MINUTES if m <= maximum],
        "watch": [m for m in WATCH_MINUTES if m <= maximum],
    }


def check_timer(offer, minutes):
    guard = timeouts(offer["provider"])["guard"]
    if guard == "unconfigured":
        raise HTTPException(409, "Configure a Jarvis timeout guard first.")
    if guard == "native" and minutes > 60:
        raise HTTPException(409, "Select 60 minutes or less for Jarvis AutoPause.")


def completed_jobs(jobs):
    return {
        t["match"]
        for j in jobs
        for t in j.get("tasks") or [j]
        if (j["stage"] == "Complete" or t.get("replay"))
        and not j.get("config", {}).get("auto_period_only")
    }


@lru_cache(maxsize=4096)
def _auto_only(path, mtime_ns, size):
    # Cache only the scope bit. A replay can contain thousands of frames.
    from web.gdrive_upload import replay_knobs

    return replay_knobs(path).get("auto_period_only") is True


def _full_matches(rows):
    scopes = {
        t["replay"]: j.get("config", {}).get("auto_period_only") is True
        for j in runs.history()
        for t in j.get("tasks") or [j]
        if t.get("replay")
    }
    done = set()
    for rid, match, meta in rows:
        if match in done or scopes.get(rid):
            continue
        # Use saved provenance for local runs. Preserve the historical skip
        # for unreadable/legacy records rather than bill for a possible rerun.
        if rid not in scopes and meta:
            path = Path(meta)
            try:
                stat = path.stat()
            except OSError:
                pass
            else:
                if _auto_only(path, stat.st_mtime_ns, stat.st_size):
                    continue
        done.add(match)
    return done


async def completed_replays(event):
    from web.database import DB_PATH

    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            "SELECT id, match_key, meta_path FROM replays "
            "WHERE status='complete' AND match_key GLOB ?",
            (event + "_*",),
        )
        rows = await cur.fetchall()
    return await asyncio.to_thread(_full_matches, rows)


def already_done(match):
    """Check on the worker's thread before committing a paid or reused start."""
    return match in completed_jobs(runs.history()) or match in asyncio.run(
        completed_replays(match.split("_")[0])
    )


def reservations(jobs, name):
    return [j for j in jobs if j.get("watch") == name and j["stage"] != "Skipped"]


async def feed(event):
    if not isinstance(event, str) or not re.fullmatch(
        r"[0-9]{4}[a-zA-Z0-9]{1,40}", event
    ):
        raise HTTPException(400, "Choose a Blue Alliance event.")
    try:
        matches = await tba.get_event_matches(event)
        if not isinstance(matches, list):
            raise TypeError()
        results = [row for row in matches if completed_result(row, event)]

        def order(row):
            when = row.get("actual_time") or row.get("time")
            return when if type(when) in (int, float) else 0

        ready = {
            row["key"]: row
            for row in sorted(results, key=order)
            if completed_video(row, event)
        }
        waiting = sorted({row["key"] for row in results} - ready.keys())
        return ready, await completed_replays(event), waiting
    except (httpx.HTTPError, aiosqlite.Error, OSError, KeyError, TypeError, ValueError):
        raise HTTPException(
            503, "Could not check Blue Alliance results and local replays."
        ) from None


async def preview(event):
    ready, done, waiting = await feed(event)
    jobs = runs.history()
    done.update(completed_jobs(jobs))
    active = {
        m for j in jobs if j["stage"] not in runs.END for m in runs.open_matches(j)
    }
    return {
        "supports_reuse": True,
        "ready": len(ready),
        "processed": len(ready.keys() & done),
        "eligible": [k for k in ready if k not in done and k not in active],
        "waiting_video": waiting,
        "queued": [k for k in ready if k in active],
    }


def read():
    path = runs.BASE / "watch.json"
    return json.loads(path.read_text()) if path.exists() else {"enabled": False}


def write(policy):
    # Mutations use the queue's lock. Publish only complete files for readers.
    path = runs.BASE / "watch.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(policy))
    tmp.replace(path)


def allocated(policy, jobs):
    # A low bill does not authorize additional starts. Charge any overrun
    # against the next reservation, even when earlier jobs cost less.
    return sum(
        max(
            policy["reserve_cents"],
            int(
                (Decimal(str(j.get("session_cost") or 0)) * 100).to_integral_value(
                    rounding=ROUND_CEILING
                )
            ),
        )
        for j in jobs
    )


RUN_STOP = "Stopped after a failed or cancelled run. Review GPU runs."


def status():
    p = read()
    if not p.get("id"):
        return p
    if p["enabled"] and time.time() >= p["expires"]:
        p.update(enabled=False, message="Approval expired")
    jobs = reservations(runs.history(), p["id"])
    live = [j for j in jobs if j["stage"] not in runs.END]
    in_flight = [
        j["tasks"][-1]["match"] if j.get("tasks") else j["match"]
        for j in live
        if j["stage"] != IDLE_STAGE
    ]
    imported = {
        t["match"]: t["replay"]
        for j in jobs
        for t in j.get("tasks") or [j]
        if t.get("replay")
    }
    # A cleanup retry can finish importing after the watch has stopped.
    # Keep the stop reason on disk and never resume paid starts here.
    if (
        not p["enabled"]
        and p.get("message") == RUN_STOP
        and any(j.get("failed_at") == "Cleanup required" for j in jobs)
        and all(
            j["stage"] == "Complete"
            and j.get("released")
            and not j.get("key_pending")
            and j.get("failed_at") in (None, "Cleanup required")
            for j in jobs
        )
    ):
        p["message"] = (
            "Cleanup recovered and all replays imported. "
            "Watch remains stopped. Review a new approval to continue."
        )
    return {
        **{k: v for k, v in p.items() if k not in ("skip", "synced")},
        "slots": p.get("slots", 1),
        "in_flight": in_flight,
        "reserved_slots": len(live),
        "idle": sum(j["stage"] == IDLE_STAGE for j in live),
        "submitted": len(jobs),
        "remaining_cents": max(0, p["budget_cents"] - allocated(p, jobs)),
        "failed": sum(j["stage"] in ("Failed", "Cleanup required") for j in jobs),
        "cancelled": sum(j["stage"] == "Cancelled" for j in jobs),
        "replays": imported,
        "completed": len(imported)
        if p.get("reuse_gpu")
        else sum(j["stage"] == "Complete" for j in jobs),
        "reported": sum(j.get("session_cost") or 0 for j in jobs),
        "active": next(iter(in_flight), None),
    }


def check_generation(receipt, expected):
    current = status()
    prior = receipt.lookup() if receipt else None
    if prior:
        if prior != current.get("id"):
            raise HTTPException(
                409, "Original watch was replaced. Check current watch status."
            )
        return current
    if expected != current.get("id"):
        raise HTTPException(409, "Event watch changed. Refresh and review again.")
    if current["enabled"]:
        raise HTTPException(409, "Stop the current event watch first.")


async def enable(body, offers, receipt=None):
    runs.BASE.mkdir(exist_ok=True, parents=True, mode=0o700)
    with runs.lock(runs.BASE / "submit.lock", wait=True):
        # Legacy callers have no snapshot, so pin at least the generation
        # present before the potentially slow feed and inventory lookups.
        expected = body.get("expected_watch_id", None if receipt else read().get("id"))
        if prior := check_generation(receipt, expected):
            return prior
    slots = body.get("slots", 1)
    reuse = body.get("reuse_gpu", False)
    idle = body.get("idle_minutes", 10 if reuse else 0)
    if (
        type(reuse) is not bool
        or type(slots) is not int
        or not 1 <= slots <= (4 if reuse else 2)
        or type(idle) is not int
        or not 0 <= idle <= (30 if reuse else 0)
    ):
        raise HTTPException(
            400,
            "Choose one to four reusable GPUs and 0–30 idle minutes, or one to two separate rentals.",
        )
    event, cap = body.get("event"), body.get("budget_cents")
    minutes, hours = body.get("minutes"), body.get("hours")
    offer = body.get("offer")
    if (
        body.get("authorize") is not True
        or type(cap) is not int
        or not 1 <= cap <= 1000000
        or type(minutes) is not int
        or minutes not in WATCH_MINUTES
        or type(hours) is not int
        or hours not in (6, 12, 24, 48, 72)
        or not isinstance(offer, dict)
        or not isinstance(offer.get("provider"), str)
    ):
        raise HTTPException(400, "Confirm a budget, duration and GPU before enabling.")
    ready, done, waiting = await feed(event)
    from launcher.dev import check_calibration

    try:
        await asyncio.to_thread(check_calibration, runs.scorer_url(), event)
    except ValueError:
        raise HTTPException(
            409, "Review and confirm the event cameras in Calibration first."
        ) from None
    rates = await asyncio.to_thread(inventory, offers, offer)
    selected = approved_offer(rates, offer)
    if not selected:
        raise HTTPException(409, "GPU or rate changed. Refresh and try again.")
    check_timer(selected, minutes)
    reserve = int(
        (Decimal(str(selected["rate"])) * minutes * 100 / 60).to_integral_value(
            rounding=ROUND_CEILING
        )
    )
    if reserve <= 0 or cap < reserve * slots:
        raise HTTPException(400, "Allow one full rental timer per selected slot.")
    with runs.lock(runs.BASE / "submit.lock", wait=True):
        if prior := check_generation(receipt, expected):
            return prior
        name = uuid.uuid4().hex
        if receipt:
            receipt.reserve(name)
        now = time.time()
        backlog = body.get("backlog") is True
        done.update(completed_jobs(runs.history()))
        write(
            {
                "id": name,
                "enabled": True,
                "event": event,
                "offer": selected,
                "minutes": minutes,
                "expires": now + hours * 3600,
                "budget_cents": cap,
                "reserve_cents": reserve,
                "limit": cap // reserve,
                "slots": slots,
                "reuse_gpu": reuse,
                "idle_minutes": idle,
                "backlog": backlog,
                "allow_local_sam3": body.get("allow_local_sam3") is True,
                "skip": [] if backlog else list(ready),
                "synced": {},
                "ready": len(ready),
                "waiting_video": waiting,
                "pending": [key for key in ready if backlog and key not in done],
                "message": "Checking for videos",
            }
        )
        return status()


def disable(name):
    if not (runs.BASE / "watch.json").exists():
        raise HTTPException(409, "No event watch.")
    with runs.lock(runs.BASE / "submit.lock", wait=True):
        p = read()
        if not name or name != p.get("id"):
            raise HTTPException(409, "Event watch changed. Refresh and try again.")
        p.update(enabled=False, message="Stopped by operator")
        write(p)
        for j in runs.history():
            if j.get("watch") == name and j["stage"] == "Waiting":
                runs.save(j, stage="Cancelled", finished=time.time())
        return status()


def current(name):
    p = read()
    return (
        p if p["enabled"] and p["id"] == name and p["expires"] > time.time() else None
    )


STOP_STAGES = {"Failed", "Cancelled", "Cleanup required"}


def room(p, jobs):
    """Reservations include preflight, deferred retries and local import."""
    own = reservations(jobs, p["id"])
    active = [j for j in jobs if j["stage"] not in runs.END]
    if any(j.get("watch") != p["id"] for j in active) or any(
        j["stage"] in STOP_STAGES or j.get("failed_at") for j in own
    ):
        return 0
    return max(
        0,
        min(
            min(4 if p.get("reuse_gpu") else 2, p.get("slots", 1)) - len(active),
            p["limit"] - len(own),
            (p["budget_cents"] - allocated(p, own)) // p["reserve_cents"],
        ),
    )


def authorized_start(job):
    """Under submit.lock just before the worker commits its paid start."""
    p = current(job["watch"])
    if not p:
        return False
    jobs = runs.history()
    own = reservations(jobs, p["id"])
    active = [j for j in own if j["stage"] not in runs.END]
    return (
        job["id"] in {j["id"] for j in active}
        and job["minutes"] == p["minutes"]
        and job.get("approval", job["offer"]) == p["offer"]
        and bool(matching([job["offer"]], p["offer"]))
        and job["slots"] == p.get("slots", 1)
        and job.get("reuse_gpu", False) == p.get("reuse_gpu", False)
        and job.get("idle_minutes", 0) == p.get("idle_minutes", 0)
        and len(active) <= job["slots"] <= (4 if p.get("reuse_gpu") else 2)
        and len(own) <= p["limit"]
        and allocated(p, own) <= p["budget_cents"]
        and not any(j["stage"] in STOP_STAGES or j.get("failed_at") for j in own)
        and not any(j["stage"] == "Cleanup required" for j in jobs)
    )


def claim_next(job, idle_until, required):
    """A worker owns its job file. Serialize claims with polling and paid starts.

    Return a new task, None to wait, or False to drain this rental. The
    durable task list wins over stale poll snapshots or an interrupted write.
    """
    with runs.lock(runs.BASE / "submit.lock", wait=True):
        p = current(job["watch"])
        now = time.time()
        if (
            not p
            or not p.get("reuse_gpu")
            or not job.get("rental_start")
            or job.get("released")
            or (job["stage"] == IDLE_STAGE and now >= idle_until)
            or now + required >= job["deadline"]
            or not authorized_start(job)
        ):
            return False
        jobs = runs.history()
        if any(j["stage"] not in runs.END and j.get("watch") != p["id"] for j in jobs):
            return False
        claimed = {
            m
            for j in jobs
            if j["stage"] != "Skipped"
            and (j.get("watch") == p["id"] or j["stage"] not in runs.END)
            for m in runs.matches(j)
        }
        had_pending = bool(p["pending"])
        while p["pending"]:
            key = p["pending"].pop(0)
            if key in claimed or already_done(key):
                continue
            task = {
                "match": key,
                "id": job["id"] + "-" + uuid.uuid4().hex[:12],
                "wave": 1,
            }
            job["tasks"].append(task)
            job.pop("idle_until", None)
            runs.save(job, stage="Preparing next match")
            write(p)
            return task
        if had_pending:
            # Every pending video was claimed or completed since the last poll.
            write(p)
        if now >= idle_until:
            return False
        if job["stage"] != IDLE_STAGE:
            runs.save(job, stage=IDLE_STAGE, idle_until=idle_until)
        return None


def finish_check(name, fields, enqueue, rates=None):
    """Recheck approval, budget and queue after all network calls, under one lock."""
    with runs.lock(runs.BASE / "submit.lock", wait=True):
        p = current(name)
        if not p:
            return
        p.update(fields, checked=time.time())
        jobs = runs.history()
        own = reservations(jobs, name)
        live = [j for j in own if j["stage"] not in runs.END]
        claimed = completed_jobs(jobs) | {key for j in own for key in runs.matches(j)}
        p["pending"] = [k for k in dict.fromkeys(p["pending"]) if k not in claimed]
        seats = room(p, jobs)
        if any(j["stage"] in STOP_STAGES or j.get("failed_at") for j in own):
            p.update(
                enabled=False,
                message=RUN_STOP,
            )
        elif not seats and live:
            # Never revoke a final reservation while it is still in use.
            p.update(message="Waiting for active automatic matches")
        elif (
            len(own) >= p["limit"]
            or allocated(p, own) + p["reserve_cents"] > p["budget_cents"]
        ):
            p.update(enabled=False, message="Compute allowance allocated")
        elif not seats:
            p.update(message="Waiting for the GPU queue to clear")
        elif rates is not None and p["pending"]:
            offer = p["offer"]
            # Unprovisioned workers may still appear as free inventory.
            available = sum(o.get("available", 1) for o in matching(rates, offer))
            # The same detached process takes the next match on a warm GPU.
            # Only pay for capacity beyond those available workers.
            idle = sum(
                j["stage"] == IDLE_STAGE and j.get("idle_until", 0) > time.time()
                for j in live
            )
            count = min(
                seats,
                available - sum(not j.get("machine") for j in live),
                len(p["pending"]) - idle,
            )
            if count <= 0:
                p.update(
                    message="Reusing available GPUs"
                    if idle
                    else "Waiting for the selected GPU and rate"
                )
            else:
                keys = p["pending"][idle : idle + count]
                enqueue(
                    keys, offer, rates, p["minutes"], p.get("slots", 1), {}, policy=p
                )
                p.update(
                    message="Submitted " + ", ".join(keys),
                    pending=[k for k in p["pending"] if k not in keys],
                )
        write(p)


async def poll(app, offers, enqueue):
    p = read()
    if (
        not p["enabled"]
        or not current(p["id"])
        or time.time() - p.get("checked", 0) < INTERVAL
    ):
        return
    fields = {}
    rates = None
    try:
        ready, done, waiting = await feed(p["event"])
        # Persist changed TBA results, including playoff matches added after event load.
        synced = {
            k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
            for k, v in ready.items()
        }
        changed = [row for k, row in ready.items() if synced[k] != p["synced"].get(k)]
        if changed and current(p["id"]):
            await app.state.refresh_watch_matches(p["event"], changed)
        jobs = runs.history()
        done.update(completed_jobs(jobs))
        done.update(
            match
            for j in jobs
            if j.get("watch") == p["id"] and j["stage"] != "Skipped"
            for match in runs.matches(j)
        )
        pending = [key for key in ready if key not in done and key not in p["skip"]]
        fields.update(
            synced=synced,
            pending=pending,
            ready=len(ready),
            waiting_video=waiting,
            message="Waiting for a new completed match video",
        )
        if pending and room(p, jobs):
            check_timer(p["offer"], p["minutes"])
            fresh = await asyncio.to_thread(inventory, offers, p["offer"])
            # A manual run can finish during the provider request.
            latest = await completed_replays(p["event"])
            fields["pending"] = [key for key in pending if key not in latest]
            if fields["pending"]:
                rates = fresh
    except (
        HTTPException,
        httpx.HTTPError,
        aiosqlite.Error,
        OSError,
        KeyError,
        TypeError,
        ValueError,
    ):
        fields["message"] = (
            "Feed, database or provider unavailable. Retrying in two minutes."
        )
    await asyncio.to_thread(finish_check, p["id"], fields, enqueue, rates)


async def monitor(app, offers, enqueue):
    while True:
        await asyncio.sleep(5)
        try:
            await poll(app, offers, enqueue)
        except Exception:
            logging.getLogger(__name__).exception("Could not check event watch")
            await asyncio.sleep(INTERVAL)
