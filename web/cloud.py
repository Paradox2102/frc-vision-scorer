"""Local-only cloud controls. Prices and capacity are revalidated by the worker."""

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from deploy.runpod import cloud_accounts, cloud_pool, jarvis, lambda_cloud, marketplace
from deploy.runpod import cloud_run as runs
from deploy.runpod.cloud_selection import (
    NEARBY,
    approved_offer,
    area,
    matching,
    quote,
    ranked,
)
from deploy.runpod.jarvis import MATCH
from web import cloud_watch as watch

ApprovalKey = Annotated[str | None, Header(alias="Idempotency-Key")]


def local(request: Request):
    if (
        not request.client
        or request.client.host not in {"127.0.0.1", "::1"}
        or request.url.hostname not in {"localhost", "127.0.0.1", "::1"}
        or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
    ):
        raise HTTPException(403, "Manage rentals from the local scorer.")
    if request.method == "POST" and (
        request.headers.get("origin") != str(request.base_url).rstrip("/")
        or request.headers.get("content-type") != "application/json"
    ):
        raise HTTPException(403, "Use the local GPU dialog.")


WAITING = "Waiting"
MAX_OPEN = 20


@asynccontextmanager
async def lifespan(_app):
    worker = asyncio.create_task(pump())
    monitor = asyncio.create_task(watch.monitor(_app, offers, enqueue))
    try:
        yield
    finally:
        worker.cancel()
        monitor.cancel()
        await asyncio.gather(worker, monitor, return_exceptions=True)


router = APIRouter(
    prefix="/api/cloud", dependencies=[Depends(local)], lifespan=lifespan
)


def account_info(slug):
    name, names = cloud_accounts.PROVIDERS[slug]
    _, source = cloud_accounts.resolve(slug)
    info = {
        "slug": slug,
        "provider": name,
        "variable": names[0],
        "source": source,
        "saved": source == "Saved in Studio",
    }
    if slug == "jarvis":
        info.update(cli=bool(shutil.which("jl")), guard=watch.timeouts(name)["guard"])
    return info


@router.get("/accounts")
def accounts(request: Request):
    # No provider requests merely for opening the panel.
    try:
        data = [account_info(slug) for slug in cloud_accounts.PROVIDERS]
    except (OSError, UnicodeError):
        raise HTTPException(
            503, "Check the scorer's private account file permissions."
        ) from None
    return JSONResponse(
        {
            "accounts": data,
            "preview": getattr(request.app.state, "cloud_preview", False),
        },
        headers={"Cache-Control": "no-store"},
    )


def edit_account(slug, body):
    name = cloud_accounts.PROVIDERS[slug][0]
    action = body.get("action")
    if action == "check":
        try:
            if slug == "jarvis":
                jarvis.jl("status")["user"]["user_id"]
            elif slug == "lambda":
                lambda_cloud.request("GET", "/instance-types")["data"]
            else:
                marketplace.instances(slug)
        except (lambda_cloud.Unavailable, marketplace.Unavailable) as exc:
            raise HTTPException(503, str(exc)) from None
        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ):
            raise HTTPException(
                503, f"Could not check {name}. Verify your credentials and connection."
            ) from None
    elif action in ("save", "remove"):
        runs.BASE.mkdir(parents=True, exist_ok=True, mode=0o700)
        with runs.lock(runs.BASE / "submit.lock", wait=True):
            policy = watch.read()
            if (
                policy["enabled"]
                and policy["expires"] > time.time()
                and policy["offer"]["provider"] == name
            ) or any(
                j["offer"]["provider"] == name and j["stage"] not in runs.END
                for j in runs.history()
            ):
                raise HTTPException(
                    409,
                    "Stop this provider’s watch and wait for all runs and cleanup to finish first.",
                )
            cloud_accounts.store(
                slug, body.get("key", "") if action == "save" else None
            )
    else:
        raise HTTPException(400, "Choose save, check or remove.")
    return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})


@router.post("/accounts/{slug}")
async def change_account(slug: str, request: Request):
    # Avoid validation errors that echo the submitted key back to the browser.
    if slug not in cloud_accounts.PROVIDERS:
        raise HTTPException(404, "Unknown GPU account.")
    try:
        body = await request.json()
        if not isinstance(body, dict) or (
            body.get("action") == "save" and not body.get("key")
        ):
            raise ValueError()
        return await run_in_threadpool(edit_account, slug, body)
    except (ValueError, RecursionError):
        raise HTTPException(400, "Enter one valid API key without spaces.") from None
    except OSError:
        raise HTTPException(
            503, "Check the scorer's private account file permissions."
        ) from None


def readable_size(path):
    try:
        if path.is_file() and os.access(path, os.R_OK):
            return path.stat().st_size
    except (OSError, ValueError):
        pass
    return 0


@router.get("/model-preflight")
def model_preflight():
    """Local stat checks only. Never sign a URL, download or return a path."""
    from deploy.runpod.runpod_cli import WEIGHTS

    sizes = []
    for spec in WEIGHTS:
        if spec.required:
            path = runs.ROOT / spec.rel
            sizes.append(0 if path.is_symlink() else readable_size(path))
    blocked = []
    if any(n < 4096 for n in sizes):
        blocked.append("weights")
    # Worker processes read the environment at launch, even when the scorer
    # has previously imported huggingface_hub with different settings.
    offline = (
        os.getenv("HF_HUB_OFFLINE") or os.getenv("TRANSFORMERS_OFFLINE", "")
    ).upper() in {"1", "YES", "ON", "TRUE"}
    explicit = os.getenv("SAM3_CHECKPOINT")
    config = True
    size = 0
    try:
        if explicit:
            size = readable_size(Path(explicit).expanduser())
        else:
            from huggingface_hub import try_to_load_from_cache

            def cached(filename):
                path = try_to_load_from_cache("facebook/sam3", filename)
                return readable_size(Path(path)) if isinstance(path, str) else 0

            size = cached("sam3.pt")
            config = bool(cached("config.json"))
    except (ImportError, OSError, ValueError, RuntimeError):
        blocked.append("checkpoint")
    if (
        (explicit or offline)
        and (size < 4096 or not config)
        and "checkpoint" not in blocked
    ):
        blocked.append("checkpoint")
    return {
        "blocked": blocked,
        "weights_bytes": sum(sizes),
        "local_timeout": runs.LOCAL_UPLOAD_TIMEOUT,
        "checkpoint_bytes": size if size >= 4096 else None,
        "offline": offline,
        "cache_ready": bool(size >= 4096 and config),
    }


@router.get("/timeouts")
def timeouts(provider: str):
    if provider not in runs.PROVIDERS:
        raise HTTPException(400, "Unknown GPU provider.")
    return watch.timeouts(provider)


def regional_offers(rows, preferred):
    if preferred is None:
        return rows
    return [dict(row, area=area(row["region"])) for row in ranked(rows, preferred)]


@router.get("/offers")
def offers(provider: str | None = None, vm: bool = False, preferred: str | None = None):
    """Ask only the selected provider. Unconfigured accounts are independent."""
    if provider is not None and (
        not isinstance(provider, str) or provider not in runs.PROVIDERS
    ):
        raise HTTPException(400, "Unknown GPU provider.")
    if vm and provider != "Jarvis Labs":
        raise HTTPException(400, "Select Jarvis Labs for VM inventory.")
    if preferred is not None and preferred not in NEARBY:
        raise HTTPException(400, "Unknown region preference.")
    if provider is None:
        # Backwards-compatible discovery for clients without a provider selector.
        result = []
        for name in runs.PROVIDERS:
            try:
                result.extend(offers(name))
            except HTTPException:
                continue
        return regional_offers(result, preferred)
    try:
        if provider == "Lambda Cloud" and not lambda_cloud.token():
            raise HTTPException(
                503,
                "Lambda Cloud is not configured. Open GPU accounts or set LAMBDA_API_KEY in the private root .env, then refresh rates.",
            )
        rates = runs.PROVIDERS[provider].rates
        return regional_offers(rates(vm=True) if vm else rates(), preferred)
    except (lambda_cloud.Unavailable, marketplace.Unavailable) as e:
        raise HTTPException(503, str(e)) from None
    except (
        subprocess.SubprocessError,
        OSError,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        OverflowError,
    ):
        raise HTTPException(
            503,
            f"Could not check {provider} rates. Check the local account and connection.",
        ) from None


@router.get("/jobs")
def jobs():
    return runs.history()


def recover():
    # A waiting job already has explicit authorization. Never relaunch a rental.
    for j in jobs():
        if j["stage"] not in runs.END and j["stage"] != WAITING:
            try:
                directory = runs.BASE / j["id"]
                with runs.lock(directory / "worker.lock"):
                    # A detached worker may have finished, deferred video prep,
                    # or acquired a rental since the initial directory scan.
                    j = json.loads((directory / "job.json").read_text())
                    if j["stage"] in runs.END or j["stage"] == WAITING:
                        continue
                    if j["stage"] == "Queued" and not (
                        j.get("rental_start") or j.get("key_pending")
                    ):
                        runs.save(
                            j, stage="Failed", failed_at="Startup", finished=time.time()
                        )
                        continue
                runs.launch(j)
            except BlockingIOError:
                pass


def ready_queue():
    """Expire stale approvals even during a capacity or provider outage."""
    opened = []
    now = time.time()
    for job in reversed(jobs()):
        if job["stage"] in runs.END:
            continue
        if job["stage"] == WAITING:
            if now >= job["expires"]:
                runs.save(
                    job,
                    stage="Failed",
                    failed_at="Queue approval expired",
                    finished=now,
                )
                continue
            if job.get("watch") and not watch.current(job["watch"]):
                runs.save(job, stage="Cancelled", finished=now)
                continue
            if job.get("retry_after", 0) > now:
                continue
        opened.append(job)
    return opened


def dispatch(available):
    """Called under submit.lock. Re-read state so a cancelled job cannot start."""
    opened = ready_queue()
    running = [j for j in opened if j["stage"] != WAITING]
    for job in opened:
        if job["stage"] != WAITING:
            continue
        now = time.time()
        if now >= job["expires"]:
            runs.save(
                job, stage="Failed", failed_at="Queue approval expired", finished=now
            )
            continue
        if (
            (job.get("watch") and any(j.get("watch") != job["watch"] for j in running))
            or len(running) >= job["slots"]
            or any(j["stage"] == "Cleanup required" for j in running)
        ):
            return
        # Preflight workers still appear as free capacity at the provider.
        approval = job.get("approval", job["offer"])
        for current in matching(available, approval):
            reserved = sum(
                1
                for j in running
                if not j.get("machine") and quote(j["offer"]) == quote(current)
            )
            if current.get("available", 2) > reserved:
                break
        else:
            runs.save(job, reason="Waiting for approved GPU and rate")
            return
        if approval.get("flexible"):
            job.update(approval=approval, offer=quote(current))
        job.pop("reason", None)
        job.pop("retry_after", None)
        runs.save(job, stage="Queued", started=now, deadline=now + job["minutes"] * 60)
        try:
            runs.launch(job)
            running.append(job)
        except OSError:
            runs.save(job, stage="Failed", failed_at="Startup", finished=time.time())


def retry_cleanup(job):
    # Native rentals already have a dedicated monitor. A key-only failure
    # before create, an API rental or a separate guard needs the worker cleanup path.
    if job.get("native_account") and job.get("rental_start"):
        return
    if time.time() < job.get("cleanup_retry_at", 0):
        return
    directory = runs.BASE / job["id"]
    orphan = job["stage"] != "Cleanup required"
    if orphan:
        # Detached workers hold this lock continuously, including preflight
        # and release. Never create a replacement for a missing lock inode.
        worker = directory / "worker.lock"
        if (
            job["offer"]["provider"] not in {"Lambda Cloud", "RunPod", "Vast.ai"}
            or not (
                job.get("key_pending")
                or (job.get("rental_start") and not job.get("released"))
            )
            or not worker.is_file()
            or worker.is_symlink()
        ):
            return
    try:
        with runs.lock(directory / "worker.lock", existing=orphan):
            # The failed worker might have finished since our snapshot.
            from json import loads

            latest = loads((directory / "job.json").read_text())
            if latest != job:
                return
            if orphan:
                service = job["offer"]["provider"].removesuffix(" Cloud")
                job.update(
                    stage="Cleanup required",
                    cleanup_failed=True,
                    failed_at=job.get("failed_at") or f"{service} worker interrupted",
                    reason=f"Worker exited. Verifying {service} instance and key release.",
                )
            runs.save(job, cleanup_retry_at=time.time() + 60)
    except BlockingIOError:
        return
    runs.launch(job)


def retry_import(job):
    """Called under submit.lock. Schedule only the local half of a released job."""
    directory = runs.BASE / job["id"]
    try:
        with runs.lock(directory / "worker.lock"):
            if json.loads((directory / "job.json").read_text()) != job:
                return False
            if (
                not runs.pending_import(job)
                or job.get("key_pending")
                or not job.get("released")
            ):
                return False
            job.pop("finished", None)
            runs.save(job, stage=runs.WAIT_IMPORT, import_retry_at=time.time() + 30)
        runs.launch(job)
        return True
    except BlockingIOError:
        return False


def tick():
    if not runs.BASE.is_dir():
        return
    with runs.lock(runs.BASE / "submit.lock", wait=True):
        pending = ready_queue()
        for job in pending:
            if job["stage"] == runs.WAIT_IMPORT:
                if time.time() >= job.get("import_retry_at", 0):
                    retry_import(job)
            else:
                retry_cleanup(job)
        waiting = [j for j in pending if j["stage"] == WAITING]
        if not waiting or len(pending) - len(waiting) >= waiting[0]["slots"]:
            return
        if any(j["stage"] == "Cleanup required" for j in pending):
            return
    rates = watch.inventory(offers, waiting[0]["offer"])
    with runs.lock(runs.BASE / "submit.lock", wait=True):
        dispatch(rates)


async def pump():
    """The server owns dispatch, independent of browser polling."""
    while True:
        await asyncio.sleep(5)
        try:
            await asyncio.to_thread(tick)
        except (HTTPException, OSError, ValueError):
            logging.getLogger(__name__).exception("Could not check cloud queue")
            await asyncio.sleep(25)


@dataclass(frozen=True)
class Approval:
    path: Path
    digest: str

    def lookup(self):
        if not self.path.exists():
            return None
        record = json.loads(self.path.read_text())
        if record["digest"] != self.digest:
            raise HTTPException(
                409, "Approval key already used for a different request."
            )
        return record["id"]

    def reserve(self, name):
        # Publish before the job or policy can become runnable. A crash in
        # between fails closed: a missing target cannot renew the approval.
        self.path.parent.mkdir(mode=0o700, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"digest": self.digest, "id": name}))
        tmp.replace(self.path)


def approval(key, route, body):
    if key is None:
        return None
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", key):
        raise HTTPException(400, "Invalid Idempotency-Key.")
    token = hashlib.sha256(key.encode()).hexdigest()
    try:
        payload = json.dumps([route, body], sort_keys=True, allow_nan=False)
    except ValueError:
        raise HTTPException(400, "Invalid approval payload.") from None
    return Approval(
        runs.BASE / "approvals" / (token + ".json"),
        hashlib.sha256(payload.encode()).hexdigest(),
    )


def prior_job(receipt):
    name = receipt.lookup() if receipt else None
    if name:
        for job in jobs():
            if job["id"] == name:
                return job
        raise HTTPException(
            409, "Original job unavailable. Check GPU runs before retrying."
        )


@router.post("/jobs")
def submit(body: dict, idempotency_key: ApprovalKey = None):
    receipt = approval(idempotency_key, "jobs", body)
    if receipt:
        runs.BASE.mkdir(parents=True, exist_ok=True, mode=0o700)
        with runs.lock(runs.BASE / "submit.lock", wait=True):
            if prior := prior_job(receipt):
                return prior
    match, offer = body.get("match"), body.get("offer")
    minutes = body.get("minutes")
    extra = body.get("more", [])
    slots = body.get("slots", 2 if body.get("alongside") else 1)
    if (
        not isinstance(extra, list)
        or len(extra) >= MAX_OPEN
        or type(slots) is not int
        or slots not in (1, 2)
        or type(minutes) is not int
        or minutes not in watch.JOB_MINUTES
        or any(
            not isinstance(m, str) or not MATCH.fullmatch(m) for m in [match, *extra]
        )
    ):
        raise HTTPException(400, "Invalid match, batch size or time limit.")
    keys = [match, *extra]
    if len(set(keys)) != len(keys) or len({m.split("_")[0] for m in keys}) != 1:
        raise HTTPException(409, "Choose distinct matches from one event.")
    if not isinstance(offer, dict) or not offer.get("provider"):
        raise HTTPException(400, "Choose a GPU provider.")
    workers = body.get("workers")
    if workers is not None and (
        not cloud_pool.supported(offer)
        or slots != 1
        or type(workers) is not int
        or not 1 <= workers <= min(3, len(keys))
        or len(keys) < 2
    ):
        raise HTTPException(
            400, "Select one RTX PRO 6000 and one to three workers for this batch."
        )
    rates = watch.inventory(offers, offer)
    selected = approved_offer(rates, offer)
    if not selected:
        raise HTTPException(409, "Expired rate. Refresh GPU choices.")
    watch.check_timer(selected, minutes)
    runs.BASE.mkdir(parents=True, exist_ok=True, mode=0o700)
    with runs.lock(runs.BASE / "submit.lock", wait=True):
        if prior := prior_job(receipt):
            return prior
        active = [j for j in jobs() if j["stage"] not in runs.END]
        if sum(len(runs.open_matches(j)) for j in active) + len(keys) > MAX_OPEN or any(
            runs.open_matches(j).intersection(keys) or j["stage"] == "Cleanup required"
            for j in active
        ):
            raise HTTPException(
                409, "Duplicate match, cleanup needed or queue exceeds 20 open matches."
            )
        if sorted(j["id"] for j in active) != body.get("alongside", []):
            raise HTTPException(409, "Active jobs changed. Check the queue and retry.")
        if "slots" not in body and len(active) >= 2:
            raise HTTPException(409, "Select a queue mode.")
        return enqueue(keys, selected, rates, minutes, slots, body, receipt=receipt)


def enqueue(
    keys,
    offer,
    rates,
    minutes,
    slots,
    body,
    policy=None,
    *,
    benchmark=False,
    receipt=None,
):
    """Caller holds submit.lock and has validated prices and capacity."""
    now = time.time()
    mode = "standard" if policy else body.get("analysis_mode", "standard")
    if mode not in ("standard", "batch", "parallel"):
        raise HTTPException(400, "Unknown analysis mode.")
    batch = uuid.uuid4().hex
    created = []
    workers = None if policy else body.get("workers")
    try:
        for index, key in enumerate(keys[:1] if workers else keys):
            name = "frc-" + uuid.uuid4().hex[:16]
            (runs.BASE / name).mkdir(mode=0o700)
            job = {
                "id": name,
                "batch": batch,
                "analysis_mode": mode,
                "match": key,
                "offer": quote(offer),
                "created": now + index * 0.00001,
                "stage": WAITING,
                "minutes": minutes,
                "expires": now + 24 * 3600,
                "slots": slots,
                "config": {
                    # GPU offers, the shared encoder and historical planner samples
                    # describe SAM 3 even when the local scorer defaults to detector.
                    "tracking_backend": "sam3",
                    "auto_period_only": body.get("auto") is True,
                    "field_wireframe_overlay": body.get("overlay") is True,
                    "parallel_analysis": mode == "parallel",
                },
            }
            if (policy or body).get("allow_local_sam3") is True:
                job["allow_local_sam3"] = True
            if benchmark:
                job["benchmark"] = True
                # Keep the throughput benchmark comparable with its recorded runs.
                job["config"]["whole_match"] = False
                if workers in (4, 5, 6) and body.get("balanced") is True:
                    job["balanced"] = True
                    job["config"]["sam3_frame_load_workers"] = 4
                    if body.get("shared_sam3") is True:
                        job["shared_sam3"] = True
                        if body.get("predictive_sam3") is True:
                            job["predictive_sam3"] = True
                            if (
                                body.get("adaptive_sam3") is True
                                and keys[0] == "2026cur_qm8"
                            ):
                                job["adaptive_sam3"] = True
                                if body.get("continuity") is True:
                                    job["continuity"] = True
                                    if body.get("pipeline") is True:
                                        job["pipeline"] = True
                                        if body.get("scheduled_memory") is True:
                                            job["scheduled_memory"] = True
            if workers:
                job["workers"] = workers
                job["tasks"] = cloud_pool.plan(name, keys, workers, benchmark=benchmark)
            if policy:
                job["watch"] = policy["id"]
                job["expires"] = policy["expires"]
                if policy.get("reuse_gpu"):
                    job.update(reuse_gpu=True, idle_minutes=policy["idle_minutes"])
            if receipt and not created:
                receipt.reserve(name)
            runs.save(job)
            created.append(job)
    except OSError:
        for j in created:
            (runs.BASE / j["id"] / "job.json").unlink(missing_ok=True)
        raise
    dispatch(rates)
    return next(j for j in jobs() if j["id"] == created[0]["id"])


@router.get("/watch")
def watch_status():
    return watch.status()


@router.get("/watch/{event}/preview")
async def watch_preview(event: str):
    return await watch.preview(event)


@router.post("/watch")
async def start_watch(body: dict, idempotency_key: ApprovalKey = None):
    return await watch.enable(body, offers, approval(idempotency_key, "watch", body))


@router.post("/watch/stop")
def stop_watch(body: dict):
    return watch.disable(body.get("id"))


@router.post("/jobs/{name}/import")
def import_only(name: str):
    if not runs.BASE.is_dir():
        raise HTTPException(404, "No GPU runs.")
    with runs.lock(runs.BASE / "submit.lock", wait=True):
        job = next((j for j in jobs() if j["id"] == name), None)
        if (
            job
            and job["stage"] in ("Failed", "Cancelled", runs.WAIT_IMPORT)
            and retry_import(job)
        ):
            return job
        raise HTTPException(409, "No released archive available for import.")


@router.post("/jobs/{name}/stop")
def stop(name: str):
    if not runs.BASE.is_dir():
        raise HTTPException(409, "No active job.")
    with runs.lock(runs.BASE / "submit.lock", wait=True):
        job = next((j for j in jobs() if j["id"] == name), None)
        if not job or job["stage"] in runs.END:
            raise HTTPException(409, "No active job.")
        if job["stage"] in (runs.WAIT_IMPORT, "Importing results"):
            raise HTTPException(409, "GPU released. Local import is pending.")
        if job["stage"] == WAITING:
            runs.save(job, stage="Cancelled", finished=time.time())
        elif job["stage"] == "Cleanup required":
            runs.launch(job)
        else:
            (runs.BASE / name / "cancel").touch()
        return {"ok": True}
