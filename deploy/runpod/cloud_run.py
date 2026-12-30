"""Detached worker. Prepare before renting and always reconcile the rental."""

import asyncio
import fcntl
import hashlib
import http.client
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from pathlib import Path
from subprocess import CalledProcessError
from urllib.parse import urlsplit

from launcher.weights import required_weights

from .cloud_provider import PROVIDERS
from .jarvis import ROOT, ScorerBusy, pull, remote_cmd

BASE = ROOT / ".parallax-dev/cloud"
END = {"Complete", "Cancelled", "Failed", "Skipped"}
WAIT_IMPORT = "Waiting for local scorer"
MODULE = "deploy.runpod.cloud_run"
# Studio sends the current checkout, unlike the separate legacy pod CLI bundle.
# These are also the only model files needed in the upload.
CLOUD_WEIGHTS = frozenset(required_weights(local=True)) | {
    "models/fuel_yolo26s.pt",
    "models/fuel_launch_net.pt",
}


def save(job, **fields):
    job.update(fields)
    d = BASE / job["id"]
    tmp = d / "job.tmp"
    tmp.write_text(json.dumps(job))
    tmp.replace(d / "job.json")


def history():
    return sorted(
        (json.loads(p.read_text()) for p in BASE.glob("*/job.json")),
        key=lambda j: j["created"],
        reverse=True,
    )


def lock(path, wait=False, *, existing=False):
    handle = path.open("r+" if existing else "a")
    fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    return handle


def launch(job):
    directory = BASE / job["id"]
    cmd = [sys.executable, "-m", MODULE, job["id"]]
    if sys.platform == "darwin":
        cmd = ["caffeinate", "-i", *cmd]
    with (directory / "worker.log").open("a") as log:
        subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            cwd=ROOT,
        )


async def roster(event, *, live=False):
    from web import tba

    return (not live and tba.load_local_event(event)) or dict(
        zip(
            ("event", "teams", "matches"),
            await asyncio.gather(
                tba.get_event(event),
                tba.get_event_teams(event),
                tba.get_event_matches(event),
            ),
        )
    )


def calibration_files(event):
    uploads = ROOT / "web/uploads"
    cal = list(uploads.glob(f"calibration_{event}_*.json"))
    if not cal:
        raise ValueError("No saved cameras")
    # Versions contain camera geometry. Separate status records tell the
    # remote scorer these versions have already been reviewed.
    cal.extend(uploads.glob(f"calibration_auto_{event}_*.json"))
    layout = uploads / f"composite_layout_{event}.json"
    return cal + ([layout] if layout.exists() else [])


def pack_inputs(directory, members):
    """Keep four independent SSH streams balanced, even with large weights."""
    paths = [directory / f"inputs-{i}.tar" for i in range(4)]
    with ExitStack() as stack:
        archives = [stack.enter_context(tarfile.open(p, "w")) for p in paths]
        for name, path in sorted(
            members.items(), key=lambda pair: -pair[1].stat().st_size
        ):
            min(archives, key=lambda arc: arc.offset).add(
                path, arcname=name, recursive=False
            )
    return paths


def stage_inputs(directory, members):
    """Ship the installer, Python sources and judge adapter before large assets."""
    first = directory / "inputs-setup.tar"
    remaining = {}
    with tarfile.open(first, "w") as archive:
        for name, path in members.items():
            if name.startswith(("frc/deploy/runpod/", "frc/web/")) or name.endswith(
                "_e4b_v3.tar"
            ):
                archive.add(path, arcname=name, recursive=False)
            else:
                remaining[name] = path
    return [first, *pack_inputs(directory, remaining)]


def upload_inputs(ssh, paths):
    # Each regular file belongs to exactly one archive. Wait for every tar
    # before starting inference. Reap all siblings on failure or cancellation.
    workers = []
    deadline = time.monotonic() + 1500
    try:
        for path in paths:
            with path.open("rb") as stream:
                workers.append(
                    subprocess.Popen(
                        remote_cmd(ssh, "tar -xf - -C /home"), stdin=stream
                    )
                )
        for proc in workers:
            if proc.wait(timeout=max(0, deadline - time.monotonic())):
                raise RuntimeError("Input transfer failed")
    finally:
        for proc in workers:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def matches(job):
    return list(dict.fromkeys(t["match"] for t in job.get("tasks") or [job]))


def open_matches(job):
    """Imported tasks remain visible in a session's history, outside the queue."""
    return {t["match"] for t in job.get("tasks") or [job] if not t.get("replay")}


class VideoPending(Exception):
    """A TBA recording can appear before it is downloadable."""


def scorer_url():
    """Use the originating scorer's port, never a host supplied by a job."""
    port = int(os.environ.get("FRC_PORT", "8004"))
    if not 1 <= port <= 65535:
        raise ValueError("Invalid scorer port")
    return f"http://127.0.0.1:{port}"


def check_bundle(members, checkpoint):
    """Reject missing runtime files and Git LFS placeholders before renting."""
    for rel in sorted(CLOUD_WEIGHTS):
        name = "frc/" + rel
        path = members.get(name)
        if not path or not path.is_file() or path.stat().st_size < 4096:
            raise ValueError(f"Missing or unhydrated model: {name}")
    if not checkpoint.is_file() or checkpoint.stat().st_size < 4096:
        raise ValueError("Missing or unhydrated SAM 3 checkpoint")
    for rel in (
        "parallax",
        "web/app.py",
        "web/cloud.py",
        "web/cloud_watch.py",
        "deploy/runpod/cloud_run.py",
        "deploy/runpod/cloud_pool.py",
        "deploy/runpod/cloud_selection.py",
        "deploy/runpod/bootstrap.sh",
        "deploy/runpod/serve.sh",
        "deploy/runpod/setup_gemma_judge.sh",
    ):
        if "frc/" + rel not in members:
            raise ValueError(f"Missing scorer runtime file: {rel}")


def match_inputs(job, directory):
    """Recheck current roster, calibration and footage for every match."""
    from launcher import dev

    match = job["match"]
    event = match.split("_")[0]
    if job.get("watch") or job.get("benchmark"):
        # Check calibration without changing the event in the operator's UI.
        # The roster and every recording are verified below.
        dev.check_calibration(scorer_url(), event)
    else:
        dev.ready(scorer_url(), match)
    import httpx

    try:
        data = asyncio.run(roster(event, live=bool(job.get("watch"))))
    except httpx.HTTPError as exc:
        # A watch rechecks TBA after admission. Share the bounded, unpaid
        # preflight retry budget with video delays, never retry auth failures.
        if job.get("watch") and (
            isinstance(exc, httpx.TransportError)
            or isinstance(exc, httpx.HTTPStatusError)
            and (
                exc.response.status_code in (408, 429)
                or exc.response.status_code >= 500
            )
        ):
            raise VideoPending() from exc
        raise
    from web.field.auto_calibrate import local_video_for

    videos = {}
    for key in matches(job):
        row = next(
            (m for m in data["matches"] if isinstance(m, dict) and m.get("key") == key),
            {},
        )
        if job.get("watch"):
            from web.cloud_watch import completed_video

            if not completed_video(row, event):
                raise VideoPending()
        if not any(
            v.get("type") == "youtube" and v.get("key") for v in row.get("videos", [])
        ) or any(
            len(row["alliances"][side]["team_keys"]) != 3 for side in ("red", "blue")
        ):
            raise ValueError(f"Missing recording or roster for {key}")
        try:
            dev.prepare(key, None)
        except (ValueError, subprocess.SubprocessError) as exc:
            if job.get("watch"):
                raise VideoPending() from exc
            raise
        video = local_video_for(key)
        if (
            not video
            or video.is_symlink()
            or not video.resolve().is_relative_to(ROOT / "data")
        ):
            raise ValueError("No local recording")
        videos[f"frc/data/videos/{key}.mp4"] = video
    fixture = directory / "event.json"
    fixture.write_text(json.dumps(data))
    videos[f"frc/data/local_events/{event}.json"] = fixture
    for p in calibration_files(event):
        if p.is_symlink():
            raise ValueError("Unexpected input link")
        videos["frc/" + str(p.relative_to(ROOT))] = p
    return videos


def prepare(job, directory):
    from web.field.sam3_checkpoint import resolve_sam3_checkpoint

    videos = match_inputs(job, directory)
    checkpoint = Path(resolve_sam3_checkpoint(multiplex=False)).resolve()
    # Only tracked application files and this match's inputs. Never send .env,
    # credentials, local replay archives, the checkout history or the local DB.
    files = (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--",
                "parallax",
                "launcher",
                "web",
                "deploy/runpod",
                "scripts",
                "tools",
                "data/field",
                *sorted(CLOUD_WEIGHTS),
                "pyproject.toml",
            ],
            cwd=ROOT,
        )
        .decode()
        .split("\0")
    )
    # Tracked paths can still match ignore rules (for example, after a
    # forced add). Apply those exclusions again at the upload boundary.
    excluded = set(
        subprocess.check_output(
            ["git", "ls-files", "-ci", "--exclude-standard", "-z"], cwd=ROOT
        )
        .decode()
        .split("\0")
    )
    members = {}
    for rel in set(
        files
        + [
            "web/scouting/ratings.py",
            "web/cloud.py",
            "web/cloud_watch.py",
            "deploy/runpod/cloud_run.py",
            "deploy/runpod/cloud_pool.py",
            "deploy/runpod/shared_sam3.py",
            "deploy/runpod/profile_sam3.py",
            "deploy/runpod/temporal_sam3.py",
            "deploy/runpod/attention_sam3.py",
            "web/field/identity_continuity.py",
            "web/field/hindsight/participation.py",
            "web/field/hindsight/weighted.py",
            "deploy/runpod/start_pool.sh",
            "deploy/runpod/cloud_provider.py",
            "deploy/runpod/cloud_selection.py",
            "deploy/runpod/cloud_accounts.py",
            "deploy/runpod/marketplace.py",
            "deploy/runpod/lambda_cloud.py",
        ]
    ):
        p = ROOT / rel
        if (
            rel
            and rel not in excluded
            and p.is_file()
            and not p.is_symlink()
            and not p.name.startswith(".env")
        ):
            members["frc/" + rel] = p
    members.update(videos)
    check_bundle(members, checkpoint)
    bundle = stage_inputs(directory, members)
    with checkpoint.open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    return bundle, checkpoint, digest


ENV = "set -e; cd /home/frc; export FRC_WS=/home AUTO_CALIB_ON_LOAD=0 SAM3_CHECKPOINT=/home/sam3.pt; source deploy/runpod/pod_env.sh; "


def model_url(digest):
    """Keep Hub credentials on the Mac. Only accept a matching, signed CDN object."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    try:
        metadata = get_hf_file_metadata(
            hf_hub_url("facebook/sam3", "sam3.pt"), timeout=8
        )
        url = metadata.location
        parsed = urlsplit(url)
        if (
            metadata.etag == digest
            and parsed.scheme == "https"
            and parsed.query
            and (parsed.hostname or "").endswith(".hf.co")
            and parsed.username is None
            and parsed.port in (None, 443)
            and not parsed.fragment
            and url.isprintable()
            and '"' not in url
            and chr(92) not in url
        ):
            return url
    except Exception:  # noqa: BLE001 - offline or custom checkpoint, use the local copy
        return None
    return None


def probe_checkpoint(url, checkpoint):
    """Bounded GET from this host, using the signed object without Hub credentials."""
    parsed = urlsplit(url)
    size = checkpoint.stat().st_size
    count = min(size, 65536)
    if not count:
        return False
    with checkpoint.open("rb") as stream:
        prefix = stream.read(count)
    connection = http.client.HTTPSConnection(parsed.hostname, timeout=8)
    try:
        connection.request(
            "GET",
            parsed.path + "?" + parsed.query,
            headers={"Range": f"bytes=0-{count - 1}", "Accept-Encoding": "identity"},
        )
        with connection.getresponse() as response:
            if response.status == 206:
                if response.getheader("Content-Range") != f"bytes 0-{count - 1}/{size}":
                    return False
            elif response.status != 200 or response.getheader("Content-Length") != str(
                size
            ):
                return False
            return len(prefix) == count and response.read(count) == prefix
    finally:
        connection.close()


def verify_download(inputs, allow_local, update):
    """The signed URL lives only in memory. Never include request errors in logs."""
    _, checkpoint, digest = inputs
    update(stage="Verifying SAM 3 download before rental")
    url = model_url(digest)
    if url:
        try:
            if not probe_checkpoint(url, checkpoint):
                url = None
        except Exception:  # noqa: BLE001 - network errors can contain signed URLs
            url = None
    update(sam3_probe="verified" if url else "unavailable")
    if not url and not allow_local:
        raise RuntimeError("SAM 3 download unavailable before rental")
    return (*inputs, url, allow_local)


LOCAL_UPLOAD_TIMEOUT = 2400
# The multi-GB checkpoint competes with the scorer installer for bandwidth.
# Give an active download time to finish, but stop a stalled transfer early.
CDN_TIMEOUT = 900
CDN_ERRORS = {
    6: "The GPU could not resolve the model host.",
    7: "The GPU could not connect to the model host.",
    18: "The model download was incomplete.",
    22: "The model host rejected the GPU download.",
    23: "The GPU could not save the model.",
    28: "The GPU download stalled or timed out.",
    60: "The GPU could not verify the model host certificate.",
    90: "The downloaded model failed verification or installation.",
    255: "The SSH connection failed during model download.",
}


def upload_checkpoint(ssh, checkpoint, verify, update):
    """Read the shared file offset consumed by SSH, without buffering the model."""
    total = checkpoint.stat().st_size
    start = time.monotonic()
    previous = start
    sent = 0
    update(
        stage="Sending local SAM 3 checkpoint",
        model_source="Local",
        sam3_bytes=0,
        sam3_total=total,
        sam3_mbps=None,
        sam3_verified=False,
    )
    with checkpoint.open("rb", buffering=0) as stream:
        proc = subprocess.Popen(
            remote_cmd(ssh, "umask 077; cat > /home/sam3.tmp && " + verify),
            stdin=stream,
        )
        try:
            while True:
                remaining = LOCAL_UPLOAD_TIMEOUT - (time.monotonic() - start)
                if remaining <= 0:
                    raise TimeoutError("Local SAM 3 upload timed out")
                try:
                    code = proc.wait(timeout=min(1, remaining))
                except subprocess.TimeoutExpired:
                    code = None
                now = time.monotonic()
                offset = stream.tell()
                rate = (offset - sent) * 8 / 1e6 / max(now - previous, 0.001)
                update(
                    sam3_bytes=offset,
                    sam3_mbps=round(rate, 2),
                    sam3_verified=code == 0 and offset == total,
                )
                previous, sent = now, offset
                if code is not None:
                    if code or offset != total:
                        raise RuntimeError(
                            "Local SAM 3 transfer or verification failed"
                        )
                    return
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def send_inputs(ssh, inputs, update):
    bundle, checkpoint, digest, url, allow_local = inputs
    update(stage="Installing scorer while sending models and video")

    def verify(source):
        return f"echo '{digest}  {source}' | sha256sum --check --status && mv {source} /home/sam3.pt"

    # Send the short-lived link over SSH stdin, never argv, files or logs.
    fetch = None
    try:
        if url:
            started = time.monotonic()
            fetch = subprocess.Popen(
                remote_cmd(
                    ssh,
                    "umask 077; curl -qsf --proto =https --connect-timeout 20 "
                    "--speed-time 60 --speed-limit 32768 --retry 2 --retry-max-time 90 "
                    f"--max-time {CDN_TIMEOUT} --config - -o /home/sam3.cdn || exit $?; "
                    + verify("/home/sam3.cdn")
                    + " || exit 90",
                ),
                stdin=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            with suppress(BrokenPipeError), fetch.stdin:
                fetch.stdin.write(('url = "' + url + '"' + chr(10)).encode())
        upload_inputs(ssh, bundle)
        if fetch:
            try:
                remaining = CDN_TIMEOUT + 60 - (time.monotonic() - started)
                code = fetch.wait(timeout=max(0, remaining))
                if code == 0:
                    update(model_source="Verified CDN", sam3_verified=True)
                    return
            except subprocess.TimeoutExpired:
                code = 28
            # Emit only a local diagnostic, never curl output or the signed URL.
            update(
                sam3_download_error=CDN_ERRORS.get(
                    code, "Remote model download failed."
                )
            )
    finally:
        if fetch and fetch.poll() is None:
            fetch.kill()
            fetch.wait()
    if not allow_local:
        update(stage="Remote SAM 3 download failed")
        raise RuntimeError("Remote model unavailable and local fallback not approved")
    upload_checkpoint(ssh, checkpoint, verify("/home/sam3.tmp"), update)


def setup(
    ssh,
    inputs,
    update,
    *,
    batch=False,
    workers=1,
    balanced=False,
    shared=False,
    predictive=False,
    adaptive=False,
    continuity=False,
    pipeline=False,
    scheduled_memory=False,
):
    paths, *model = inputs
    update(stage="Sending scorer and judge adapter", upload_start=time.time())
    upload_inputs(ssh, paths[:1])
    update(setup_start=time.time())
    # The reference driver records a Git revision. Create one for this isolated snapshot.
    bootstrap = ENV + (
        f"export FRC_BATCH_REPLAY={int(batch)}; "
        "bash deploy/runpod/bootstrap.sh --no-vllm --no-start --wait-for-inputs 3<&0 </dev/null; "
        "test -x .venv-gemma4/bin/python; git init -q; git add parallax; "
        "git -c user.name=Parallax -c user.email=worker@localhost commit -qm snapshot; "
        + (
            f"bash deploy/runpod/start_pool.sh {workers}"
            + (" --balanced" if balanced else "")
            + (" --shared" if shared else "")
            + (" --predictive" if predictive else "")
            + (" --adaptive" if adaptive else "")
            + (" --continuity" if continuity else "")
            + (" --pipeline" if pipeline else "")
            + (" --scheduled-memory" if scheduled_memory else "")
            if workers > 1
            else "bash deploy/runpod/serve.sh start"
        )
    )
    # The smoke test imports web.app and resolves model paths at import time.
    # Only signal readiness after all archives and the SAM checksum succeed.
    remote = subprocess.Popen(remote_cmd(ssh, bootstrap), stdin=subprocess.PIPE)
    try:
        send_inputs(ssh, (paths[1:], *model), update)
        update(stage="Finishing scorer setup", upload_end=time.time())
        remote.communicate(b"ready\n", timeout=1800)
        if remote.returncode:
            raise RuntimeError("Scorer setup failed")
    finally:
        if remote.poll() is None:
            remote.kill()
            remote.wait()
        remote.stdin.close()


def process(job, ssh, bundle, update):
    setup(
        ssh,
        bundle,
        update,
        batch=job.get("analysis_mode") in ("batch", "parallel"),
        workers=job.get("workers", 1),
        balanced=job.get("balanced", False),
        shared=job.get("shared_sam3", False),
        predictive=job.get("predictive_sam3", False),
        adaptive=job.get("adaptive_sam3", False),
        continuity=job.get("continuity", False),
        pipeline=job.get("pipeline", False),
        scheduled_memory=job.get("scheduled_memory", False),
    )
    if job.get("tasks"):
        from .cloud_pool import process_pool

        return process_pool(job, ssh, update, ENV)
    process_one(job, ssh, update)


def scorer_failure(record):
    """Only expose local messages. Remote errors can include private inputs."""
    error = str(record.get("error", "")).lower() if isinstance(record, dict) else ""
    if "invalid load key" in error:
        return "The scorer could not load model weights. Check Git LFS before retrying."
    if "cuda out of memory" in error:
        return "The GPU ran out of memory. Try a GPU with more VRAM."
    if error.startswith("submit failed"):
        return "The remote scorer could not start the video submission."
    if error.startswith("event load failed"):
        return "The remote scorer could not load the event."
    if error.startswith("server busy"):
        return "The remote scorer was busy with another match."
    if isinstance(record, dict) and record.get("status") == "done":
        return "The remote run ended but its result could not be verified."
    return "The remote scorer stopped before returning a verified result."


def process_one(job, ssh, update):
    from .cloud_pool import progress_fields

    update(
        stage="Processing match", phase="Starting scorer", processing_start=time.time()
    )
    config = shlex.quote(json.dumps(job["config"]))
    cmd = (
        ENV
        + f"./parallax dev run {job['match']} --name {job['id']} --config-json {config}"
    )

    def read_record():
        raw = subprocess.check_output(
            remote_cmd(ssh, f"cat /home/frc/.parallax-dev/runs/{job['id']}/job.json"),
            timeout=10,
            stderr=subprocess.DEVNULL,
        )
        return json.loads(raw)

    # Poll the same atomic job record used by the reference CLI. Monitoring
    # can fail independently of the match (e.g. before the first record).
    with subprocess.Popen(remote_cmd(ssh, cmd)) as remote:
        try:
            while remote.poll() is None:
                try:
                    remote.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    try:
                        fields = progress_fields(job, read_record())
                    except (ValueError, subprocess.SubprocessError, OSError):
                        fields = {"poll_failed": True}
                    update(**fields)
            if remote.returncode:
                # Submission can fail before the first 15-second progress poll.
                try:
                    record = read_record()
                except (ValueError, subprocess.SubprocessError, OSError):
                    record = None
                update(scorer_error=scorer_failure(record))
                raise RuntimeError("Remote scorer failed")
        finally:
            if remote.poll() is None:
                remote.kill()
    update(stage="Retrieving replay and scouting data", processing_end=time.time())
    pull(ssh, job["match"], job["id"])


def import_result(job, parent=None, *, persist=True):
    name = job["id"]
    with lock(BASE / "import.lock", wait=True):
        try:
            subprocess.run(
                [
                    sys.executable,
                    "deploy/runpod/jarvis.py",
                    "import",
                    "--name",
                    name,
                    "--expected-match",
                    job["match"],
                ],
                check=True,
                timeout=900,
            )
        except CalledProcessError as exc:
            if exc.returncode == 75:
                raise ScorerBusy("Local scorer busy") from exc
            raise
        report = json.loads(
            (ROOT / ".parallax-dev/runs" / name / "job.json").read_text()
        )
        meta = json.loads(
            (ROOT / "web/replays" / report["job_id"] / "meta.json").read_text()
        )
        summary = meta["summary"]
        job.update(
            final_labels=bool(summary.get("window_labels")),
            replay=report["job_id"],
            inference=report.get("wall_final_s"),
            peak_memory=report.get("peak_vram_mib"),
        )
        if persist:
            save(parent or job)
        match = job["match"]
        for kind in ("announcer", "robot_height"):
            path = Path("data") / kind / match.split("_")[0] / (match + ".json")
            source = ROOT / ".parallax-dev/jarvis" / name / path
            dest = ROOT / path
            if source.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    shutil.copyfile(dest, source.with_suffix(".previous.json"))
                tmp = dest.with_suffix(".tmp")
                shutil.copyfile(source, tmp)
                tmp.replace(dest)
        return job


def refresh_match(job, task, ssh, directory):
    """A live scorer caches the loaded event. Refresh it after sending only
    this recording and current event inputs, including newly scheduled playoffs.
    """
    inputs = match_inputs({"match": task["match"], "watch": job["watch"]}, directory)
    upload_inputs(ssh, pack_inputs(directory, inputs))
    event = task["match"].split("_")[0]
    reload_event = (
        "from launcher.dev import request; "
        f"request('http://127.0.0.1:8004', '/api/event/load', {{'event_key': {event!r}}})"
    )
    subprocess.run(
        remote_cmd(ssh, ENV + shlex.join([".venv/bin/python", "-c", reload_event])),
        check=True,
        timeout=310,
    )


def collect_imports(pending, *, wait=False):
    """Only the rental worker publishes job.json, even during background import."""
    for task, future in pending.copy():
        if not wait and not future.done():
            continue
        pending.remove((task, future))
        try:
            task.update(future.result())
        except ScorerBusy:
            # The durable, local-only retry takes over after release.
            pass
        except Exception:  # noqa: BLE001 - preserve other completed imports on failure
            task["error"] = "Import failed"
            traceback.print_exc()


def process_session(job, ssh, bundle, update, executor, pending):
    """One approved rental, one persistent scorer, sequential match inputs."""
    from web import cloud_watch as watch

    directory = BASE / job["id"]
    setup(ssh, bundle, update)
    task = {"id": job["id"], "match": job["match"], "wave": 1}
    update(tasks=[task], workers=1, processing_start=time.time())
    slowest = 0

    def progress(**fields):
        stage = fields.pop("stage", "Processing match")
        task.update(fields)
        update(stage=stage)

    while True:
        task["started"] = time.time()
        task["config"] = job["config"]
        process_one(task, ssh, progress)
        task.update(ended=time.time(), downloaded=True)
        update(stage="Replay downloaded")
        slowest = max(slowest, task["ended"] - task["started"])
        pending.append(
            (task, executor.submit(import_result, task.copy(), persist=False))
        )
        # Leave headroom for another transfer and a slower match. The hard
        # deadline (including setup) never moves, even with a full backlog.
        required = max(300, slowest * 1.2 + 60)
        idle_until = min(
            time.time() + job["idle_minutes"] * 60,
            job["deadline"] - required,
            job["expires"],
        )
        while True:
            collect_imports(pending)
            if any(t.get("error") for t in job["tasks"]):
                raise RuntimeError("Import failed during session")
            update()
            task = watch.claim_next(job, idle_until, required)
            if task is False:
                update(processing_end=time.time())
                return
            if task is not None:
                break
            time.sleep(min(5, max(0, idle_until - time.time())))
        # No second bootstrap, model download or provider create. If the
        # recording is delayed, let a later poll prepare it before paying.
        try:
            refresh_match(job, task, ssh, directory)
        except VideoPending:
            job["tasks"].pop()
            update(processing_end=time.time(), reason="Next recording delayed")
            return
        collect_imports(pending)
        if (
            time.time() + required >= job["deadline"]
            or not watch.authorized_start(job)
            or watch.already_done(task["match"])
            or any(t.get("error") for t in job["tasks"])
        ):
            job["tasks"].pop()
            update(processing_end=time.time())
            return


def pending_import(job):
    return any(
        t.get("downloaded") and not t.get("replay") for t in job.get("tasks") or [job]
    )


def finish_imports(job):
    """No provider operations here. Recover one or many local archives."""
    for task in job.get("tasks") or [job]:
        if not task.get("downloaded") or task.get("replay"):
            continue
        save(job, stage="Importing results")
        try:
            task.pop("error", None)
            if task is job:
                import_result(job)
            else:
                import_result(task, job)
        except ScorerBusy:
            save(job, stage=WAIT_IMPORT, import_retry_at=time.time() + 30)
            return
        except Exception:  # noqa: BLE001 - always publish a terminal job status
            traceback.print_exc()
            task["error"] = "Import failed"
            save(job, failed_at="Importing results")
    if (
        all(t.get("replay") for t in job["tasks"])
        if job.get("tasks")
        else job.get("downloaded") and not job.get("error")
    ):
        save(job, stage="Complete", progress=100, finished=time.time())
        return
    cancelled = (BASE / job["id"] / "cancel").exists()
    save(job, stage="Cancelled" if cancelled else "Failed", finished=time.time())


class Skipped(BaseException):
    """An automatic job became redundant before the rental started."""


class Stopped(BaseException):
    pass


def work(job):
    directory = BASE / job["id"]
    if (
        job["stage"] in (WAIT_IMPORT, "Importing results")
        and not job.get("key_pending")
        and (job.get("released") or not job.get("rental_start"))
    ):
        return finish_imports(job)
    provider = PROVIDERS[job["offer"]["provider"]](job, directory)
    executor = None
    pending = []

    def approved():
        if not job.get("watch"):
            return
        from web.cloud_watch import current

        if not current(job["watch"]):
            (directory / "cancel").touch()
            raise Stopped()

    def update(**fields):
        if "rental_start" in fields:
            # Each provider calls this just before its one paid request. A stop
            # during key registration or price refresh still prevents launch.
            with lock(BASE / "submit.lock", wait=True):
                check()
                if time.time() >= job["expires"]:
                    job["failed_at"] = "Queue approval expired"
                    raise Stopped()
                if job.get("watch"):
                    from web.cloud_watch import already_done, authorized_start

                    if not authorized_start(job):
                        (directory / "cancel").touch()
                        raise Stopped()
                    if already_done(job["match"]):
                        raise Skipped()
                save(job, **fields)
            return
        save(job, **fields)

    def cleanup_update(**fields):
        # A full disk must not prevent the provider destroy call.
        with suppress(OSError):
            update(**fields)

    def check(*_):
        if (directory / "cancel").exists():
            raise Stopped()
        if time.time() >= job["deadline"]:
            job["timed_out"] = True
            raise Stopped()
        signal.alarm(2)

    try:
        if (
            job["stage"] != "Queued"
            or job.get("rental_start")
            or job.get("key_pending")
        ):
            # A restarted worker may only reconcile an orphan, never rent again.
            raise Stopped()
        update(stage="Checking recording, models and calibration")
        signal.signal(signal.SIGALRM, check)
        check()
        approved()
        if job.get("watch") and job.get("video_retries"):
            from web.cloud_watch import already_done

            if already_done(job["match"]):
                raise Skipped()
        try:
            bundle = prepare(job, directory)
        except VideoPending:
            attempts = job.get("video_retries", 0)
            retry = time.time() + 120 * (attempts + 1)
            if not job.get("watch") or attempts >= 2 or retry >= job["expires"]:
                raise
            with lock(BASE / "submit.lock", wait=True):
                check()
                approved()
                update(
                    stage="Waiting",
                    video_retries=attempts + 1,
                    retry_after=retry,
                    reason="Video or match feed unavailable. Retrying before renting.",
                )
            return
        check()
        bundle = verify_download(bundle, job.get("allow_local_sam3") is True, update)
        check()
        update(stage="Checking availability and rate")
        approved()
        ssh = provider.create(update)
        if job.get("reuse_gpu"):
            executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="replay-import"
            )
            process_session(job, ssh, bundle, update, executor, pending)
        else:
            process(job, ssh, bundle, update)
        if not job.get("tasks"):
            update(downloaded=True)
    except Skipped:
        update(redundant=True, reason="Full replay already available")
    except (Stopped, Exception):  # noqa: BLE001 - record worker failure and always release
        traceback.print_exc()
        update(failed_at=job.get("failed_at", job["stage"]))
    finally:
        signal.alarm(0)
        if job.get("processing_start") and not job.get("processing_end"):
            job["processing_end"] = time.time()
        # Free staging space before writing more state, including on disk-full.
        with suppress(OSError):
            for path in directory.glob("inputs*.tar"):
                path.unlink(missing_ok=True)
        if job["stage"] != "Waiting":
            service = job["offer"]["provider"].removesuffix(" Cloud")
            cleanup_update(stage="Releasing rental and temporary key")
            try:
                provider.release(job, cleanup_update)
                if service in {"Lambda", "Vast.ai", "RunPod"}:
                    job.pop("reason", None)
            except Exception:  # noqa: BLE001 - persist terminal state for the dashboard
                traceback.print_exc()
                if service in {"Lambda", "Vast.ai", "RunPod"}:
                    job["reason"] = (
                        f"{service} release unverified. Check the original account for "
                        "this job's instance and SSH key. Cleanup retries automatically."
                    )
                update(
                    stage="Cleanup required",
                    cleanup_failed=True,
                    cleanup_retry_at=time.time() + 60,
                )
    if executor is not None:
        executor.shutdown(wait=True)
        collect_imports(pending, wait=True)
        update()
    if job["stage"] == "Cleanup required":
        return
    if job.get("redundant") and not job.get("rental_start"):
        update(stage="Skipped", finished=time.time())
        return
    finish_imports(job)


if __name__ == "__main__":
    directory = BASE / sys.argv[1]
    with lock(directory / "worker.lock"):
        current = json.loads((directory / "job.json").read_text())
        if current["stage"] not in END:
            work(current)
