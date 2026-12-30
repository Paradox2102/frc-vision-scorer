"""Plan rates or run one development match on a dedicated Jarvis Labs container."""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

MATCH = re.compile(r"[0-9]{4}[A-Za-z0-9]+_(?:qm|ef|qf|sf|f)\d+(?:m\d+)?")
ROOT = Path(__file__).resolve().parents[2]


def jl(*args):
    if __package__:
        from . import cloud_accounts
    else:
        import cloud_accounts

    secret, _ = cloud_accounts.resolve("jarvis")
    result = subprocess.run(
        ["jl", *map(str, args), "--json"],
        env={**os.environ, "JL_API_KEY": secret} if secret else None,
        capture_output=True,
        text=True,
        timeout=480 if args[0] == "create" and "--vm" in args else 90,
        check=True,
    )
    return json.loads(result.stdout)


def offers(rows, spot, *, vm=False):
    """Eligible single-GPU offers for the requested deployment type."""
    eligible = []
    for row in rows:
        count = "spot_num_free_devices" if spot else "effective_num_free_devices"
        if row.get("workload_type") != ("vm" if vm else "container") or not row.get(
            count
        ):
            continue
        price = float(row.get("spot_price" if spot else "price_per_hour") or 0)
        if not 0 < price < math.inf or int(row["vram"]) < 24 or row["ram_per_gpu"] < 32:
            continue
        eligible.append((price, row))
    return sorted(
        eligible,
        key=lambda pair: (pair[0], -pair[1]["cpus_per_gpu"], -pair[1]["ram_per_gpu"]),
    )


def endpoint(instance, machine, *, vm=False):
    """Accept only a direct address. Never execute CLI-supplied flags."""
    if instance["machine_id"] != machine or instance["status"] != "Running":
        raise ValueError("Expected a running Jarvis instance with the requested ID")
    targets = [s for s in shlex.split(instance["ssh_command"]) if "@" in s]
    if len(targets) != 1:
        raise ValueError("Expected one direct SSH address")
    user, host = targets[0].split("@", 1)
    if user not in ({"root", "cloud", "ubuntu"} if vm else {"root"}):
        raise ValueError("Unexpected SSH user")
    return f"{user}@{ipaddress.IPv4Address(host)}"


def remote_cmd(ssh, command):
    """VM users use sudo for the same /home layout as root containers."""
    if ssh and str(ssh[-1]).startswith(("ubuntu@", "cloud@")):
        command = "sudo -n -H bash -c " + shlex.quote(command)
    return [*ssh, command]


def pause(machine):
    for attempt in range(12):
        try:
            status = jl("get", machine)["status"].lower()
            if status == "paused":
                print(f"Instance {machine} paused. Storage still bills.")
                return
            if status == "running" and attempt % 3 == 0:
                jl("pause", machine, "--yes")
        except (subprocess.SubprocessError, KeyError, ValueError):
            pass
        time.sleep(4)
    raise RuntimeError(f"Cannot confirm pause. Check jl get {machine} immediately.")


def run_match(machine, ssh, match, name, minutes):
    """The caller dedicates this machine to one match, including on error."""
    try:
        cmd = (
            "set -e; cd /home/frc; export FRC_WS=/home; source deploy/runpod/pod_env.sh; "
            f"./parallax dev run {shlex.quote(match)} --name {shlex.quote(name)}"
        )
        subprocess.run([*ssh, cmd], check=True, timeout=minutes * 60)
        pull(ssh, match, name)
    finally:
        pause(machine)


def pull(ssh, match, name, *, lane=0):
    """Copy a consistent database snapshot and one replay before releasing compute."""
    folder = ROOT / ".parallax-dev" / "jarvis" / name
    folder.mkdir(parents=True, exist_ok=False)
    run = f".parallax-dev/runs/{name}"
    if type(lane) is not int or lane not in range(6):
        raise ValueError("Unknown worker")
    prefix = f"cd /home/frc-{lane} && " if lane else "cd /home/frc && "
    job = json.loads(
        subprocess.check_output(
            remote_cmd(ssh, prefix + f"cat {run}/job.json"), timeout=30
        )
    )
    rid = job["job_id"]
    if (
        job["match_key"] != match
        or job["status"] != "done"
        or not re.fullmatch(r"[a-f0-9-]{36}", rid)
    ):
        raise ValueError("Expected a completed replay for this match")
    snapshot = (
        'import sqlite3; sqlite3.connect("frc_scorer.db").backup('
        f'sqlite3.connect("{run}/frc_scorer.db"))'
    )
    # The renderer may still be writing or renaming its scratch files.
    # Enumerate stable inputs rather than walking a changing directory in tar.
    event = match.split("_")[0]
    remote = (
        prefix + f".venv/bin/python -c {shlex.quote(snapshot)} && "
        "shopt -s nullglob && "
        f"tar --exclude='*.render.*' --exclude=render.lock --exclude='*.tmp' "
        f"-cf - {run}/input.json {run}/job.json web/replays/{rid}/* "
        f"data/{{announcer,robot_height}}/{event}/{match}.[j]son "
        f"-C {run} frc_scorer.db"
    )
    archive = folder / "result.tar"
    with archive.open("xb") as out:
        subprocess.run(remote_cmd(ssh, remote), stdout=out, timeout=900, check=True)
    archive.rename(folder / "complete.tar")
    if (job.get("config") or {}).get("hindsight_capture") is True:
        # Optional evaluation artifacts stay separate from normal replay imports.
        try:
            code = Path(__file__).with_name("capture_export.py").read_text()
            cmd = prefix + shlex.join([".venv/bin/python", "-c", code, run, rid, match])
            pending = folder / "capture.partial"
            with pending.open("xb") as out:
                pending.chmod(0o600)
                subprocess.run(
                    remote_cmd(ssh, cmd), stdout=out, timeout=300, check=True
                )
            pending.rename(folder / "capture.tar")
        except (OSError, subprocess.SubprocessError):
            print(
                "Evaluation capture unavailable. Standard replay retained.", flush=True
            )
    print(f"Saved {rid} under {folder}", flush=True)


def extract(archive, dest):
    """Only accept the regular files and directories from our own result bundle."""
    with tarfile.open(archive) as bundle:
        for member in bundle:
            if (
                not (member.isfile() or member.isdir())
                or Path(member.name).is_absolute()
            ):
                raise ValueError(f"Unexpected archive entry: {member.name}")
            bundle.extract(member, dest, filter="data")


class ScorerBusy(ValueError):
    """The downloaded archive can be retried without renting again."""


def import_run(name, *, expected_match=None):
    """Use the existing transactional swarm importer, keeping the source video local."""
    import swarm

    sys.path.insert(0, str(ROOT))
    from web.field.ground_truth import video_fingerprint

    directory = ROOT / ".parallax-dev" / "jarvis" / name
    target = ROOT / ".parallax-dev" / "runs" / name
    if target.exists() and not expected_match:
        raise ValueError("Choose an unused local name")
    if swarm.local_active_job():
        raise ScorerBusy("Wait for the active scorer job")
    db = ROOT / "frc_scorer.db"
    replays = ROOT / "web/replays"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        source = Path(tmp) / "jarvis"
        extract(directory / "complete.tar", source)
        run = source / ".parallax-dev" / "runs" / name
        job = json.loads((run / "job.json").read_text())
        record = json.loads((run / "input.json").read_text())
        rid = job["job_id"]
        match = record["match"]
        if not re.fullmatch(r"[a-f0-9-]{36}", rid) or not MATCH.fullmatch(match):
            raise ValueError("Invalid replay ID or match")
        from web.field.auto_calibrate import FOOTAGE_DIRS, local_video_for

        video = local_video_for(match, [ROOT / "data" / d.name for d in FOOTAGE_DIRS])
        if not video:
            raise ValueError("Missing recording for import")
        if (
            job["status"] != "done"
            or job["match_key"] != match
            or video_fingerprint(video) != record["fingerprint"]
        ):
            raise ValueError("Expected a completed job matching the local recording")
        rdir = source / "web/replays"
        if expected_match is not None:
            from launcher.dev import verify

            if match != expected_match or job.get("wall_final_s") is None:
                raise ValueError("Expected final results for the requested match")
            verify(job, record, replay_dir=rdir / rid)
        if target.exists():
            # A worker can exit between the database commit and publication
            # of its local job receipt. Only accept this exact verified replay.
            import sqlite3

            if (
                json.loads((target / "job.json").read_text()) == job
                and json.loads((target / "input.json").read_text()) == record
                and (replays / rid / "meta.json").is_file()
            ):
                with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
                    if conn.execute(
                        "SELECT 1 FROM replays WHERE id=? AND match_key=? AND status='complete'",
                        (rid, match),
                    ).fetchone():
                        return
            raise ValueError("Choose an unused local name")
        swarm.cli.mark_pulled_replays(rdir, [rid], source / "frc_scorer.db", False)
        state = {
            "members": [{"pod_id": "jarvis"}],
            "plan": {"items": [{"match_key": match, "video": str(video)}]},
        }
        plan = swarm.plan_import(
            swarm.Swarm(state, source / "state.json"),
            local_db=db,
            replays_dir=replays,
            pull_root=Path(tmp),
        )
        (entry,) = plan["entries"]
        if (
            entry["action"] != "add"
            or entry["id"] != rid
            or entry["match_key"] != match
        ):
            raise ValueError("Replay missing, incomplete or already imported")
        backup = swarm.backup_db(db, "jarvis")
        backup.rename(directory / backup.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        run.rename(target)
        try:
            swarm.apply_import([entry], local_db=db, replays_dir=replays)
        except BaseException:
            target.rename(run)
            raise
        if (source / "data").is_dir():
            (source / "data").rename(directory / "data")
        from deploy.runpod.gpu_accuracy import cached_score

        cached_score(ROOT, name, rid, match)
        print(f"Imported replay {rid}. Database backup in {directory}")
        if entry.get("render"):
            print("Local render:", swarm._post_render(rid))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    plan = commands.add_parser("rates", help="List eligible offers without renting")
    plan.add_argument("--spot", action="store_true")
    run = commands.add_parser(
        "run", help="Run once, copy results and pause this dedicated container"
    )
    run.add_argument("machine", type=int)
    run.add_argument("match")
    run.add_argument("--name", required=True)
    run.add_argument("--identity", type=Path, required=True)
    run.add_argument(
        "--known-hosts", type=Path, default=Path.home() / ".ssh/known_hosts"
    )
    run.add_argument(
        "--minutes",
        type=int,
        default=90,
        help="Match timeout, excluding result transfer",
    )
    local = commands.add_parser(
        "import", help="Import a downloaded run into the local scorer"
    )
    local.add_argument("--name", required=True)
    local.add_argument("--expected-match")
    args = parser.parse_args()
    if args.action == "rates":
        for price, row in offers(jl("gpus"), args.spot):
            print(
                f"{price:.3f}/h  {row['gpu_type']}  {row['region']}  "
                f"{row['vram']} GB VRAM  {row['ram_per_gpu']} GB RAM"
            )
        return
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", args.name):
        parser.error("Invalid development run name")
    if args.action == "import":
        try:
            import_run(args.name, expected_match=args.expected_match)
        except ScorerBusy:
            sys.exit(75)  # EX_TEMPFAIL. Other validation errors remain terminal.
        return
    if not MATCH.fullmatch(args.match):
        parser.error("Expected a TBA match key")
    if (
        args.minutes <= 0
        or not args.identity.is_file()
        or not args.known_hosts.is_file()
    ):
        parser.error("Provide valid SSH files and a positive timeout")
    if any(
        (ROOT / ".parallax-dev" / sub / args.name).exists()
        for sub in ("jarvis", "runs")
    ):
        parser.error("Choose an unused run name")
    host = endpoint(jl("get", args.machine), args.machine)
    ssh = [
        "ssh",
        "-i",
        str(args.identity),
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"UserKnownHostsFile={args.known_hosts}",
        "-o",
        "ConnectTimeout=20",
        "-o",
        "ServerAliveInterval=30",
        host,
    ]
    run_match(args.machine, ssh, args.match, args.name, args.minutes)


if __name__ == "__main__":
    main()
