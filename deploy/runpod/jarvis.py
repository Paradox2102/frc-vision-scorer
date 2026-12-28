"""Plan rates or run one development match on a dedicated Jarvis Labs container."""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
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
    result = subprocess.run(
        ["jl", *map(str, args), "--json"],
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    return json.loads(result.stdout)


def offers(rows, spot):
    """Eligible single-GPU containers, ordered by compute rate then host capacity."""
    eligible = []
    for row in rows:
        count = "spot_num_free_devices" if spot else "effective_num_free_devices"
        if row.get("workload_type") != "container" or not row.get(count):
            continue
        price = float(row.get("spot_price" if spot else "price_per_hour") or 0)
        if not 0 < price < math.inf or int(row["vram"]) < 24 or row["ram_per_gpu"] < 32:
            continue
        eligible.append((price, row))
    return sorted(
        eligible,
        key=lambda pair: (pair[0], -pair[1]["cpus_per_gpu"], -pair[1]["ram_per_gpu"]),
    )


def endpoint(instance, machine):
    """Accept the direct container address only. Never execute CLI-supplied flags."""
    if instance["machine_id"] != machine or instance["status"] != "Running":
        raise ValueError("Expected a running Jarvis instance with the requested ID")
    target = shlex.split(instance["ssh_command"])[-1]
    if not target.startswith("root@"):
        raise ValueError("Expected a direct root SSH address")
    return f"root@{ipaddress.IPv4Address(target[5:])}"


def remote_cmd(ssh, command):
    """Lambda Ubuntu VMs use sudo for the same /home layout as root containers."""
    if ssh and str(ssh[-1]).startswith("ubuntu@"):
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


def pull(ssh, match, name):
    """Copy a consistent database snapshot and one replay before releasing compute."""
    folder = ROOT / ".parallax-dev" / "jarvis" / name
    folder.mkdir(parents=True, exist_ok=False)
    run = f".parallax-dev/runs/{name}"
    prefix = "cd /home/frc && "
    job = json.loads(
        subprocess.check_output(remote_cmd(ssh, prefix + f"cat {run}/job.json"), timeout=30)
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


def import_run(name):
    """Use the existing transactional swarm importer, keeping the source video local."""
    import swarm

    sys.path.insert(0, str(ROOT))
    from web.field.ground_truth import video_fingerprint

    directory = ROOT / ".parallax-dev" / "jarvis" / name
    target = ROOT / ".parallax-dev" / "runs" / name
    if target.exists() or swarm.local_active_job():
        raise ValueError(
            "Choose an unused local name and wait for any active scorer job"
        )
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
        video = ROOT / "data/videos" / f"{match}.mp4"
        if (
            job["status"] != "done"
            or job["match_key"] != match
            or video_fingerprint(video) != record["fingerprint"]
        ):
            raise ValueError("Expected a completed job matching the local recording")
        rdir = source / "web/replays"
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
        import_run(args.name)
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
