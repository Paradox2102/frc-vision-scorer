"""One independent deadline worker per Jarvis rental. Only stdlib on the SSH host."""

import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path


def guard_host():
    from . import jarvis_native

    if jarvis_native.CONFIRMATION.exists():
        return "native"
    from . import jarvis_aws

    arn = jarvis_aws.configured()
    if arn:
        return arn
    host = os.environ.get("PARALLAX_JARVIS_GUARD_HOST", "")
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.@-]*", host):
        raise RuntimeError(
            "Confirm Jarvis AutoPause or configure an independent guard before renting"
        )
    return host


def arm(host, name, deadline):
    if not re.fullmatch(r"frc-[0-9a-f]{16}", name) or not (
        type(deadline) in (int, float)
        and math.isfinite(deadline)
        and 60 < deadline - time.time() <= 7200
    ):
        raise ValueError("Invalid Jarvis rental name or deadline")
    if host == "native":
        from . import jarvis_native

        return jarvis_native.arm(name, deadline)
    if host.startswith("arn:"):
        from . import jarvis_aws

        return jarvis_aws.arm(host, name, deadline)
    before = time.time()
    boot = Path("/proc/sys/kernel/random/boot_id")
    source = Path(__file__).read_text()
    # Pass only this standalone worker and public job metadata. The independent
    # account login must already be available to jl on the other host.
    command = shlex.join(
        [
            "python3",
            "-c",
            "import sys; source=sys.stdin.read(); exec(source)",
            name,
            str(math.floor(deadline)),
            boot.read_text().strip() if boot.exists() else "-",
        ]
    )
    result = subprocess.run(
        [
            "ssh",
            "-T",
            "-oBatchMode=yes",
            "-oStrictHostKeyChecking=yes",
            "-oConnectTimeout=8",
            "-oClearAllForwardings=yes",
            "-oForwardAgent=no",
            host,
            command,
        ],
        check=False,
        input=source,
        text=True,
        capture_output=True,
        timeout=45,
    )
    ack = result.stdout.split()
    if (
        result.returncode
        or len(ack) != 4
        or ack[:3] != ["armed", name, str(math.floor(deadline))]
        or not before - 3 <= float(ack[3]) <= time.time() + 3
    ):
        raise RuntimeError(
            "Independent Jarvis cleanup did not acknowledge the deadline"
        )
    if deadline - time.time() < 60:
        raise RuntimeError("Too little time remains to provision safely")


def jl(binary, *args):
    out = subprocess.run(
        [binary, *map(str, args), "--json"], capture_output=True, check=True, timeout=30
    )
    return json.loads(out.stdout)


def matching(rows, field, name):
    if not isinstance(rows, list):
        raise TypeError("Invalid inventory")
    hits = [r for r in rows if r[field] == name]
    if len(hits) > 1:
        raise ValueError("Ambiguous resource name")
    return hits[0] if hits else None


def enforce(binary, name, deadline):
    # No control channel, heartbeat or scorer clock is needed after launch.
    while time.time() < deadline:
        time.sleep(min(15, max(0, deadline - time.time())))
    machine = None
    empty = 0
    while True:
        try:
            rows = jl(binary, "list")
            row = matching(rows, "name", name)
            if row:
                empty = 0
                mid = int(row["machine_id"])
                if mid <= 0 or machine not in (None, mid):
                    raise ValueError("Instance identity changed")
                machine = mid
                if row["status"] != "Destroying":
                    jl(binary, "destroy", mid, "--yes")
            elif machine is not None and any(
                int(r["machine_id"]) == machine for r in rows
            ):
                raise ValueError("Instance renamed")
            else:
                empty += 1
                if empty >= (2 if machine else 6):
                    key = matching(jl(binary, "ssh-key", "list"), "key_name", name)
                    if not key:
                        return
                    # A lost create response can precede a late VM listing.
                    # Keep polling through the CLI provisioning window.
                    if machine or time.time() >= deadline + 480:
                        jl(binary, "ssh-key", "remove", key["key_id"], "--yes")
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError):
            empty = 0
        time.sleep(5)


def preflight(binary, name):
    if not binary or not matching(jl(binary, "ssh-key", "list"), "key_name", name):
        raise RuntimeError("Guard cannot see the temporary key")
    if matching(jl(binary, "list"), "name", name):
        raise RuntimeError("Rental name already in use")


def start(source, name, deadline, scorer_boot):
    if Path("/proc/sys/kernel/random/boot_id").read_text().strip() == scorer_boot:
        raise RuntimeError("Guard must run on another host")
    linger = subprocess.check_output(
        ["loginctl", "show-user", str(os.getuid()), "-p", "Linger", "--value"],
        text=True,
    )
    if linger.strip() != "yes":
        raise RuntimeError("Guard must survive SSH logout")
    binary = shutil.which("jl")
    if not binary:
        raise RuntimeError("Missing jl on guard host")
    unit = "parallax-" + name
    # Run the account check under the same user manager as the deadline
    # worker. A login shell may have different credentials or environment.
    run = ["systemd-run", "--user", "--quiet", "--collect"]
    python = [sys.executable, "-c", source]
    subprocess.run(
        [*run, "--wait", "--pipe", *python, "preflight", binary, name], check=True
    )
    subprocess.run(
        [
            *run,
            "--service-type=exec",
            "--property=Restart=on-failure",
            "--property=RestartSec=5",
            "--unit=" + unit,
            *python,
            "enforce",
            binary,
            name,
            str(deadline),
        ],
        check=True,
    )
    subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit], check=True)
    print("armed", name, deadline, time.time())


if __name__ == "__main__":
    if sys.argv[1] == "enforce":
        enforce(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif sys.argv[1] == "preflight":
        preflight(sys.argv[2], sys.argv[3])
    else:
        start(globals()["source"], sys.argv[1], int(sys.argv[2]), sys.argv[3])
