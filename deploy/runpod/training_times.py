"""Time a foreground training workflow without provisioning or managing GPUs."""

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic

DEVICE = re.compile(
    r"(?:jarvis|lambda)/[A-Za-z0-9][A-Za-z0-9._ +()-]{0,95}/[1-9][0-9]{0,3}"
)
PROFILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")


def directory(root):
    # Shared even after a temporary worktree is removed. Keep these separate
    # from dashboard job records, which the cloud worker may try to recover.
    common = subprocess.check_output(
        ["git", "-C", root, "rev-parse", "--path-format=absolute", "--git-common-dir"],
        stderr=subprocess.DEVNULL,
        timeout=5,
    )
    folder = Path(os.fsdecode(common.rstrip(b"\n"))) / "parallax-training"
    if not folder.is_absolute() or folder.is_symlink():
        raise OSError("Invalid training history directory")
    return folder


def samples(root, profile):
    try:
        folder = directory(root)
    except (OSError, subprocess.SubprocessError):
        return
    for path in folder.glob("*.json"):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            row = json.loads(path.read_bytes())
            if row["training_profile"] != profile:
                continue
            device, seconds = row["device"], row["seconds"]
            if (
                DEVICE.fullmatch(device)
                and type(seconds) in (int, float)
                and 0 < seconds < math.inf
            ):
                yield device, seconds
        except (KeyError, TypeError, ValueError, OSError):
            continue


def run(root, args):
    if not DEVICE.fullmatch(args.device):
        raise ValueError(
            "Use the actual device identifier printed by dev gpu training."
        )
    if args.training_profile is not None and not PROFILE.fullmatch(
        args.training_profile
    ):
        raise ValueError(
            "Use a short profile name with letters, numbers, dots, underscores or hyphens."
        )
    if len(args.command) < 2 or args.command[0] != "--":
        raise ValueError("Supply -- followed by a foreground training command.")

    folder = directory(root)
    folder.mkdir(mode=0o700, exist_ok=True)
    # Reserve a unique private file before starting. Readers see only the
    # atomically published JSON, never failures, interruptions or partial writes.
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as output:
        pending = Path(output.name)
    try:
        start = monotonic()
        status = subprocess.call(args.command[1:], cwd=root)
        elapsed = monotonic() - start
        if status:
            return status if status > 0 else 128 - status
        if not 0 < elapsed < math.inf:
            raise ValueError("Invalid elapsed training time.")
        record = {
            "device": args.device,
            "training_profile": args.training_profile,
            "seconds": elapsed,
        }
        try:
            pending.write_text(json.dumps(record))
            pending.replace(pending.with_suffix(".json"))
        except OSError:
            print(
                f"Training succeeded in {elapsed:.3f}s but saving the timing failed.",
                file=sys.stderr,
            )
            return 0
    finally:
        pending.unlink(missing_ok=True)
    print(f"Recorded {elapsed:.3f}s of training on {args.device}.", file=sys.stderr)
    return 0
