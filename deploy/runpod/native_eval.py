"""Stdlib bridge for external tools calling the local Blood evaluator."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def launcher() -> Path:
    return Path(
        os.getenv("PARALLAX_TEST_LAUNCHER", ROOT / ".parallax-dev/blood/launcher")
    ).resolve()


def evaluate(*args, cwd=ROOT):
    binary = launcher()
    entry = binary if binary.is_file() else ROOT / "parallax"
    result = subprocess.run(
        [entry, "evaluate", *map(str, args)], cwd=cwd, capture_output=True, text=True
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or "Native evaluation failed")
    return json.loads(result.stdout)
