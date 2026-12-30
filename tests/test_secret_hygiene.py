"""Guard the example and ignore rules without reading anyone's actual keys."""

import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_secret_files_ignored(tmp_path):
    # Isolate this check from developer-specific global exclusions.
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    shutil.copyfile(ROOT / ".gitignore", tmp_path / ".gitignore")
    paths = {
        ".env",
        ".env.local",
        ".env.production",
        "frontend/.env.development.local",
        "deploy/runpod/profile.env",
        ".config/jl/config.toml",
        ".config/parallax/credentials.json",
        "credentials.json",
        "private.key",
        "cookies.txt",
        "id_ed25519",
        "dev.pem",
        ".parallax-dev/cloud/example/identity",
        ".parallax-dev/cloud/example/worker.log",
        ".parallax-dev/cloud-accounts/runpod.key",
        "frc_scorer.db-wal",
        "frc_scorer.db.bak-swarm",
        "google/client_secret_example.json",
    }
    result = subprocess.run(
        [
            "git",
            "-c",
            "core.excludesFile=/dev/null",
            "check-ignore",
            "--no-index",
            "--stdin",
        ],
        cwd=tmp_path,
        input="\n".join(sorted(paths | {".env.example", "frontend/src/Cloud.tsx"}))
        + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    assert set(result.stdout.splitlines()) == paths


def test_secret_placeholders_are_empty():
    found = set()
    for line in (ROOT / ".env.example").read_text().splitlines():
        name, sep, value = line.lstrip("# ").partition("=")
        if sep and re.fullmatch("[A-Z0-9_]+_(API|KEY|TOKEN|SECRET|PASSWORD)", name):
            found.add(name)
            if value.strip() or name.startswith("VITE_"):
                raise AssertionError(f"Use a blank server-side placeholder for {name}")
    assert {
        "TBA_API_KEY",
        "HF_TOKEN",
        "JL_API_KEY",
        "LAMBDA_API_KEY",
        "RUNPOD_API",
        "VASTAI_API",
    } <= found
