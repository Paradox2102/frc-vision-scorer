"""Checkout-local account overrides for Studio and its detached workers."""

import os
import tempfile
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
PROVIDERS = {
    "jarvis": ("Jarvis Labs", ("JL_API_KEY",)),
    "lambda": ("Lambda Cloud", ("LAMBDA_API_KEY",)),
    "vast": ("Vast.ai", ("VASTAI_API", "VAST_API_KEY", "VASTAI_API_KEY")),
    "runpod": ("RunPod", ("RUNPOD_API", "RUNPOD_API_KEY")),
}


def keyfile(slug):
    if slug not in PROVIDERS:
        raise ValueError("Unknown account")
    parent = ROOT / ".parallax-dev"
    folder = parent / "cloud-accounts"
    path = folder / (slug + ".key")
    if any(p.is_symlink() for p in (parent, folder, path)):
        raise OSError("Invalid credential path")
    return path


def store(slug, secret):
    path = keyfile(slug)
    if secret is None:
        path.unlink(missing_ok=True)
        return
    if (
        not isinstance(secret, str)
        or not 1 <= len(secret) <= 4096
        or not all(33 <= ord(c) <= 126 for c in secret)
    ):
        raise ValueError("Provide a single API key without spaces.")
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    path.parent.chmod(0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(secret.encode("ascii"))
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def resolve(slug, *, root=None):
    """Return the key and a display-safe source. Never expose the first item."""
    path = keyfile(slug)
    if path.exists():
        if path.stat().st_mode & 0o077:
            raise PermissionError("Check local account file permissions")
        return path.read_text("ascii"), "Saved in Studio"
    names = PROVIDERS[slug][1]
    for name in names:
        if value := os.environ.get(name, "").strip():
            return value, "Environment"
    settings = dotenv_values((root or ROOT) / ".env", interpolate=False)
    for name in names:
        if value := (settings.get(name) or "").strip():
            return value, "Project .env"
    if slug == "lambda":
        from .lambda_cloud import keychain_token

        if value := keychain_token():
            return value, "macOS Keychain"
    return "", ""
