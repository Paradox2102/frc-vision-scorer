"""Lambda Cloud on-demand API. Secrets and full API responses stay off disk."""

import fcntl
import ipaddress
import json
import os
import re
import subprocess
import sys
import time

import httpx
from dotenv import dotenv_values

from .jarvis import ROOT

API = "https://cloud.lambda.com/api/v1"
LAUNCH = "/instance-operations/launch"
TERMINATE = "/instance-operations/terminate"


class Unavailable(RuntimeError):
    """Safe to present without the provider's request or response body."""


def keychain_token():
    """Read the shared macOS credential without exporting it to child processes."""
    if sys.platform != "darwin":
        return ""
    try:
        result = subprocess.run(
            [
                "/usr/bin/security",
                "find-generic-password",
                "-s",
                "org.parallax.frc-vision-scorer.lambda",
                "-a",
                "LAMBDA_API_KEY",
                "-w",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=True,
        )
        return result.stdout.decode("ascii").strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return ""


def token():
    """Keep explicit process and checkout settings ahead of the shared default."""
    return (
        os.environ.get("LAMBDA_API_KEY", "").strip()
        or (
            dotenv_values(ROOT / ".env", interpolate=False).get("LAMBDA_API_KEY") or ""
        ).strip()
        or keychain_token()
    )


def throttle(path):
    # Shared by the scorer and detached workers. Lambda limits launches to
    # one per 12 seconds and other API requests to one per second.
    directory = ROOT / ".parallax-dev/cloud"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (directory / "lambda.lock").open("a+") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        file.seek(0)
        last, launch = json.loads(file.read() or "[0,0]")
        delay = max(last + 1.05, launch + 12.1 if path == LAUNCH else 0) - time.time()
        if delay > 0:
            time.sleep(min(delay, 12.1))
        now = time.time()
        file.seek(0)
        file.truncate()
        json.dump([now, now if path == LAUNCH else launch], file)


def request(method, path, body=None, params=None):
    secret = token()
    if not secret:
        raise Unavailable("Set LAMBDA_API_KEY in the private root .env file.")
    throttle(path)
    try:
        response = httpx.request(
            method,
            API + path,
            params=params,
            json=body,
            timeout=25,
            headers={"Authorization": "Bearer " + secret},
            follow_redirects=False,
        )
        if not response.is_success:
            raise Unavailable(
                f"Lambda Cloud returned HTTP {response.status_code}. Check account access and capacity."
            )
        if method == "DELETE":
            return None
        return response.json()
    except (httpx.HTTPError, ValueError, UnicodeError):
        raise Unavailable(
            "Could not reach Lambda Cloud or read its response."
        ) from None


def rates():
    if not token():
        return []
    choices = []
    for row in request("GET", "/instance-types")["data"].values():
        sku = row["instance_type"]
        specs = sku["specs"]
        desc = sku["gpu_description"]
        mem = re.search(r"\b(\d+)\s*Gi?B\b", desc, re.IGNORECASE)
        cents = sku["price_cents_per_hour"]
        if (
            sku["architecture"] != "x86_64"
            or specs["gpus"] != 1
            or specs["memory_gib"] < 32
            or specs["storage_gib"] < 100
            or not mem
            or int(mem[1]) < 24
            or type(cents) is not int
            or cents <= 0
            or sku["name"] == "gpu_1x_rtx6000"  # 24 GB Turing, no native BF16
            or re.search(r"\b(?:V100|P100|RTX 6000 Turing)\b", desc, re.IGNORECASE)
        ):
            continue
        for region in row["regions_with_capacity_available"]:
            choices.append(
                {
                    "provider": "Lambda Cloud",
                    "currency": "USD",
                    "region": region["name"],
                    "gpu": desc.split("(")[0].strip(),
                    "sku": sku["name"],
                    "spot": False,
                    "vram": int(mem[1]),
                    "rate": cents / 100,
                    # The API reports capacity by region, not a free device count.
                    "available": 1,
                }
            )
    return sorted(choices, key=lambda o: (o["rate"], o["region"], o["sku"]))


def resource_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F-]{32,36}", value):
        raise ValueError("Unexpected Lambda resource ID")
    return value


def verify(row, name, offer, mid=None):
    if (
        row.get("name") != name
        or row["region"]["name"] != offer["region"]
        or row["instance_type"]["name"] != offer["sku"]
        or name not in row["ssh_key_names"]
        or (mid and row["id"] != mid)
    ):
        raise ValueError("Lambda instance ownership mismatch")
    return resource_id(row["id"])


def launch(name, key, offer, update):
    pub = key.with_suffix(".pub").read_text().strip()
    registered = request("POST", "/ssh-keys", {"name": name, "public_key": pub})["data"]
    if registered["name"] != name:
        raise ValueError("Unexpected Lambda SSH key")
    update(lambda_key=resource_id(registered["id"]))
    if not any(
        offer == {k: v for k, v in row.items() if k != "available"} for row in rates()
    ):
        raise ValueError("Lambda Cloud price or capacity changed")
    update(stage="Provisioning GPU", rental_start=time.time())
    # Never retry a POST after a lost response. Recovery looks up the unique name and key.
    reply = request(
        "POST",
        LAUNCH,
        {
            "name": name,
            "region_name": offer["region"],
            "instance_type_name": offer["sku"],
            "ssh_key_names": [name],
        },
    )
    (mid,) = reply["data"]["instance_ids"]
    update(machine=resource_id(mid))
    for _ in range(90):
        row = request("GET", "/instances/" + mid)["data"]
        verify(row, name, offer, mid)
        if row["status"] == "active" and row.get("ip"):
            ip = ipaddress.IPv4Address(row["ip"])
            if not ip.is_global or ip.is_multicast:
                raise ValueError("Expected a public Lambda address")
            return f"ubuntu@{ip}"
        if row["status"] not in {"booting", "active"}:
            raise RuntimeError("Lambda instance did not become healthy")
        time.sleep(5)
    raise RuntimeError("Lambda instance did not become ready")


def instances():
    params = {"page_size": 100}
    while True:
        page = request("GET", "/instances", params=params)
        if not isinstance(page["data"], list):
            raise TypeError("Expected a Lambda instance list")
        yield from page["data"]
        if not page.get("page_token"):
            return
        params["page_token"] = page["page_token"]


def terminate(job, update):
    name, mid = job["id"], job.get("machine")
    empty = 0
    for _ in range(30):
        try:
            matches = [
                m
                for m in instances()
                if m.get("name") == name or (mid and m["id"] == mid)
            ]
            if not matches:
                empty += 1
                if empty >= (2 if mid else 8):
                    update(released=time.time())
                    return
            else:
                empty = 0
                (row,) = matches
                mid = verify(row, name, job["offer"], mid)
                update(machine=mid)
                if row["status"] in {"terminated", "preempted"}:
                    update(released=time.time())
                    return
                if row["status"] != "terminating":
                    request("POST", TERMINATE, {"instance_ids": [mid]})
        except Unavailable:
            empty = 0
        time.sleep(5)
    raise RuntimeError("Lambda instance release needs verification")


def release(job, key, update):
    if job.get("rental_start") and not job.get("released"):
        terminate(job, update)
    if job.get("key_pending"):
        name = job["id"]
        pub = key.with_suffix(".pub")
        for row in request("GET", "/ssh-keys")["data"]:
            if row["name"] != name:
                continue
            kid = resource_id(row["id"])
            if (
                kid != job.get("lambda_key", kid)
                or row["public_key"].split()[:2] != pub.read_text().split()[:2]
            ):
                raise ValueError("Lambda SSH key ownership mismatch")
            request("DELETE", "/ssh-keys/" + kid)
        update(key_pending=False)
    key.unlink(missing_ok=True)
    key.with_suffix(".pub").unlink(missing_ok=True)
