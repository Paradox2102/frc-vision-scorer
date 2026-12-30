"""Studio rentals on Vast.ai and RunPod. No CLI credentials or account-wide SSH keys."""

import ipaddress
import math
import re
import time
from datetime import UTC, datetime

import httpx

from . import cloud_accounts, vast
from .cloud_selection import resolve

API = {"vast": "https://console.vast.ai/api", "runpod": "https://api.runpod.io/v2"}


class Unavailable(RuntimeError):
    """Only operator-safe messages, never provider output or request headers."""


def request(slug, method, path, *, body=None, params=None, create=None):
    name, names = cloud_accounts.PROVIDERS[slug]
    secret, _ = cloud_accounts.resolve(slug)
    if not secret:
        raise Unavailable(
            f"Set up {name} in GPU accounts or set {names[0]} on the scorer."
        )
    try:
        if create:
            create(stage="Provisioning GPU", rental_start=time.time())
        response = httpx.request(
            method,
            API[slug] + path,
            json=body,
            params=params,
            timeout=30,
            headers={"Authorization": "Bearer " + secret},
            follow_redirects=False,
        )
        if response.is_redirect:
            # Never forward the bearer token or replay a paid request.
            raise Unavailable(
                f"{name} redirected the API request (HTTP {response.status_code}). "
                "Check the provider endpoint in Studio."
            )
        if not response.is_success:
            if create and response.status_code in {400, 401, 403, 404, 422}:
                create(create_rejected=True)
            if response.status_code in {401, 403}:
                raise Unavailable(
                    f"{name} denied access (HTTP {response.status_code}). "
                    "Check the API key and its permissions."
                )
            raise Unavailable(
                f"{name} returned HTTP {response.status_code}. Check account access and capacity."
            )
        if method != "DELETE":
            return response.json()
    except (httpx.HTTPError, ValueError, UnicodeError):
        raise Unavailable(f"Could not reach {name} or read its response.") from None


def instances(slug):
    """Never infer absence from an incomplete first page or a failed response."""
    rows = []
    cursor = None
    for _ in range(100):
        if slug == "vast":
            page = request(
                slug,
                "GET",
                "/v1/instances/",
                params={"after_token": cursor} if cursor else None,
            )
            if page.get("success") is False:
                raise Unavailable("Could not list Vast.ai rentals.")
            items = page["instances"]
            cursor = page["next_token"]
        else:
            page = request(
                slug, "GET", "/pods", params={"cursor": cursor} if cursor else None
            )
            items = page["pods"]
            pagination = page["pagination"]
            cursor = pagination["nextCursor"]
            if pagination["hasNextPage"] is not bool(cursor):
                raise ValueError("Incomplete pod inventory")
        if not isinstance(items, list):
            raise TypeError("Incomplete rental inventory")
        rows.extend(items)
        if cursor is None:
            return rows
    raise Unavailable("Could not verify all pages of rentals.")


def vast_choices():
    query = vast.offer_query(limit=100)
    del query["gpu_name"]
    query.update(
        cpu_ram={"gte": 32000},
        gpu_ram={"gte": 23000},
        compute_cap={"gte": 800},
        order=[["dph_total", "asc"]],
    )
    for row in request("vast", "POST", "/v0/bundles/", body=query)["offers"]:
        if (
            row.get("verification") != "verified"
            or not row.get("rentable")
            or row.get("rented")
            or row.get("num_gpus") != 1
            or row.get("cpu_arch") not in {"amd64", "x86_64"}
            or row.get("compute_cap", 0) < 800
            or row.get("gpu_ram", 0) < 23000
            or row.get("direct_port_count", 0) < 1
            or not row.get("geolocation")
            or not all(
                type(row.get(k)) in (float, int)
                and math.isfinite(row[k])
                and row[k] >= 0
                for k in ("inet_down_cost", "inet_up_cost", "dph_total")
            )
            or not row["dph_total"]
        ):
            continue
        yield (
            {
                "provider": "Vast.ai",
                "currency": "USD",
                "spot": False,
                "gpu": row["gpu_name"],
                "region": row["geolocation"],
                "vram": round(row["gpu_ram"] / 1024),
                "rate": row["dph_total"],
                "download_per_gb": row["inet_down_cost"],
                "upload_per_gb": row["inet_up_cost"],
            },
            int(row["id"]),
            int(row["machine_id"]),
        )


def runpod_rates():
    params = {
        "include": "AVAILABILITY",
        "product": "POD",
        "cloud": "SECURE",
        "count": 1,
        "minCudaVersion": "12.8",
        "minVcpuCountPerGpu": 8,
        "minRamPerGpu": 32,
    }
    for gpu in request("runpod", "GET", "/catalog/gpus", params=params)["gpus"]:
        rate = gpu["price"].get("secure")
        if (
            not gpu["secure"]
            or gpu["manufacturer"] != "NVIDIA"
            or gpu["memory"] < 24
            or re.search(
                r"\b(V100|P100|RTX 6000 Turing|GH200|GB200|GB300)\b", gpu["id"]
            )
            or type(rate) not in (int, float)
            or not 0 < rate < math.inf
        ):
            continue
        for dc in gpu.get("dataCenters") or []:
            if dc["availability"] in {"HIGH", "MEDIUM", "LOW"}:
                yield {
                    "provider": "RunPod",
                    "currency": "USD",
                    "spot": False,
                    "gpu": gpu["name"],
                    "sku": gpu["id"],
                    "region": dc["id"],
                    "vram": gpu["memory"],
                    "rate": rate,
                    "available": 1,
                }


def rates(slug):
    if slug == "runpod":
        return sorted(runpod_rates(), key=lambda r: r["rate"])
    # Equivalent verified offers may fill separate slots. Never substitute a
    # different region, hourly rate or data transfer price for a busy host.
    choices = {}
    for offer, _, _ in vast_choices():
        key = tuple(offer.items())
        choices.setdefault(key, dict(offer, available=0))["available"] += 1
    return sorted(choices.values(), key=lambda r: r["rate"])


def valid_id(slug, mid):
    if slug == "vast":
        return type(mid) is int and mid > 0
    return isinstance(mid, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", mid)


def find(slug, name, mid=None):
    field = "label" if slug == "vast" else "name"
    matches = [r for r in instances(slug) if r[field] == name or r["id"] == mid]
    if not matches:
        return None
    row = matches[0]
    if (
        len(matches) != 1
        or row[field] != name
        or not valid_id(slug, row["id"])
        or (mid is not None and row["id"] != mid)
    ):
        raise RuntimeError("Rental identity changed or ambiguous")
    return row


def hardware_matches(slug, row, offer, host_id):
    if slug == "vast":
        return (
            row["gpu_name"] == offer["gpu"]
            and row["num_gpus"] == 1
            and row["machine_id"] == host_id
        )
    return (
        row["cloud"] == "SECURE"
        and row["gpu"]["id"] == offer["sku"]
        and row["gpu"]["count"] == 1
        and row["dataCenterId"] == offer["region"]
    )


def provision(slug, name, offer, public, deadline, update, approval=None):
    if find(slug, name):
        raise RuntimeError("Duplicate rental name")
    if slug == "vast":
        choices = list(vast_choices())
        offer = resolve((o for o, _, _ in choices), offer, approval, update)
        ask, host_id = next((ask, host) for o, ask, host in choices if o == offer)
        body = vast.build_create_body(
            image=vast.DEFAULT_IMAGE, disk_gb=vast.DEFAULT_DISK_GB, label=name
        )
        body["runtype"] = "ssh_direct"
        update(vast_host=host_id)
        result = request(slug, "PUT", f"/v0/asks/{ask}/", body=body, create=update)
        if result.get("success") is False and not result.get("new_contract"):
            update(create_rejected=True)
            raise RuntimeError("Vast.ai declined the rental")
        mid = result["new_contract"]
    else:
        from . import runpod_cli

        offer = resolve(runpod_rates(), offer, approval, update)
        host_id = None
        body = runpod_cli.api_body(
            runpod_cli.build_create_body(
                name=name,
                gpus=[offer["sku"]],
                cloud="SECURE",
                image=runpod_cli.DEFAULT_IMAGE,
                volume_gb=0,
                container_gb=120,
                pubkey=public,
                min_vcpu=8,
                min_ram=32,
                data_centers=[offer["region"]],
            )
        )
        del body["mounts"]
        body["gpu"].pop("allowedCudaVersions", None)
        body["gpu"]["minCudaVersion"] = "12.8"
        body["stopAt"] = datetime.fromtimestamp(deadline, UTC).isoformat(
            timespec="seconds"
        )
        mid = request(slug, "POST", "/pods", body=body, create=update)["id"]
    if not valid_id(slug, mid):
        raise ValueError("Invalid rental ID")
    update(machine=mid)
    return mid, host_id, offer


def launch(slug, name, key, offer, deadline, update, approval=None):
    from . import cloud_run, runpod_cli

    public = key.with_suffix(".pub").read_text().strip()
    # Serialize selection through create to avoid racing for the same Vast ask.
    with cloud_run.lock(key.parent.parent / f"{slug}.lock", wait=True):
        mid, host_id, offer = provision(
            slug, name, offer, public, deadline, update, approval
        )
    for _ in range(90):
        row = find(slug, name, mid)
        if row and slug == "runpod" and row["status"] == "RUNNING":
            # The v2 list can return RUNNING with null SSH and runtime fields.
            # Only the individual pod exposes the assigned direct TCP port.
            row = request(slug, "GET", f"/pods/{mid}")
            if row.get("id") != mid or row.get("name") != name:
                raise RuntimeError("RunPod returned a different rental")
        if row:
            state = row["actual_status"] if slug == "vast" else row["status"]
            if state in {"error", "offline", "stopped", "EXITED", "FAILED"}:
                raise RuntimeError("Rental failed to start")
            if state in {"running", "RUNNING"}:
                cost = row["dph_total"] if slug == "vast" else row["cost"]
                if (
                    not hardware_matches(slug, row, offer, host_id)
                    or not 0 < cost <= offer["rate"] + 1e-8
                ):
                    raise RuntimeError("Rental hardware or rate changed")
                if slug == "vast":
                    ip, port, kind = vast.ssh_endpoint(row)
                    if kind != "direct":
                        ip = None
                else:
                    pod = runpod_cli.pod_view(row)
                    ip, port = pod["publicIp"], pod["portMappings"].get("22")
                if ip and port:
                    addr = ipaddress.IPv4Address(ip)
                    if (
                        not addr.is_global
                        or addr.is_multicast
                        or not 1 <= int(port) <= 65535
                    ):
                        raise ValueError("Invalid direct SSH address")
                    if slug == "vast":
                        result = request(
                            slug,
                            "POST",
                            f"/v0/instances/{mid}/ssh/",
                            body={"ssh_key": public},
                        )
                        if result.get("success") is not True:
                            raise RuntimeError("Instance SSH key not accepted")
                    update(stage="Connecting over SSH")
                    return f"root@{addr}", int(port)
        time.sleep(5)
    raise RuntimeError("Rental did not become ready")


def release(slug, job, key, update):
    if job.get("rental_start") and not job.get("released"):
        mid = job.get("machine")
        stopping = bool(mid and job.get("delete_requested") == mid)
        empty = 0
        sent = False
        for _ in range(12):
            row = find(slug, job["id"], mid)
            if row is None:
                if stopping or job.get("create_rejected"):
                    empty += 1
                    if empty == 2:
                        update(released=time.time())
                        break
                    time.sleep(5)
                    continue
                # A lost create response can precede visibility by several
                # minutes. Retain the cleanup block and retry, never rent again.
                raise RuntimeError("Rental outcome unknown")
            empty = 0
            if job.get("create_rejected"):
                raise RuntimeError("Unexpected rental after a rejected request")
            if not mid:
                if not hardware_matches(slug, row, job["offer"], job.get("vast_host")):
                    raise RuntimeError("Could not establish rental ownership")
                mid = row["id"]
                update(machine=mid)
            if not sent:
                path = f"/v0/instances/{mid}/" if slug == "vast" else f"/pods/{mid}"
                update(delete_requested=mid)
                request(slug, "DELETE", path)
                stopping = sent = True
            time.sleep(5)
        else:
            raise RuntimeError("Rental release pending")
    if job.get("key_pending"):
        key.unlink(missing_ok=True)
        key.with_suffix(".pub").unlink(missing_ok=True)
        update(key_pending=False)
