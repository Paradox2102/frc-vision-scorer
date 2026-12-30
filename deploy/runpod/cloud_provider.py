"""A dedicated machine per rental, optionally shared across matches. Provider code never selects by GPU alone."""

import subprocess
import time

from . import jarvis_guard, jarvis_native, lambda_cloud, marketplace
from .cloud_selection import quote, resolve
from .jarvis import endpoint, jl, offers, remote_cmd


class Dedicated:
    def __init__(self, job, directory):
        self.name = job["id"]
        self.recovering = job.get("stage") not in (None, "Queued")
        self.deadline = job.get("deadline")
        self.offer = job["offer"]
        self.approval = job.get("approval")
        self.directory = directory
        self.key = directory / "identity"

    def generate_key(self, update):
        subprocess.run(
            [
                "ssh-keygen",
                "-q",
                "-t",
                "ed25519",
                "-N",
                "",
                "-C",
                self.name,
                "-f",
                self.key,
            ],
            check=True,
            timeout=10,
        )
        update(key_pending=True)

    def connect(self, host, port=22):
        ssh = [
            "ssh",
            "-i",
            str(self.key),
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"UserKnownHostsFile={self.directory}/hosts",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "ServerAliveInterval=30",
            "-p",
            str(port),
            host,
        ]
        for _ in range(20):
            if (
                subprocess.run(
                    remote_cmd(ssh, "true"), check=False, timeout=25
                ).returncode
                == 0
            ):
                return ssh
            time.sleep(4)
        raise RuntimeError("SSH not ready")


class Jarvis(Dedicated):
    @staticmethod
    def rates(*, vm=False):
        currency = jl("status")["currency"]
        rows = jl("gpus")
        choices = []
        for spot in (True, False):
            for price, row in offers(rows, spot, vm=vm):
                choices.append(
                    {
                        "provider": "Jarvis Labs",
                        **({"workload_type": "vm"} if vm else {}),
                        "currency": currency,
                        "gpu": row["gpu_type"],
                        "region": row["region"],
                        "vram": int(row["vram"]),
                        "spot": spot,
                        "rate": price,
                        "available": int(
                            row[
                                "spot_num_free_devices"
                                if spot
                                else "effective_num_free_devices"
                            ]
                        ),
                    }
                )
        return sorted(choices, key=lambda x: (x["rate"], x["gpu"] != "L4"))

    def create(self, update):
        guard = jarvis_guard.guard_host()
        # Reject a different login or oversized job before registering a key.
        native = None
        if guard == "native":
            native = jarvis_guard.arm(guard, self.name, self.deadline)
        self.generate_key(update)
        jl("ssh-key", "add", self.key.with_suffix(".pub"), "--name", self.name)
        o = self.offer
        vm = o.get("workload_type") == "vm"
        rates = self.rates(vm=True) if vm else self.rates()
        o = self.offer = resolve(rates, o, self.approval, update)
        if guard != "native":
            jarvis_guard.arm(guard, self.name, self.deadline)
        elif not native or self.deadline - time.time() <= 60:
            raise RuntimeError("Native Jarvis deadline unavailable")
        update(
            stage="Provisioning GPU",
            rental_start=time.time(),
            **(
                {"native_account": native, "autopause_minutes": 60}
                if native
                else {"guard_deadline": self.deadline}
            ),
        )
        # Never retry a create, even if the response is lost. Cleanup looks up
        # the unique job name independently of whether we received a machine id.
        instance = jl(
            "create",
            "--gpu",
            o["gpu"],
            "--region",
            o["region"],
            "--storage",
            100,
            "--name",
            self.name,
            "--yes",
            *(["--vm"] if vm else []),
            *(["--spot"] if o["spot"] else []),
        )
        machine = int(instance["machine_id"])
        update(machine=machine)
        instance = jl("get", machine)
        if (
            instance["name"] != self.name
            or instance["gpu_type"] != o["gpu"]
            or bool(instance["is_spot"]) != o["spot"]
        ):
            raise RuntimeError("Instance mismatch")
        host = endpoint(instance, machine, vm=vm)
        return self.connect(host)

    def release(self, job, update, *, locked_recovery=False):
        native = job.get("native_account")
        if native and self.recovering and native != jarvis_native.account():
            raise RuntimeError("Jarvis account changed")
        if job.get("rental_start") and not job.get("released"):
            # Do not trust an id alone, or a successful destroy response alone.
            empty = 0
            for _ in range(18):
                try:
                    rows = jl("list")
                    if not isinstance(rows, list):
                        raise TypeError()
                    matches = [m for m in rows if m["name"] == self.name]
                    if native and len(matches) > 1:
                        raise RuntimeError("Ambiguous Jarvis machine")
                    if not matches:
                        if any(m["machine_id"] == job.get("machine") for m in rows):
                            raise ValueError()
                        empty += 1
                        if empty >= (2 if job.get("machine") else 6):
                            if (
                                native
                                and not job.get("machine")
                                and time.time() < job["rental_start"] + 480
                            ):
                                raise RuntimeError("Waiting for delayed provisioning")
                            update(released=time.time())
                            break
                    elif len(matches) == 1:
                        empty = 0
                        row = matches[0]
                        if native:
                            if not jarvis_native.owned(row, job, self.directory):
                                raise RuntimeError("Jarvis rental identity changed")
                            if self.recovering and row["status"] != "Paused":
                                if not (
                                    locked_recovery
                                    and row["status"] == "Running"
                                    and type(row["is_spot"]) is bool
                                    and row["is_spot"] is job["offer"]["spot"]
                                    and jarvis_native.overdue(job)
                                ):
                                    raise RuntimeError(
                                        "Jarvis rental not ready for recovery"
                                    )
                        mid = int(row["machine_id"])
                        if mid == job.get("machine", mid):
                            if row.get("cost") and row["status"] == "Running":
                                update(session_cost=row["cost"])
                            update(machine=mid)
                            jl("destroy", mid, "--yes")
                except (
                    subprocess.SubprocessError,
                    TypeError,
                    KeyError,
                    ValueError,
                    OSError,
                ):
                    if native and self.recovering:
                        raise
                    empty = 0
                time.sleep(5)
            else:
                update(cleanup_failed=True)
                raise RuntimeError("Rental cleanup needs attention")
        if job.get("key_pending"):
            keys = jl("ssh-key", "list")
            if native and sum(k["key_name"] == self.name for k in keys) > 1:
                raise RuntimeError("Ambiguous Jarvis temporary key")
            for k in keys:
                if k["key_name"] == self.name:
                    jl("ssh-key", "remove", k["key_id"], "--yes")
            if native and any(
                k["key_name"] == self.name for k in jl("ssh-key", "list")
            ):
                raise RuntimeError("Jarvis key removal pending")
            self.key.unlink(missing_ok=True)
            self.key.with_suffix(".pub").unlink(missing_ok=True)
            update(key_pending=False)


class Lambda(Dedicated):
    rates = staticmethod(lambda_cloud.rates)

    def create(self, update):
        self.generate_key(update)
        host = lambda_cloud.launch(
            self.name, self.key, self.offer, update, self.approval
        )
        return self.connect(host)

    def release(self, job, update):
        lambda_cloud.release(job, self.key, update)


class Marketplace(Dedicated):
    @classmethod
    def rates(cls):
        return marketplace.rates(cls.slug)

    def create(self, update):
        self.generate_key(update)
        host, port = marketplace.launch(
            self.slug,
            self.name,
            self.key,
            quote(self.offer),
            self.deadline,
            update,
            self.approval,
        )
        return self.connect(host, port)

    def release(self, job, update):
        marketplace.release(self.slug, job, self.key, update)


class Vast(Marketplace):
    slug = "vast"


class RunPod(Marketplace):
    slug = "runpod"


PROVIDERS = {
    "Jarvis Labs": Jarvis,
    "Lambda Cloud": Lambda,
    "Vast.ai": Vast,
    "RunPod": RunPod,
}
