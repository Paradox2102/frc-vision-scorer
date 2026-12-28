"""One bounded provider check per invocation. Step Functions owns waits and retries."""

import os
import re
import time
from datetime import datetime


def one(rows):
    found = list(rows)
    if len(found) > 1:
        raise ValueError("Ambiguous resource")
    return found[0] if found else None


def check(client, action, state, now):
    name = state["name"]
    if not re.fullmatch(r"frc-[0-9a-f]{16}", name):
        raise ValueError("Invalid rental identity")
    deadline = datetime.fromisoformat(state["deadline"]).timestamp()

    def key():
        return one(k for k in client.ssh_keys.list() if k.key_name == name)

    rows = client.instances.list()
    row = one(m for m in rows if m.name == name)
    if action == "preflight":
        if row or not key() or not 60 < deadline - now <= 7203:
            raise ValueError("Cannot arm deadline")
        # Only validated job metadata passes to the wait state.
        return {"name": name, "deadline": state["deadline"], "checked": now}

    if action != "release" or now < deadline:
        raise ValueError("Outside release window")
    mid = state.get("machine")
    if row:
        if row.machine_id <= 0 or mid not in (None, row.machine_id):
            raise ValueError("Instance identity changed")
        if row.status != "Destroying":
            client.instances.destroy(row.machine_id)
        return dict(state, machine=row.machine_id, empty=0)
    if mid and any(m.machine_id == mid for m in rows):
        raise ValueError("Instance renamed")
    empty = state.get("empty", 0) + 1
    if empty >= (2 if mid else 6):
        pending = key()
        if not pending:
            return {"done": True}
        if mid or now >= deadline + 480:
            client.ssh_keys.remove(pending.key_id)
    return dict(state, empty=empty)


def handler(event, context):
    import boto3
    from jarvislabs import Client

    try:
        secret = boto3.client("secretsmanager").get_secret_value(
            SecretId=os.environ["JARVIS_SECRET_ARN"]
        )["SecretString"]
        if not secret.strip():
            raise ValueError("Missing secret")
        with Client(api_key=secret.strip()) as client:
            return check(client, event["action"], event["state"], time.time())
    except Exception:  # noqa: BLE001 - sanitize all SDK failures
        # Never put provider payloads or credentials in execution history.
        raise RuntimeError("Jarvis guard check failed") from None
