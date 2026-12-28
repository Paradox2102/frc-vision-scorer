"""Arm a Standard Step Functions execution through the scorer's AWS CLI."""

import json
import math
import os
import re
import subprocess
import time
from datetime import UTC, datetime


def configured():
    arn = os.environ.get("PARALLAX_JARVIS_GUARD_ARN", "")
    if arn and not re.fullmatch(
        r"arn:aws:states:[a-z0-9-]+:\d{12}:stateMachine:[A-Za-z0-9_-]+", arn
    ):
        raise ValueError("Invalid Jarvis guard state machine ARN")
    return arn


def aws(region, *args):
    result = subprocess.run(
        [
            "aws",
            "stepfunctions",
            *args,
            "--region",
            region,
            "--no-cli-pager",
            "--output",
            "json",
        ],
        check=True,
        capture_output=True,
        timeout=12,
    )
    return json.loads(result.stdout)


def arm(arn, name, deadline):
    region = arn.split(":")[3]
    timestamp = datetime.fromtimestamp(math.floor(deadline), UTC).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    request = {"name": name, "deadline": timestamp}
    before = time.time()
    result = aws(
        region,
        "start-execution",
        "--state-machine-arn",
        arn,
        "--name",
        name,
        "--input",
        json.dumps(request),
    )
    execution = arn.replace(":stateMachine:", ":execution:") + ":" + name
    if result.get("executionArn") != execution:
        raise RuntimeError("Unexpected Jarvis guard execution")
    # A StartExecution receipt alone says nothing about account access.
    while time.time() - before < 40:
        events = aws(
            region,
            "get-execution-history",
            "--execution-arn",
            execution,
            "--reverse-order",
            "--no-paginate",
        )["events"]
        if events:
            event = events[0]
            if event["type"] == "WaitStateEntered":
                detail = event["stateEnteredEventDetails"]
                state = json.loads(detail["input"])
                checked = state.pop("checked", 0)
                now = time.time()
                if (
                    detail["name"] == "Deadline"
                    and state == request
                    and before - 3 <= checked <= now + 3
                    and deadline - now > 60
                ):
                    return
                break
            if (
                event["type"].startswith("Execution")
                and event["type"] != "ExecutionStarted"
            ):
                break
        time.sleep(1)
    raise RuntimeError(
        "Jarvis guard did not confirm the deadline. Inspect Step Functions history."
    )
