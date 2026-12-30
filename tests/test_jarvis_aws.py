"""Exercise the managed guard protocol without AWS, Jarvis or a scorer host."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

from deploy.jarvis_timeout.worker import handler
from deploy.runpod import cloud_provider, jarvis_aws, jarvis_guard

ARN = "arn:aws:states:us-west-2:123456789012:stateMachine:test"
NAME = "frc-0123456789abcdef"
REQUEST = {"name": NAME, "deadline": "1970-01-01T01:00:00Z"}
EXECUTION = ARN.replace(":stateMachine:", ":execution:") + ":" + NAME


def account():
    client = Mock()
    client.instances.list.return_value = []
    client.ssh_keys.list.return_value = [Obj(key_name=NAME, key_id="one")]
    return client


@pytest.mark.parametrize(
    "result",
    [
        "ok",
        "failed",
        "wrong-name",
        "wrong-deadline",
        "skew",
        "receipt-only",
        "wrong-execution",
    ],
)
def test_managed_guard_before_rental(result, monkeypatch, tmp_path):
    monkeypatch.setenv("PARALLAX_JARVIS_GUARD_ARN", ARN)
    monkeypatch.setattr(
        "deploy.runpod.jarvis_native.CONFIRMATION", tmp_path / "missing"
    )
    monkeypatch.delenv("PARALLAX_JARVIS_GUARD_HOST", raising=False)
    assert jarvis_guard.guard_host() == ARN
    now = [100]
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda t: now.__setitem__(0, now[0] + t))
    actions = []

    def aws(region, action, *args):
        assert region == "us-west-2"
        actions.append(action)
        if action == "start-execution":
            assert json.loads(args[-1]) == REQUEST
            return {
                "executionArn": "other" if result == "wrong-execution" else EXECUTION
            }
        assert action == "get-execution-history" and EXECUTION in args
        if result == "failed":
            return {"events": [{"type": "ExecutionFailed"}]}
        if result == "receipt-only" or actions.count(action) == 1:
            return {"events": [{"type": "ExecutionStarted"}]}
        state = handler.check(account(), "preflight", REQUEST, 100)
        if result == "wrong-name":
            state["name"] = "another"
        if result == "wrong-deadline":
            state["deadline"] = "later"
        if result == "skew":
            state["checked"] += 300
        return {
            "events": [
                {
                    "type": "WaitStateEntered",
                    "stateEnteredEventDetails": {
                        "name": "Deadline",
                        "input": json.dumps(state),
                    },
                }
            ]
        }

    monkeypatch.setattr(jarvis_aws, "aws", aws)
    job = {
        "id": NAME,
        "deadline": 3600,
        "offer": {"gpu": "L4", "spot": False, "region": "IN2"},
    }
    worker = cloud_provider.Jarvis(job, tmp_path)
    monkeypatch.setattr(worker, "generate_key", lambda update: None)
    monkeypatch.setattr(worker, "rates", lambda: [job["offer"]])

    def local(cmd, *args):
        actions.append(cmd)
        if cmd == "create":
            raise TimeoutError("simulated lost response")

    monkeypatch.setattr(cloud_provider, "jl", local)
    with pytest.raises(TimeoutError if result == "ok" else RuntimeError):
        worker.create(job.update)
    if result == "ok":
        assert actions == [
            "ssh-key",
            "start-execution",
            "get-execution-history",
            "get-execution-history",
            "create",
        ]
    else:
        assert "create" not in actions


def test_scorer_offline_after_arm():
    cloud = account()
    state = handler.check(cloud, "preflight", REQUEST, 100)
    ours = Obj(name=NAME, machine_id=8, status="Running")
    other = Obj(name="other", machine_id=1, status="Running")
    cloud.instances.list.return_value = [other, ours]
    with pytest.raises(ValueError):
        handler.check(cloud, "release", state, 3599)
    cloud.instances.destroy.assert_not_called()
    state = handler.check(cloud, "release", state, 3600)
    cloud.instances.destroy.assert_called_once_with(8)
    ours.machine_id = 9
    with pytest.raises(ValueError):
        handler.check(cloud, "release", state, 3601)
    cloud.instances.destroy.assert_called_once_with(8)
    cloud.instances.list.return_value = [other]
    state = handler.check(cloud, "release", state, 3605)
    cloud.ssh_keys.remove.assert_not_called()
    state = handler.check(cloud, "release", state, 3610)
    cloud.ssh_keys.remove.assert_called_once_with("one")
    cloud.ssh_keys.list.return_value = []
    assert handler.check(cloud, "release", state, 3615) == {"done": True}


def test_missing_key_preexisting_name_and_late_creation():
    client = account()
    client.ssh_keys.list.return_value = []
    with pytest.raises(ValueError):
        handler.check(client, "preflight", REQUEST, 100)
    client = account()
    state = handler.check(client, "preflight", REQUEST, 100)
    for n in range(10):
        state = handler.check(client, "release", state, 3600 + n * 5)
    client.ssh_keys.remove.assert_not_called()
    client.instances.list.return_value = [
        Obj(name=NAME, machine_id=3, status="Running")
    ]
    with pytest.raises(ValueError):
        handler.check(client, "preflight", REQUEST, 100)
    handler.check(client, "release", state, 3650)
    client.instances.destroy.assert_called_once_with(3)


def test_provider_error_is_sanitized(monkeypatch):
    monkeypatch.setenv("JARVIS_SECRET_ARN", "fixture")
    mock = Mock()
    mock.client.return_value.get_secret_value.return_value = {"SecretString": "private"}
    mock.Client.side_effect = ValueError("private")
    for module in ("boto3", "jarvislabs"):
        monkeypatch.setitem(sys.modules, module, mock)
    with pytest.raises(RuntimeError, match="Jarvis guard check failed") as err:
        handler.handler({}, None)
    assert "private" not in str(err.value) and err.value.__suppress_context__


def test_workflow():
    yaml = pytest.importorskip("yaml")
    template = Path(handler.__file__).parents[1] / "template.yaml"
    props = yaml.safe_load(template.read_text())["Resources"]["Guard"]["Properties"]
    assert props["Type"] == "STANDARD"
    workflow = props["Definition"]
    states = workflow["States"]
    verify = states[workflow["StartAt"]]
    assert verify["Parameters"] == {"action": "preflight", "state.$": "$"}
    assert states[verify["Next"]] == {
        "Type": "Wait",
        "TimestampPath": "$.deadline",
        "Next": "Release",
    }
    release = states["Release"]
    assert release["Parameters"] == {"action": "release", "state.$": "$"}
    assert release["Retry"][0]["ErrorEquals"] == ["States.ALL"]
    confirm = states[release["Next"]]
    assert states[confirm["Default"]]["Next"] == "Release"
    assert states[confirm["Choices"][0]["Next"]]["Type"] == "Succeed"
