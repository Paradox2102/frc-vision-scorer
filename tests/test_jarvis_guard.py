"""Exercise both ends of the deadline protocol with no credentials or network."""

import shlex
import subprocess
import sys
import time

import pytest

from deploy.runpod import cloud_provider
from deploy.runpod import jarvis_guard as guard

NAME = "frc-0123456789abcdef"


def test_offline_scorer_cleanup(monkeypatch):
    now = [10]
    calls = []
    other = {"machine_id": 91, "name": "another-job"}
    ours = {"machine_id": 17, "name": NAME, "status": "Running"}
    states = iter(
        [[other, ours], [other, ours], [other, ours], [other], [other], [other]]
    )
    keys = [{"key_name": NAME, "key_id": 8}, {"key_name": "other", "key_id": 9}]

    def fake(binary, *args):
        assert now[0] >= 70
        if args == ("list",):
            return next(states)
        if args == ("ssh-key", "list"):
            return keys
        calls.append((now[0], args))
        if len(calls) == 1:
            raise subprocess.TimeoutExpired("jl", 30)
        if args[0] == "ssh-key":
            keys.pop(0)

    monkeypatch.setattr(guard, "jl", fake)
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(
        time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds)
    )
    guard.enforce("jl", NAME, 70)
    assert calls == [
        (70, ("destroy", 17, "--yes")),
        (75, ("destroy", 17, "--yes")),
        (80, ("destroy", 17, "--yes")),
        (90, ("ssh-key", "remove", 8, "--yes")),
    ]


@pytest.mark.parametrize("answer", [None, "wrong", "skew", "ok"])
def test_creation_requires_guard(monkeypatch, tmp_path, answer):
    deadline = int(time.time()) + 3600
    job = {
        "id": NAME,
        "deadline": deadline,
        "offer": {"gpu": "L4", "region": "IN2", "spot": False},
    }
    worker = cloud_provider.Jarvis(job, tmp_path)
    monkeypatch.setattr(worker, "generate_key", lambda update: None)
    monkeypatch.setattr(worker, "rates", lambda: [job["offer"]])
    calls = []

    def fake(*args):
        calls.append(args[0])
        if args[0] == "create":
            raise TimeoutError("lost response")

    monkeypatch.setattr(cloud_provider, "jl", fake)
    monkeypatch.delenv("PARALLAX_JARVIS_GUARD_ARN", raising=False)
    monkeypatch.setattr(
        "deploy.runpod.jarvis_native.CONFIRMATION", tmp_path / "missing"
    )
    monkeypatch.delenv("PARALLAX_JARVIS_GUARD_HOST", raising=False)
    if answer:
        monkeypatch.setenv("PARALLAX_JARVIS_GUARD_HOST", "otherhost")

    def ssh(cmd, **kw):
        assert cmd[0] == "ssh" and cmd[-2] == "otherhost"
        assert "StrictHostKeyChecking=yes" in " ".join(cmd)
        assert shlex.split(cmd[-1])[3:5] == [NAME, str(deadline)]
        assert "def enforce(" in kw["input"]
        calls.append("guard")
        ack = (
            f"armed {NAME} {deadline} {time.time() + (300 if answer == 'skew' else 0)}"
        )
        return subprocess.CompletedProcess(cmd, 0, "" if answer == "wrong" else ack)

    monkeypatch.setattr(subprocess, "run", ssh)
    with pytest.raises(TimeoutError if answer == "ok" else RuntimeError):
        worker.create(job.update)
    if answer == "ok":
        assert (
            calls == ["ssh-key", "guard", "create"]
            and job["guard_deadline"] == deadline
        )
    else:
        assert "create" not in calls and "rental_start" not in job


def test_manager_starts_standalone_process(monkeypatch):
    monkeypatch.setattr(guard.Path, "read_text", lambda self: "independent")
    monkeypatch.setattr(guard.shutil, "which", lambda cmd: "/trusted/jl")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "yes")
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    guard.start("worker", NAME, 1234, "local")
    check, launch, active = calls
    assert "--wait" in check and check[-3:] == ["preflight", "/trusted/jl", NAME]
    assert (
        "--wait" not in launch
        and "--user" in launch
        and "--service-type=exec" in launch
    )
    assert launch[-4:] == ["enforce", "/trusted/jl", NAME, "1234"]
    assert active[-1] == "parallax-" + NAME
    with pytest.raises(RuntimeError):
        guard.start("worker", NAME, 1234, "independent")


def test_guard_no_scorer_or_jarvis_needed_after_start(tmp_path):
    # Execute the actual remote worker entrypoint against an isolated fake CLI.
    executable = tmp_path / "jl"
    executable.write_text(f"""#!{sys.executable}
import json,sys,pathlib
p=pathlib.Path('destroyed')
a=sys.argv[1:-1]
if a==['list']:
 print(json.dumps([] if p.exists() else [dict(machine_id=17,name='{NAME}',status='Running')]))
elif a==['destroy','17','--yes']:
 p.touch()
 print('true')
elif a==['ssh-key','list']:
 print('[]')
else: raise AssertionError(a)
""")
    executable.chmod(0o700)
    source = guard.Path(guard.__file__).read_text()
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import time; time.sleep=lambda _:None\n" + source,
            "enforce",
            str(executable),
            NAME,
            "0",
        ],
        check=True,
        cwd=tmp_path,
        timeout=8,
    )
    assert (tmp_path / "destroyed").exists()


@pytest.mark.parametrize(
    "keys,rows",
    [
        ([], []),
        ([{"key_name": NAME}], [{"name": NAME}]),
        ([{"key_name": NAME}] * 2, []),
    ],
)
def test_preflight_requires_unique_key_and_unused_name(monkeypatch, keys, rows):
    monkeypatch.setattr(
        guard, "jl", lambda binary, *args: keys if args[0] == "ssh-key" else rows
    )
    with pytest.raises((RuntimeError, ValueError)):
        guard.preflight("jl", NAME)


def test_late_instance_and_ambiguous_names(monkeypatch):
    now = [100]
    ours = {"machine_id": 17, "name": NAME, "status": "Running"}
    states = iter([[]] * 7 + [[ours, dict(ours, machine_id=88)], [ours], [], []])
    mutations = []

    def fake(binary, *args):
        if args == ("list",):
            return next(states)
        if args == ("ssh-key", "list"):
            return [{"key_name": NAME, "key_id": 8}] if not mutations else []
        mutations.append((now[0], args))

    monkeypatch.setattr(guard, "jl", fake)
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(
        time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds)
    )
    guard.enforce("jl", NAME, 100)
    assert mutations == [(140, ("destroy", 17, "--yes"))]
