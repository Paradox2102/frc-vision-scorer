"""The timing script must know when another program shares the graphics chip, on NVIDIA and on a Mac."""
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts.onepass import timing


def client(pid, name, *spent):
    """One graphics client as ioreg prints it, with nanoseconds of graphics time."""
    use = ",".join(f'{{"API"="Metal","lastSubmittedTime"=5,"accumulatedGPUTime"={round(s * 1e9)}}}' for s in spent)
    return f'+-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x1>\n    {{\n      "AppUsage" = ({use})\n      "IOUserClientCreator" = "pid {pid}, {name}"\n    }}\n\n'


@pytest.fixture
def mac(monkeypatch):
    """A Mac whose ioreg answers with the given texts in turn, and a clock that stands at ``now[0]``."""
    texts, now = [], [100.0]

    def run(command, **_):
        assert command[0] == "ioreg", f"{command[0]} does not exist on a Mac"
        return SimpleNamespace(stdout=texts.pop(0))

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(timing.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(timing.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    return texts, now


def test_a_mac_names_the_programs_that_used_the_chip_during_a_run(mac):
    texts, now = mac
    mine = os.getpid()
    texts += [client(418, "WindowServer", 430, 3) + client(900, "Blender, beta", 10) + client(mine, "python3.12", 50),
              client(418, "WindowServer", 433.5, 3) + client(900, "Blender, beta", 25) + client(mine, "python3.12", 90) + client(901, "Late", 4)]
    start = timing.reading()
    now[0] += 50
    # 15 of 50 s is busy. The desktop's 7% and a new program's 8% are not, and the timed program itself never counts.
    assert timing.others(start)[0] == [(30, "Blender, beta")]


def test_a_mac_without_a_start_looks_for_a_second(mac):
    texts, _ = mac
    texts += [client(900, "Blender", 10), client(900, "Blender", 10.5)]
    assert timing.others()[0] == [(50, "Blender")]


def test_a_mac_that_lists_nothing_is_not_called_idle(mac):
    mac[0].append("")
    with pytest.raises(RuntimeError, match="ioreg"):
        timing.reading()


def test_nvidia_still_counts_memory(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    table = f"{os.getpid()}, 1800, python\n77, 5000, /usr/bin/blender\n78, 100, /usr/lib/Xorg\n"
    monkeypatch.setattr(subprocess, "run", lambda command, **_: SimpleNamespace(stdout=table) if command[0] == "nvidia-smi" else pytest.fail(command[0]))
    assert timing.others(timing.reading())[0] == [(5000, "blender")]


def test_a_replay_is_timed_with_the_cameras_it_was_solved_with(monkeypatch):
    from scripts.onepass import shots_audit
    from web.field.calibration import CameraCalibration

    monkeypatch.setattr(CameraCalibration, "from_json", lambda doc: ("solved with", doc["K"]))
    monkeypatch.setattr(shots_audit, "views", lambda summary, key: ("stored", summary["calibration_version"], key))
    saved = {"cameras": {n: {"calibration": {"K": i}, "check": {}} for i, n in enumerate(("main", "corner_left"))}}
    assert timing.cameras(saved, {}, "2026cur_qm8") == {"main": ("solved with", 0), "corner_left": ("solved with", 1)}
    assert timing.cameras({}, {"calibration_version": "v1"}, "2026cur_qm8") == ("stored", "v1", "2026cur_qm8")
