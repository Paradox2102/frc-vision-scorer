"""Offline launcher tool contracts, including hosts without the ML environment."""

import json
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from launcher import __main__ as cli
from launcher import config, diagnostics, installer
from launcher.benchmark import choose_workers
from launcher.config import Hardware, Store, settings
from launcher.runtime import Runtime
from launcher.server import LauncherServer

GPU = Hardware("Linux", "x86_64", "NVIDIA RTX", 24576, 12, 32)
SAMPLE = {
    "frame_workers": 4,
    "parallel_analysis": True,
    "hud_ms": {"serial": 20.0, "parallel": 16.0},
    "load_ms": {"1": 30.0, "4": 10.0},
    "cpus": 12,
    "detector_ms": 7.0,
}


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    for key in config.KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(installer, "missing_weights", lambda *_: [])
    monkeypatch.setattr(installer.shutil, "which", lambda name: "/bin/" + name)
    store = Store(tmp_path, tmp_path / "prefs")
    return Runtime(store, GPU)


def test_detect_quota_and_memory(monkeypatch):
    monkeypatch.setattr(config.platform, "system", lambda: "Linux")
    monkeypatch.setattr(config.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    monkeypatch.setattr(
        os, "sysconf", lambda key: 2**26 if key == "SC_PHYS_PAGES" else 4096, raising=False
    )
    monkeypatch.setattr(
        config,
        "_read",
        lambda path: {
            "/proc/cpuinfo": "model name : Test CPU",
            "/sys/fs/cgroup/memory/memory.limit_in_bytes": str(48 * 2**30),
        }.get(path, ""),
    )

    def probe(*args):
        assert args[2] == "1"
        return "NVIDIA L40S, 46080, 24000, 585.1"

    monkeypatch.setattr(config, "probe", probe)
    hw = config.detect()
    assert hw.recommended == "nvidia-48gb"
    assert (hw.vram, hw.free_vram, hw.driver, hw.cpu, hw.ram) == (
        46080,
        24000,
        "585.1",
        "Test CPU",
        48,
    )


def test_amd_card_memory_stays_with_selected_device(tmp_path, monkeypatch):
    for index, size in enumerate((16, 24)):
        path = tmp_path / str(index)
        path.mkdir()
        for name, value in {
            "vendor": "0x1002",
            "product_name": f"Radeon {index}",
            "mem_info_vram_total": str(size * 2**30),
            "mem_info_vram_used": str(2**30),
        }.items():
            (path / name).write_text(value)
    files = list(tmp_path.glob("*/vendor"))
    monkeypatch.setattr(Path, "glob", lambda *a: files)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    assert config._amd_device() == ("AMD Radeon 0", 16384, 15360)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1")
    assert config._amd_device() == ("AMD Radeon 1", 24576, 23552)


def test_rescan_refreshes_without_saving(runtime, monkeypatch):
    monkeypatch.setattr(
        "launcher.server.detect", lambda: replace(GPU, vram=81920, cpus=16, ram=64)
    )
    with LauncherServer(runtime) as server:
        server.api("rescan", {"settings": {}})
        server.worker.join(timeout=5)
        assert server.api("preview", {"settings": {}})["recommendations"]["jobs"] == 2
        assert not runtime.store.preferences.exists()


def test_install_preview_does_not_change_checkout(runtime, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Runtime", lambda: runtime)
    assert cli.main(["install", "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["environments"] == {".venv": "missing", ".venv-gemma4": "missing"}
    assert "cu128" in preview["source"]
    assert not list(runtime.store.root.iterdir())
    assert cli.main(["install", "--runtime", "docker", "--dry-run", "--repair"]) == 1
    assert "rebuild" in json.loads(capsys.readouterr().out)["blocked"]


def test_install_stamps_and_repairs_only_on_request(runtime, monkeypatch):
    root = runtime.store.root
    for path in installer.requirements(installer.APP, "CUDA"):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(config.ROOT / path, root / path)
    directory = root / ".venv"
    (directory / "bin").mkdir(parents=True)
    (directory / "bin/python").touch()
    (directory / "pyvenv.cfg").touch()
    calls = []

    def install(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", install)
    cfg = {"reader": "hosted"}
    runtime.install(cfg)
    assert not calls
    runtime.install(cfg, repair=True)
    assert runtime.plan(cfg)["installation"]["environments"] == {".venv": "current"}
    assert all(".venv-gemma4" not in " ".join(cmd) for cmd in calls)
    (directory / installer.STAMP).write_text("previous")
    assert runtime.plan(cfg)["installation"]["environments"][".venv"] == "outdated"
    assert not list(installer.install_steps(root, "CUDA", False))


def test_only_selected_weights_are_fetched(runtime, monkeypatch):
    def missing(root, local):
        return ["models/check.pt"] if not local else ["models/check.pt", "judge.tar"]

    monkeypatch.setattr(installer, "missing_weights", missing)
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("launcher.runtime.check_weights", lambda *_: None)
    monkeypatch.setenv("PARALLAX_HOME", str(runtime.store.root / "cache"))
    runtime.install({"runtime": "docker", "reader": "hosted"})
    assert calls[0] == ["git", "lfs", "pull", "--include=models/check.pt", "--exclude="]


@pytest.mark.parametrize(
    ("hw", "backend"),
    [
        (Hardware("Darwin", "arm64", "M5", 0, 12, 32), "MPS"),
        (Hardware("Linux", "x86_64", "AMD Radeon", 24576, 12, 48), "ROCm"),
    ],
)
def test_no_credentials_still_exercises_local_models(runtime, monkeypatch, hw, backend):
    runtime.hw = hw
    binary = runtime.store.root / installer.APP
    binary.parent.mkdir(parents=True)
    binary.touch()

    def probe(cmd, **kwargs):
        assert cmd[1:] == [
            "-m",
            "launcher.diagnostics",
            "--backend",
            backend,
            "--models",
        ]
        kwargs["stdout"].write(
            b'PARALLAX_RESULT {"name":"SAM 3","status":"pass","detail":"OK"}\n'
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", probe)
    with pytest.raises(ValueError, match="launch requirements"):
        runtime.check({}, models=True)
    assert runtime.report[-1]["name"] == "SAM 3"
    assert any(row["status"] == "fail" for row in runtime.report)


def test_doctor_reports_failures_without_child_secrets(runtime, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Runtime", lambda: runtime)
    # The simulated Linux Docker host supplies both IDs even on Windows.
    monkeypatch.setattr(os, "getuid", lambda: 1000, raising=False)
    monkeypatch.setattr(os, "getgid", lambda: 1000, raising=False)

    def run(cmd, **kwargs):
        kwargs["stdout"].write(
            b'secret-in-log\nPARALLAX_RESULT {"name":"CUDA","status":"fail","detail":"Check GPU access"}\n'
        )
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(subprocess, "run", run)
    assert cli.main(["doctor", "--runtime", "docker", "--json"]) == 1
    data = capsys.readouterr().out
    assert "secret-in-log" not in data
    assert json.loads(data)["checks"][-1]["detail"] == "Check GPU access"
    assert "secret-in-log" in runtime.log.read_text()


def test_diagnostic_exceptions_stay_local(capsys):
    def fail():
        raise ValueError("signed-url")

    assert not diagnostics.check("SAM", fail, "Try again.")
    out = capsys.readouterr()
    assert "signed-url" not in out.out and "signed-url" in out.err


def test_rocm_target_checked_before_allocating(monkeypatch, capsys):
    import sys
    from types import SimpleNamespace

    props = SimpleNamespace(gcnArchName="gfx1036")
    cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda i: props,
        get_arch_list=lambda: ["gfx1030", "gfx950"],
    )
    torch = SimpleNamespace(version=SimpleNamespace(hip="7.1"), cuda=cuda)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torchvision", SimpleNamespace())
    assert not diagnostics.check(
        "ROCm", lambda: diagnostics.accelerator("ROCm"), "Retry"
    )
    assert "no ROCm kernels for gfx1036" in capsys.readouterr().out
    props.gcnArchName = "gfx950:sramecc+:xnack-"
    diagnostics.check_rocm_target(cuda)
    cuda.get_arch_list = list
    diagnostics.check_rocm_target(cuda)


@pytest.fixture
def benchmark_ready(runtime):
    python = runtime.store.root / installer.APP
    python.parent.mkdir(parents=True)
    python.touch()


@pytest.mark.usefixtures("benchmark_ready")
def test_tuning_scope_overrides_and_clear(runtime, monkeypatch):
    monkeypatch.setattr(runtime, "_probe", lambda *_: SAMPLE)
    assert choose_workers({"1": 100.0, "2": 10.4, "4": 10.0}) == 2
    with LauncherServer(runtime) as server:
        data = {"settings": {}}
        runtime.benchmark({})
        assert not runtime.store.tuning.exists()
        assert server.api("preview", data)["tuning"]["candidate"] == SAMPLE
        with pytest.raises(ValueError, match="Run the benchmark"):
            server.api("apply", {"settings": {"runtime": "docker"}})
        plan = server.api("apply", data)
        assert plan["tuning"]["active"] == SAMPLE
        assert plan["env"]["SAM3_FRAME_LOAD_WORKERS"] == "4"
        assert plan["env"]["PARALLEL_ANALYSIS"] == "1"
        if os.name == "posix":
            assert runtime.store.tuning.stat().st_mode & 0o777 == 0o600
        assert not runtime.store.preferences.exists()
        manual = runtime.plan({"parallel_analysis": "off", "frame_workers": 1})
        assert manual["env"]["PARALLEL_ANALYSIS"] == "0"
        assert manual["env"]["SAM3_FRAME_LOAD_WORKERS"] == "1"
        runtime.hw = replace(GPU, free_vram=14800)
        assert runtime.plan({})["tuning"]["active"]
        for other in [
            {"runtime": "docker"},
            {"jobs": 2},
            {"reader": "hosted"},
            {"profile": "nvidia-32gb"},
        ]:
            plan = runtime.plan(other)
            assert not plan["tuning"]["active"]
            assert "SAM3_FRAME_LOAD_WORKERS" not in plan["env"]
        runtime.hw = replace(GPU, cpus=2)
        assert not runtime.plan({})["tuning"]["active"]
        server.api("clear", data)
        assert not runtime.store.tuning.exists()


@pytest.mark.usefixtures("benchmark_ready")
def test_benchmark_cli_preview_and_apply(runtime, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Runtime", lambda: runtime)
    monkeypatch.setattr(runtime, "_probe", lambda *_: SAMPLE)
    assert cli.main(["benchmark", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["benchmark"] == SAMPLE
    assert not runtime.store.tuning.exists()
    assert cli.main(["benchmark", "--apply"]) == 0
    assert runtime.plan({})["tuning"]["active"]
    assert cli.main(["benchmark", "--clear"]) == 0
    assert not runtime.store.tuning.exists()


@pytest.mark.parametrize("value", [-1, 65, True, 1.5])
def test_frame_worker_limits(value):
    with pytest.raises(ValueError):
        settings({"frame_workers": value})


@pytest.mark.usefixtures("benchmark_ready")
def test_bad_tuning_never_enters_child_environment(runtime, monkeypatch):
    monkeypatch.setattr(runtime, "_probe", lambda *_: SAMPLE)
    runtime.benchmark({}, apply=True)
    path = runtime.store.tuning
    for bad in [
        {"frame_workers": 999},
        {"parallel_analysis": "1"},
        {"frame_workers": False},
    ]:
        record = json.loads(path.read_text())
        record["result"] = SAMPLE | bad
        path.write_text(json.dumps(record))
        assert "SAM3_FRAME_LOAD_WORKERS" not in runtime.plan({})["env"]
    path.write_text("{")
    assert not runtime.plan({})["tuning"]["active"]


@pytest.mark.usefixtures("benchmark_ready")
def test_preset_export_uses_fixed_workload_and_no_credentials(
    runtime, monkeypatch, capsys
):
    from launcher.reports import medians, records, references

    runtime.store.save({"mode": "detail", "chunk": 333}, {"HF_TOKEN": "private-token"})
    monkeypatch.setattr(cli, "Runtime", lambda: runtime)
    samples = {
        "loaders": 12,
        "torch": "2.10.0+cu128",
        "samples": {
            name: [{"seconds": float(i * fps), "peak_mib": 5400} for i in (1, 3, 2)]
            for name, fps in config.MODES.items()
        },
    }
    calls = []

    def probe(plan, args):
        assert plan["settings"]["chunk"] == 200
        assert (
            plan["env"]["SAM3_PARALLEL_MAX"]
            == plan["env"]["MAX_CONCURRENT_JOBS"]
            == "1"
        )
        calls.append(args[0])
        return samples if args[0] == "launcher.presets" else SAMPLE

    monkeypatch.setattr(runtime, "_probe", probe)
    folder = runtime.store.root / "benchmarks/results"
    folder.mkdir(parents=True)
    out = folder / "test.json"
    args = [
        "benchmark",
        "--presets",
        "--provider",
        "vast",
        "--json",
        "--export",
        str(out),
    ]
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["tracking"] == samples
    assert calls == ["launcher.presets", "launcher.benchmark"]
    assert not runtime.store.tuning.exists()
    assert runtime.store.load()["chunk"] == 333
    assert "private-token" not in out.read_text()
    [(filename, row)] = records(runtime.store.root)
    assert filename == "test.json" and row["provider"] == "vast"
    assert medians(row["tracking"]) == {"speed": 10, "balanced": 20, "detail": 30}
    ref = references(runtime.store.root)[0]
    assert ref["seconds"] == medians(row["tracking"])
    assert ref["peak_mib"] == 5400
    assert cli.main(args) == 1  # no clobber
    assert calls == ["launcher.presets", "launcher.benchmark"]
    (folder / "copy.json").write_text(out.read_text())
    with pytest.raises(ValueError, match="duplicate"):
        list(records(runtime.store.root))
    assert references(runtime.store.root) == []


@pytest.mark.parametrize(
    "invalid", ["nan", "negative", "secret", "html", "profile", "sample", "workers"]
)
def test_benchmark_reports_fail_closed(runtime, invalid):
    from launcher.reports import report, validate

    row = report(runtime.plan({}), "local", SAMPLE.copy())
    if invalid == "nan":
        row["micro"]["detector_ms"] = float("nan")
    elif invalid == "negative":
        row["micro"]["load_ms"] = {"1": -1}
    elif invalid == "workers":
        row["micro"]["frame_workers"] = 1
    elif invalid == "secret":
        row["hardware"]["HF_TOKEN"] = "private"
    elif invalid == "html":
        row["hardware"]["gpu"] = "<img src=x>"
    elif invalid == "profile":
        row["profile"] = "nvidia-80gb"
    else:
        row["tracking"] = {"samples": {}, "torch": "2.10", "loaders": 4}
    with pytest.raises(ValueError):
        validate(row)


def test_pinned_image_pulls_instead_of_building(runtime, monkeypatch):
    calls = []
    monkeypatch.setenv(
        "PARALLAX_IMAGE", "ghcr.io/paradox2102/frc-vision-scorer:2026.1.0.0"
    )
    monkeypatch.setenv("PARALLAX_HOME", str(runtime.store.root / "cache"))

    def run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", run)
    runtime.install({"runtime": "docker"})
    assert calls == [[*installer.COMPOSE, "pull", "parallax"]]
    assert (runtime.store.root / "cache").is_dir()


def test_preset_protocol_matches_published_reports():
    from launcher import presets

    # Changing the workload requires a new report schema and comparison table.
    assert list(config.MODES.items()) == [
        ("speed", 5),
        ("balanced", 10),
        ("detail", 15),
    ]
    assert (presets.SECONDS, presets.REPEATS, presets.CHUNK) == (20, 3, 200)


def test_concurrency_table_rejects_incomplete_or_degraded_results(tmp_path):
    import csv

    from benchmarks.concurrency import render

    csv_path = tmp_path / "replays.csv"
    original = config.ROOT / "benchmarks" / "concurrency.csv"
    with original.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    pristine = rows[0].copy()
    for field, value in (
        ("frames", "0"),
        ("errors", "1"),
        ("retries", "1"),
        ("views", "4"),
    ):
        rows[0] = pristine | {field: value}
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(pristine))
            writer.writeheader()
            writer.writerows(rows)
        with pytest.raises(ValueError, match="Incomplete replay"):
            render(csv_path)


def test_concurrency_uses_equal_weight_per_clip():
    from benchmarks.concurrency import paired

    def sample(clip, seconds, **overrides):
        return {
            "jobs": "1",
            "requested": "1",
            "clip": clip,
            "parallel": "1",
            "analysis_s": str(seconds),
        } | overrides

    # A repeated clip or a reduced camera count must not dominate the controls.
    rows = [sample("A", 9), sample("A", 11), sample("B", 20)]
    rows.extend([sample("A", 50, requested="2"), sample("B", 80, jobs="2")])
    assert paired(rows, "1", "analysis_s") == 30
    with pytest.raises(ValueError, match="Missing paired"):
        paired(rows, "0", "analysis_s")


@pytest.mark.parametrize(
    "host,workers,jobs,analysis",
    [
        ("3090-native", 1, 1, True),
        ("3090-docker", 1, 1, True),
        ("4090-native", 1, 1, True),
        ("5090-native", 1, 1, True),
        ("a40-native", 2, 1, True),
        ("a100-native", 3, 2, True),
        ("gb10-native", 1, 1, False),
        ("mi350-native-fixed", 1, 1, False),
        ("mi350-docker", 1, 1, False),
    ],
)
def test_measured_hosts_resolve_presets_and_concurrency(
    monkeypatch, tmp_path, host, workers, jobs, analysis
):
    from launcher import reports

    # Use the actual CPU and memory quotas, independent of future submissions.
    directory = tmp_path / "benchmarks/results"
    directory.mkdir(parents=True)
    name = f"2026-12-18-{host}.json"
    (directory / name).write_bytes(
        (config.ROOT / "benchmarks/results" / name).read_bytes()
    )
    [(_, row)] = reports.records(tmp_path)
    monkeypatch.setattr(reports, "VERSION", row["version"])
    hw = config.Hardware(**row["hardware"])
    runtime = Runtime(config.Store(tmp_path, tmp_path / "prefs"), hw)
    for mode, fps in config.MODES.items():
        plan = runtime.plan({"runtime": row["runtime"], "mode": mode})
        ref = plan["preset_reference"]
        assert ref["gpu"] == hw.gpu and ref["same_gpu"]
        assert ref["runtime"] == row["runtime"] and ref["profile"] == row["profile"]
        assert ref["seconds"][mode] == reports.medians(row["tracking"])[mode]
        assert plan["env"]["SAM3_TRACK_FPS"] == str(fps)
        assert plan["recommendations"] == {
            "workers": workers,
            "jobs": jobs,
            "parallel_analysis": analysis,
        }


def test_reference_prefers_model_and_never_mixes_runtime_or_release(monkeypatch):
    from launcher import reports

    monkeypatch.setattr(reports, "VERSION", "2026.1.0.0")
    hw = config.Hardware("Linux", "x86_64", "NVIDIA RTX 4090", 24576, 12, 64)
    rows = [
        row for row in reports.references(config.ROOT) if row["date"] == "2026-12-18"
    ]
    native = config.resolve(hw, {}, {})
    ref = reports.preset_reference(rows, native)
    assert ref["same_gpu"] and ref["provider"] == "vast"
    assert ref["seconds"]["balanced"] == 23.8
    docker = config.resolve(hw, {"runtime": "docker"}, {})
    ref = reports.preset_reference(rows, docker)
    assert not ref["same_gpu"] and ref["runtime"] == "docker"
    assert reports.preset_reference(rows, docker | {"profile": "nvidia-32gb"}) is None
    monkeypatch.setattr(reports, "VERSION", "2099.1.0.0")
    assert reports.preset_reference(rows, native) is None


def test_replay_examples_include_cpu_quotas_and_admitted_cameras(tmp_path):
    from launcher.reports import replay_references

    rows = {(r["gpu"], r["cpus"]): r for r in replay_references(config.ROOT)}
    for cpus in (4, 12):
        row = rows["RTX 3090", cpus]
        assert row["tracking"][1:] == [None, None]
        assert row["analysis"][0] > row["analysis"][1]
    l40s = rows["L40S", 14]
    assert l40s["provider"] == "runpod"
    assert rows["RTX PRO 6000", 31]["provider"] == "vast"
    assert l40s["queue"]["limit"] == 3
    assert l40s["queue"]["cameras"] == ["2 / 2", "2 / 2"]
    assert l40s["tracking"][2] is None
    assert [r["workers"] for r in rows["RTX PRO 6000", 31]["minute"]] == [1, 2, 3]
    assert replay_references(tmp_path) == []
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks/concurrency.csv").write_text("gpu,cpus\nA40,8\n")
    assert replay_references(tmp_path) == []


def test_apple_report_without_peak_memory_renders_a_dash(runtime, tmp_path):
    from benchmarks.__main__ import render
    from launcher.reports import medians, peak_mib, report

    mac = Hardware("Darwin", "arm64", "Apple M3 Max", 0, 12, 64)
    plan = Runtime(Store(tmp_path, tmp_path / "prefs"), mac).plan({})
    tracking = {
        "loaders": 4,
        "torch": "2.10.0",
        "samples": {
            mode: [
                {"seconds": start + offset, "peak_mib": None}
                for offset in range(3)
            ]
            for mode, start in (("speed", 10), ("balanced", 20), ("detail", 30))
        },
    }

    row = report(plan, "local", SAMPLE.copy(), tracking=tracking)
    assert peak_mib(row["tracking"]) is None
    assert medians(row["tracking"]) == {"speed": 11, "balanced": 21, "detail": 31}
    line = next(
        line for line in render([("mac.json", row)]).splitlines() if line.startswith("| [Apple M3 Max]")
    )
    assert "| — |" in line and "11.00 s" in line and "21.00 s" in line and "31.00 s" in line

    with pytest.raises(ValueError):
        report(runtime.plan({}), "local", SAMPLE.copy(), tracking=tracking)

    tracking["samples"]["balanced"][1]["peak_mib"] = 6200
    tracking["samples"]["detail"][2]["peak_mib"] = 5400
    assert peak_mib(tracking) == 6200


def test_optional_mask_failure_is_a_warning(capsys):
    def missing():
        raise ValueError("signed-url")

    assert not diagnostics.check("SAM 3", missing, "Check access.", optional=True)
    out = capsys.readouterr().out
    assert "signed-url" not in out
    assert json.loads(out.split(diagnostics.PREFIX)[1])["status"] == "warn"
