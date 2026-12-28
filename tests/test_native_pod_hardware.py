"""CPU-only pod fingerprint and model-loader microbenchmarks."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tests.test_native_launcher import BIN, ROOT


def _sample(tmp_path, *args, expected=0, synthetic=False):
    # A private working directory and explicit interpreter keep the probe out
    # of real model caches, cloud accounts and any developer installation.
    web = tmp_path / "web"
    web.mkdir()
    (web / "__init__.py").touch()
    shutil.copyfile(ROOT / "web/model_bench.py", web / "model_bench.py")
    smi = tmp_path / "nvidia-smi"
    smi.write_text(
        "#!/bin/sh\n"
        "echo queried > query.marker\n"
        "printf 'Test GPU, 999.01, 24000\\nTest GPU, 999.01, 24000\\n'\n"
    )
    smi.chmod(0o700)
    env = {
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "PATH": os.pathsep.join((str(tmp_path), "/usr/bin", "/bin")),
        "PARALLAX_MODEL_PYTHON": sys.executable,
        "CUDA_VISIBLE_DEVICES": "",
    }
    if synthetic:
        # Fixed timings make the native aggregation assertions independent
        # of scheduling noise. No model libraries are imported by this test.
        fake = tmp_path / "timings"
        fake.write_text(
            "#!/bin/sh\n"
            "printf '%s\\n' \"$@\" > request.txt\n"
            "cat <<'EOF'\n"
            '{"python":"3.12","pil":"11.0","iterations":800000,"loop_s":0.05,'
            '"jpeg_bytes":200000,"pil_s":0.1,"pil_n":10,"load_op":"torchvision",'
            '"single_s":0.2,"single_n":10,"parallel_s":0.1,"parallel_n":20}\n'
            "EOF\n"
        )
        fake.chmod(0o700)
        env["PARALLAX_MODEL_PYTHON"] = str(fake)
    run = subprocess.run(
        [BIN, "pod-hardware", *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == expected, (run.stdout, run.stderr)
    assert len(run.stdout.splitlines()) == 1
    return json.loads(run.stdout)


def test_native_cpu_and_loader(tmp_path):
    sample = _sample(tmp_path, "--seconds", "0.6", "--no-gpu", "--threads", "2")
    assert sample["gpu"] == {"skipped": True}
    assert not (tmp_path / "query.marker").exists()
    cpu = sample["cpu"]
    assert cpu["model"] and 1 <= cpu["affinity"] <= cpu["logical"]
    assert "cgroup_cpu_quota" in cpu and cpu["cgroup"] in ("v1", "v2", "none")
    if Path("/proc/meminfo").exists():
        assert sample["ram_gb"] > 0
    assert sample["python"] and sample["elapsed_s"] > 0
    bench = sample["bench"]
    assert bench["py_mops"] > 0
    if sample["pil"] is None:
        assert "load_op" not in bench
        return
    assert bench["jpeg_bytes"] > 10_000
    assert bench["pil_ms_per_frame"] > 0 and bench["load_ms_per_frame"] > 0
    assert bench["load_op"] in ("torchvision", "numpy", "pil")
    assert bench["load_frames_1t"] >= 5 and bench["load_frames_nt"] >= 16
    assert bench["load_threads"] == 2 and bench["thread_speedup"] > 0


def test_loader_jpeg_is_deterministic():
    pytest.importorskip("PIL")
    from web.model_bench import _loader_jpeg

    first = _loader_jpeg()
    assert first == _loader_jpeg() and first.startswith(b"\xff\xd8") and len(first) > 10_000


def test_gpu_query_and_native_aggregation(tmp_path):
    sample = _sample(tmp_path, "--seconds=4", "--threads=3", synthetic=True)
    assert (tmp_path / "query.marker").read_text().strip() == "queried"
    assert sample["gpu"] == {"name": "Test GPU", "driver": "999.01", "vram_mib": 24000, "count": 2}
    request = (tmp_path / "request.txt").read_text().splitlines()
    assert request[:4] == ["-B", "-m", "web.model_bench", "--host-loader"]
    assert list(map(float, request[-4:])) == pytest.approx([1.0, 0.6, 1.2, 3])
    bench = sample["bench"]
    assert bench["py_mops"] == 16
    assert bench["load_ms_per_frame"] == 20
    assert bench["load_ms_per_frame_nt"] == 5
    assert bench["load_threads"] == 3
    assert bench["thread_speedup"] == 4


@pytest.mark.parametrize("args", [["--seconds", "nan"], ["--threads", "0"], ["--threads"], ["--bad"]])
def test_hardware_flag_errors_are_json(tmp_path, args):
    assert _sample(tmp_path, *args, expected=1, synthetic=True)["error"]
    assert not (tmp_path / "query.marker").exists()
    assert not (tmp_path / "request.txt").exists()
