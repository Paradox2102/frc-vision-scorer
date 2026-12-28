"""RunPod offline profiling and tune driver tests.

Native sampler and host fingerprint tests live in web/bench/pod_profile_tests.blood,
web/launch/pod_hardware.blood and tests/test_native_pod_hardware.py.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RUNPOD = REPO / "deploy" / "runpod"


def _load(name):
    sys.path.insert(0, str(RUNPOD))
    spec = importlib.util.spec_from_file_location(name, RUNPOD / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


prof = _load("profiling")
cli = _load("runpod_cli")

ROOTS = {"app.py", "field", "students", "sam3", "sam2"}


# ----------------------------------------------------------------- collapsed stacks
def test_parse_frame_and_key():
    assert prof.parse_frame("occluded_by_hub (field/occlusion.py:149)") == \
        ("occluded_by_hub", "field/occlusion.py", 149)
    assert prof.parse_frame("_load_unlocked (<frozen importlib._bootstrap>:935)") == \
        ("_load_unlocked", "<frozen importlib._bootstrap>", 935)
    assert prof.parse_frame("f (x.py)") == ("f", "x.py", None)          # --nolineno
    assert prof.parse_frame("weird") == ("weird", "", None)
    # nested parens in the function name (<locals>, <genexpr>) survive
    k = prof.frame_key("InferenceJob.process_video.<locals>._hub (app.py:12)")
    assert k == "InferenceJob.process_video.<locals>._hub (app.py)"


def test_parse_collapsed_tolerates_junk():
    text = ("a (app.py:1);b (field/x.py:2) 5\n"
            " 4\n"                      # empty stack (real Nov 12 file has one)
            "garbage line without count\n"
            "\n"
            "a (app.py:1);c (torch/nn.py:3) 0\n"
            "a (app.py:1);name with spaces (field/y.py:9) 2\n")
    st = prof.parse_collapsed(text)
    assert st == [(["a (app.py:1)", "b (field/x.py:2)"], 5), ([], 4),
                  (["a (app.py:1)", "name with spaces (field/y.py:9)"], 2)]


def test_is_project_file():
    assert prof.is_project_file("field/occlusion.py", ROOTS)
    assert prof.is_project_file("app.py", ROOTS)
    assert prof.is_project_file("sam3/model/io_utils.py", ROOTS)
    assert not prof.is_project_file("torch/nn/modules/module.py", ROOTS)
    assert not prof.is_project_file("<frozen importlib._bootstrap>", ROOTS)
    assert not prof.is_project_file("threading.py", ROOTS)
    # --full-filenames style paths
    assert prof.is_project_file("/x/.venv/lib/python3.12/site-packages/sam3/a.py", ROOTS)
    assert not prof.is_project_file("/x/.venv/lib/python3.12/site-packages/torch/a.py", ROOTS)
    assert prof.is_project_file("/workspace/frc/web/field/occlusion.py", ROOTS)


def test_project_roots_from_checkout():
    roots = prof.project_roots(REPO)
    assert {"app.py", "field", "students", "sam3", "sam2"} <= roots
    assert "torch" not in roots
    # no checkout: falls back to the known layout
    assert {"app.py", "field"} <= prof.project_roots(Path("/nonexistent"))


SYNTH = textwrap.dedent("""\
    <module> (app.py:10);run (uvicorn/main.py:1);job (app.py:20);hot (field/occ.py:5);pip (field/occ.py:9) 60
    <module> (app.py:10);run (uvicorn/main.py:1);job (app.py:20);hot (field/occ.py:6) 10
    <module> (app.py:10);run (uvicorn/main.py:1);job (app.py:20);sam (sam3/x.py:1);fwd (torch/nn.py:3) 20
    Thread._bootstrap (threading.py:1);worker (field/occ.py:30);rec (field/r.py:1);rec (field/r.py:2) 10
""")


def test_summarise_pyspy_inclusive_self_and_passthrough():
    s = prof.summarise_pyspy(SYNTH, ROOTS)
    assert s["pyspy_samples"] == 100
    assert s["project_share"] == 1.0
    incl = {r["frame"]: r for r in s["gil_top"]}
    # root <module> never ranked; pip/hot inclusive; recursion counted once
    assert "<module> (app.py)" not in incl
    assert incl["hot (field/occ.py)"]["samples"] == 70
    assert incl["pip (field/occ.py)"]["samples"] == 60
    assert incl["sam (sam3/x.py)"]["samples"] == 20
    assert incl["rec (field/r.py)"]["samples"] == 10           # 2 frames, 1 count
    # job -> hot 70/90, -> sam 20/90: not a pass-through, kept
    assert incl["job (app.py)"]["samples"] == 90
    # worker -> rec 100%: pure pass-through, hidden behind its callee
    assert "worker (field/occ.py)" not in incl
    assert s["passthrough_hidden"] >= 1
    assert s["gil_top"][0]["frame"] == "job (app.py)"
    assert incl["hot (field/occ.py)"]["self_share"] == 0.1
    self_ = {r["frame"]: r["samples"] for r in s["self_top"]}
    assert self_ == {"pip (field/occ.py)": 60, "fwd (torch/nn.py)": 20,
                     "hot (field/occ.py)": 10, "rec (field/r.py)": 10}
    assert s["project_self_top"][0] == {"frame": "pip (field/occ.py)", "samples": 60, "share": 0.6}
    assert {"frame": "sam (sam3/x.py)", "samples": 20, "share": 0.2} in s["project_self_top"]


def test_summarise_pyspy_empty():
    s = prof.summarise_pyspy("", ROOTS)
    assert s["pyspy_samples"] == 0 and s["gil_top"] == [] and s["project_share"] == 0.0


NOV12 = cli.main_checkout(REPO) / "data" / "runpod_pull" / "1wjnhb11v7bgle" / "tune" / "pyspy_R1_gil.txt"


@pytest.mark.skipif(not NOV12.exists(), reason="Nov 12 pod pull not present")
def test_nov12_real_profile_finds_occlusion_hotspot():
    s = prof.summarise_pyspy(NOV12.read_text(errors="replace"), prof.project_roots(REPO))
    assert s["pyspy_samples"] == 2809
    top = [r["frame"] for r in s["gil_top"]]
    # below the job driver (process_video) and the tracker loop, the hub
    # occlusion test is the biggest project frame (~1/3 of GIL time) ...
    assert top[:3] == ["InferenceJob.process_video (app.py)",
                       "Sam2FieldTracker.track_selective (field/sam2_tracker.py)",
                       "occluded_by_hub (field/occlusion.py)"]
    occ = s["gil_top"][2]
    assert 0.30 < occ["share"] < 0.36
    # ... and its point-in-polygon loop is where the GIL time is spent
    assert s["self_top"][0]["frame"] == "_point_in_poly (field/occlusion.py)"
    assert s["project_self_top"][0]["frame"] == "_point_in_poly (field/occlusion.py)"
    assert "<module> (app.py)" not in top
    rep = prof.format_profile_report("R1", s)
    assert "occluded_by_hub (field/occlusion.py)" in rep and "INCLUSIVE" in rep


# ----------------------------------------------------------------- GPU samples
CSV_NOUNITS = """timestamp, index, utilization.gpu [%], memory.used [MiB]
2026/11/12 21:30:01.123, 0, 10, 9000
2026/11/12 21:30:02.123, 0, 60, 12000
2026/11/12 21:30:03.123, 0, 80, 15000
2026/11/12 21:30:04.123, 0, [N/A], 15100
"""

CSV_UNITS = """timestamp, index, utilization.gpu [%], memory.used [MiB]
2026/11/12 21:30:01.123, 0, 0 %, 100 MiB
2026/11/12 21:30:01.123, 1, 99 %, 50000 MiB
timestamp, index, utilization.gpu [%], memory.used [MiB]
2026/11/12 21:30:02.123, 0, 100 %, 300 MiB
"""

DMON = """# gpu     sm    mem    enc    dec    jpg    ofa     fb   bar1   ccpm
# Idx      %      %      %      %      %      %     MB     MB     MB
    0     77     30      0      0      0      0  14000      5      0
    0      -      -      -      -      -      -      -      -      -
    0     20      5      0      0      0      0  15000      5      0
"""


def test_parse_gpu_csv_nounits():
    s = prof.parse_gpu_samples(CSV_NOUNITS)
    assert [x["util"] for x in s] == [10, 60, 80, None]
    g = prof.summarise_gpu(s)
    assert g == {"gpu_samples": 4, "gpu_util_mean": 50.0, "gpu_util_p50": 60.0,
                 "gpu_busy_frac": 0.667, "gpu_mem_peak_mib": 15100}


def test_parse_gpu_csv_units_multi_gpu_uses_first():
    s = prof.parse_gpu_samples(CSV_UNITS)
    assert len(s) == 3
    g = prof.summarise_gpu(s)
    assert g["gpu_samples"] == 2 and g["gpu_util_mean"] == 50.0 and g["gpu_mem_peak_mib"] == 300


def test_parse_gpu_dmon():
    s = prof.parse_gpu_samples(DMON)
    assert [(x["util"], x["mem"]) for x in s] == [(77, 14000), (20, 15000)]
    g = prof.summarise_gpu(s)
    assert g["gpu_util_mean"] == 48.5 and g["gpu_busy_frac"] == 0.5 and g["gpu_mem_peak_mib"] == 15000


def test_summarise_gpu_empty():
    assert prof.summarise_gpu([]) == {"gpu_samples": 0}
    assert prof.parse_gpu_samples("10, 2000\nno header\n") == []


# ----------------------------------------------------------------- host fingerprint
def test_format_host_line_error_and_quota():
    assert "failed" in prof.format_host_line({"error": "boom"})
    line = prof.format_host_line({"cpu": {"model": "EPYC", "affinity": 16, "logical": 128,
                                          "cgroup_cpu_quota": 16.0, "mhz_max": 3800.0},
                                  "ram_gb": 1007.6, "cgroup_mem_gb": 180.0,
                                  "gpu": {"name": "RTX PRO 6000", "driver": "570.1"},
                                  "bench": {"py_mops": 14.0, "load_ms_per_frame": 54.0,
                                            "pil_ms_per_frame": 20.0, "load_threads": 16,
                                            "thread_speedup": 9.5}})
    assert "16/128 cpus, quota 16" in line and "cgroup 180.0 GB" in line
    assert "RTX PRO 6000 drv 570.1" in line and "54.0 ms" in line and "16T load 9.5x" in line


# ----------------------------------------------------------------- CLI glue
def test_parse_host_bench_output():
    assert cli.parse_host_bench_output('warn\n{"a": 1}\n') == {"a": 1}
    assert "error" in cli.parse_host_bench_output("Traceback ...\n")
    assert "error" in cli.parse_host_bench_output("")


def test_tune_member_ok():
    assert cli.tune_member_ok("tune/jobs/R1.pyspy.txt")
    assert cli.tune_member_ok("tune/jobs/R1.gpu.csv")
    assert cli.tune_member_ok("tune/host.json")
    assert not cli.tune_member_ok("tune/2026cur_qm8.mp4")
    assert not cli.tune_member_ok("tune/jobs/R1.tmp")
    assert not cli.tune_member_ok("tune/../etc/passwd")
    assert not cli.tune_member_ok("web/replays/x/meta.json")


def test_tune_parser_profile_flags():
    a = cli.build_parser().parse_args(["tune"])
    assert a.no_profile is False and a.profile_report is None
    a = cli.build_parser().parse_args(["tune", "--no-profile", "--profile-report", "R1", "--pod-id", "abc"])
    assert a.no_profile and a.profile_report == "R1" and a.pod_id == "abc"


def test_print_tune_table_gpu_column(capsys):
    res = {"rungs": {
        "R0": {"status": "done", "knobs": {"sam3_track_fps": 5}, "wall_job_s": 300, "wall_final_s": 360,
               "profile": {"gpu_util_mean": 41.6}},
        "R1": {"status": "done", "knobs": {}, "wall_job_s": 300, "wall_final_s": 360},
    }}
    cli.print_tune_table(res, ["R0", "R1"], 8.0, "final")
    out = capsys.readouterr().out.splitlines()
    assert "gpu%" in out[1]
    r0 = next(line for line in out if line.startswith("R0"))
    r1 = next(line for line in out if line.startswith("R1"))
    assert " 42 " in r0 or r0.rstrip().endswith("42")
    assert "  -" in r1


def test_profile_report_from_results_and_pulled_raw(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "TUNE_DIR", tmp_path / "tune_results")
    monkeypatch.setattr(cli, "PULL_ROOT", tmp_path / "pull")
    cli.save_tune({"pod_id": "pod1", "rungs": {
        "R1": {"status": "done", "profile": prof.summarise_pyspy(SYNTH, ROOTS) | {"gpu_util_mean": 33.0,
                                                                                   "gpu_samples": 5}},
        "R2": {"status": "done", "profile": {"pyspy_error": "Permission Denied"}},
        "R3": {"status": "done"},
    }})
    name, p = cli.profile_report("r1", "pod1")
    assert name == "R1" and p["gil_top"][0]["frame"] == "job (app.py)"
    # rung row without gil_top: re-summarised from the pulled raw file
    raw = tmp_path / "pull" / "pod1" / "tune" / "jobs"
    raw.mkdir(parents=True)
    (raw / "R3.pyspy.txt").write_text(SYNTH)
    _, p3 = cli.profile_report("R3", "pod1")
    assert p3["pyspy_samples"] == 100
    _, p2 = cli.profile_report("R2", "pod1")
    assert "gil_top" not in p2 and "Permission" in prof.format_profile_report("R2", p2)
    with pytest.raises(SystemExit):
        cli.profile_report("R9", "pod1")
    # a local file path (+ its sibling .gpu.csv)
    f = tmp_path / "X.pyspy.txt"
    f.write_text(SYNTH)
    (tmp_path / "X.gpu.csv").write_text(CSV_NOUNITS)
    name, pf = cli.profile_report(str(f), None)
    assert name == "X.pyspy.txt" and pf["pyspy_samples"] == 100 and pf["gpu_util_mean"] == 50.0
    # through the CLI entry point: offline, no pod state needed
    monkeypatch.setattr(cli, "load_state", lambda: {})
    assert cli.main(["tune", "--profile-report", str(f)]) == 0
    assert "INCLUSIVE" in capsys.readouterr().out


def test_run_rung_remote_passes_no_profile(monkeypatch):
    sent = []
    done = json.dumps({"status": "done", "job_id": "j", "t_submit": time.time(), "profile": {"gpu_util_mean": 1}})
    calls = {"cat": 0}

    def fake_out(st, remote, timeout=120, check=True):
        sent.append(remote)
        if remote.startswith("cat "):
            calls["cat"] += 1
            return "" if calls["cat"] == 1 else done
        return "started"
    monkeypatch.setattr(cli, "ssh_out", fake_out)
    monkeypatch.setattr(cli, "remote_job_active", lambda st: None)
    rung = cli.profiles.Rung("R1", {"corner_track_stride": 2}, {}, "x")
    st = {"pod_id": "p"}
    state = cli.run_rung_remote(st, rung, "/workspace/tune/v.mp4", poll_s=0, profile=False)
    assert state["status"] == "done" and state["profile"] == {"gpu_util_mean": 1}
    launch = next(c for c in sent if "./parallax pod-job" in c)
    assert "--no-profile" in launch and "--label R1" in launch
    sent.clear()
    calls["cat"] = 0
    cli.run_rung_remote(st, rung, "/workspace/tune/v.mp4", poll_s=0)
    launch = next(c for c in sent if "./parallax pod-job" in c)
    assert "--no-profile" not in launch


def test_pod_job_has_profile_flags():
    from deploy.runpod.native_eval import launcher

    r = subprocess.run(
        [launcher(), "pod-job", "--help"], capture_output=True, text=True, timeout=10,
    )
    assert r.returncode == 0 and "--no-profile" in r.stdout and "--pyspy-rate" in r.stdout


def test_requirements_pin_pyspy():
    req = (RUNPOD / "requirements-runpod.txt").read_text()
    assert any(line.startswith("py-spy==") for line in req.splitlines())
