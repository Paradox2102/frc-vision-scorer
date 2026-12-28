"""Model diagnostics exercise the launcher with local CPU fixtures."""

import json
import sys

import pytest

from tests.test_native_launcher import machine, run  # noqa: F401


@pytest.mark.parametrize(
    ("tracker", "detector_fails", "returncode"),
    [("detector", False, 0), ("sam3", False, 1), ("sam2", True, 1)],
)
def test_native_detector_doctor(tmp_path, machine, tracker, detector_fails, returncode):
    package = tmp_path / "web/launch"
    package.mkdir(parents=True)
    (package / "model_probe.py").write_text("""
import json, sys
if sys.argv[1] == "inspect":
    print(json.dumps({"backend":"CUDA","device":"fixture","packages":{}}))
elif sys.argv[1] == "test":
    print(json.dumps({"arithmetic":16,"kept":[0]}))
else:
    raise AssertionError(sys.argv)
""")
    (tmp_path / "web/model_worker.py").write_text("""
import json, os, sys
source = sys.stdin.buffer
while line := source.readline():
    q = json.loads(line)
    op = q["op"]
    w, h = q["width"], q["height"]
    assert len(source.read(w*h*3)) == w*h*3
    with open("calls", "a") as f:
        print(op, os.getpid(), file=f)
    if op == "detect":
        if "det_v5" in q["weights"]:
            assert q["options"]["imgsz"] == 320
            result = {"error":"detector failed"} if os.path.exists("fail") else {"names":{"0":"robot"}}
        else:
            result = {"names":{"0":"blue_bumper"}}
    elif op == "sam_load":
        result = {"error":"no SAM checkpoint"}
    elif op == "digit_spec":
        rule = {"mode":"default","t_p":0.25,"t_m":0.1}
        result = {"spec":{"rules":{"plain":rule},"use_colour":False,"trim":0.0,"lam":0.0}}
    elif op == "digit_scores":
        result = {"logp":[[-0.1,-3.0]],"bias":[0.0,0.0]}
    else:
        raise AssertionError(op)
    print(json.dumps(result), flush=True)
""")
    if detector_fails:
        (tmp_path / "fail").touch()
    # An ad-hoc hub override must not replace the required main checkpoint.
    machine.update(PARALLAX_MODEL_PYTHON=sys.executable, TRACKING_BACKEND=tracker, FRC_HUB_MODEL="absent.pt")
    result = run(
        tmp_path, machine, "__doctor", "CUDA", "x86_64", "native", "models", "hosted",
        code=returncode,
    )
    checks = [json.loads(line.removeprefix("PARALLAX_RESULT ")) for line in result.splitlines()]
    statuses = {row["name"]: row["status"] for row in checks}
    assert statuses["Detector"] == ("fail" if detector_fails else "pass")
    assert statuses["SAM 3"] == ("fail" if tracker == "sam3" else "warn")
    assert statuses["PARSeq"] == "pass"
    calls = [line.split() for line in (tmp_path / "calls").read_text().splitlines()]
    assert [op for op, _ in calls] == ["detect", "sam_load", "detect", "digit_spec", "digit_scores"]
    assert len({pid for _, pid in calls}) == 3
