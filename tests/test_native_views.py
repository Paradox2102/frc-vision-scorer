import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def make_bench_views(tmp_path, root):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/field").symlink_to(root / "data/field", target_is_directory=True)
    (tmp_path / "data/teacher/models").mkdir(parents=True)
    (tmp_path / "data/teacher/models/s4_embedder.pt").touch()
    folder = tmp_path / "web/uploads"
    folder.mkdir(parents=True)
    cameras = {
        "main": {"crop": [0, 0, 640, 320], "masks": []},
        "corner_left": {"crop": [0, 320, 640, 320], "masks": []},
    }
    (folder / "composite_layout_2026sim.json").write_text(
        json.dumps(
            {"status": "confirmed", "frame_size": [640, 640], "cameras": cameras}
        )
    )
    calibration = {
        "image_size": [640, 320],
        "mode": "homography",
        "rms_error": 0.2,
        "H": [[0.025, 0, 0], [0, 0.025, 0], [0, 0, 1]],
    }
    for name in cameras:
        (folder / f"calibration_2026sim_{name}.json").write_text(
            json.dumps(calibration)
        )
    weights = tmp_path / "runs/train/det_v5_yolo26l_1280/weights"
    weights.mkdir(parents=True)
    (weights / "best.pt").touch()
    (tmp_path / "web/model_worker.py").write_text("""
import json,os,sys,time
source=sys.stdin.buffer
while line:=source.readline():
    q=json.loads(line)
    op=q['op']
    w,h=q['width'],q['height']
    assert len(source.read(w*h*3))==w*h*3
    with open('calls.jsonl','a') as log:
        print(json.dumps([os.getpid(),op,time.monotonic(),os.getenv("OMP_NUM_THREADS")]),file=log)
    if op=='detect':
        time.sleep(.01)
        s=w/640
        result={'names':{'0':'robot','1':'blue_bumper','2':'red_bumper'},
                'boxes':[[80*s,80*s,160*s,160*s,.94,0],
                         [80*s,130*s,160*s,160*s,.95,1]]}
    elif op=='model_device':
        result={'device':'cuda'}
    elif op=='sam_load':
        result={'free_bytes':64*2**30,'sam_device':'cuda'}
    elif op=='embed_spec':
        result={'width':32}
    elif op=='embed':
        result={'vectors':[[1.,0.]]*(h//w)}
    elif op=='vlm':
        reply={'text':json.dumps({'team':'3128','color':'blue','surface':'bumper'}),
               'tokens':['3128'],'probs':[0.96]}
        result={'generations':[reply for _ in q['options']['prompts']]}
    else:
        raise ValueError(op)
    print(json.dumps(result),flush=True)
""")
    clip = tmp_path / "fixture.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:size=640x640:rate=6:duration=2",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
    )
    return clip


@pytest.mark.parametrize("backend", ["sam3", "detector"])
def test_compare_camera_workers(tmp_path, backend):
    root = Path(__file__).resolve().parents[1]
    clip = make_bench_views(tmp_path, root)
    server = os.getenv("PARALLAX_TEST_HOST", root / ".parallax-dev/blood/parallax")

    def run(mode, output, *args):
        return subprocess.run(
            [
                server,
                "bench-views",
                mode,
                "--backend",
                backend,
                "--video",
                clip,
                "--match-key",
                "2026sim_qm8",
                "--fps",
                "6",
                "--auto",
                "--out",
                output,
                *args,
            ],
            env={
                "PATH": os.environ["PATH"],
                "HOME": str(tmp_path),
                "FRC_HOST": "127.0.0.1",
                "FRC_PORT": "0",
                "PARALLAX_MODEL_PYTHON": sys.executable,
                "HF_HUB_OFFLINE": "1",
            },
            cwd=tmp_path,
            timeout=30,
            capture_output=True,
            text=True,
        )

    serial = tmp_path / "serial.json"
    actual = tmp_path / "procs.json"
    calls = tmp_path / "calls.jsonl"
    baseline = run("serial", serial)
    assert baseline.returncode == 0, baseline.stderr
    doc = json.loads(serial.read_text())
    assert doc["tracking_backend"] == backend
    assert set(doc["views"]) == {"main", "corner_left"}
    assert all(v["frames"] and v["boxes"] for v in doc["views"].values())

    def workers():
        return {
            row[0]
            for row in map(json.loads, calls.read_text().splitlines())
            if row[1] == "detect"
        }

    assert len(workers()) == 1
    assert ("sam_load" in calls.read_text()) is (backend == "sam3")
    calls.unlink()
    compared = run("procs", actual, "--compare", serial)
    if "Process mode fell back to serial" in compared.stderr:
        # Smaller CI machines have too few CPUs or insufficient memory.
        assert compared.returncode != 0 and not actual.exists()
        compared = run("serial", actual, "--compare", serial)
    else:
        assert len(workers()) >= 2
    assert compared.returncode == 0, compared.stderr
    assert json.loads(actual.read_text())["views"] == doc["views"]
    if backend == "detector":
        assert "sam_" not in calls.read_text()
        assert "detector_tracking" in doc["timings"]
        assert all(view["masks"] == 0 for view in doc["views"].values())
        assert all(stat["sam_frames"] == 0 for stat in doc["stats"].values())
    other = tmp_path / "other.json"
    other.write_text(json.dumps({**doc, "tracking_backend": "detector" if backend == "sam3" else "sam3"}))
    rejected = run("serial", actual, "--compare", other)
    assert rejected.returncode != 0 and "matching backend" in rejected.stderr
    assert run("serial", serial, "--compare", serial).returncode != 0
    doc["views"]["main"]["digest"] = "changed"
    serial.write_text(json.dumps(doc))
    changed = run("serial", actual, "--compare", serial)
    assert changed.returncode != 0 and "differs" in changed.stderr
    assert not (tmp_path / "frc_scorer.db").exists()
