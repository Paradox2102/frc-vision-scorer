"""Offline checks for native frame extraction and match-wide tag calibration."""

import json
import math
import os
import subprocess
from importlib.util import find_spec
from pathlib import Path

import pytest

from tests.test_native_host import HOST


def command(root, *args):
    env = {"PATH": os.defpath, "HOME": str(root)}
    for key in ("LD_LIBRARY_PATH", "PARALLAX_APRILTAG_LIBRARY"):
        if key in os.environ:
            env[key] = os.environ[key]
    # Resolve the same native library as the launcher when running tests in
    # the model environment. The binary does not start an interpreter.
    module = find_spec("pupil_apriltags")
    if module and module.origin:
        lib = Path(module.origin).parent / "lib64"
        if (lib / "libapriltag.so.3").is_file():
            env["LD_LIBRARY_PATH"] = str(lib)
    return subprocess.run(
        [HOST, *args], cwd=root, env=env, text=True, capture_output=True, timeout=20
    )


def test_extract_frame(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    frames = [np.full((48, 64, 3), color, np.uint8) for color in (40, 175)]
    filename = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(filename), cv2.VideoWriter_fourcc(*"FFV1"), 2, (64, 48))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()
    args = ["extract-frame", "--video", filename, "--out", "sample.png"]
    for idx in range(2):
        result = command(tmp_path, *args, *([f"--frame={idx}"] if idx else []))
        assert result.returncode == 0, result.stderr
        assert f"(64x48)  frame {idx}" in result.stdout
        np.testing.assert_array_equal(cv2.imread(str(tmp_path / "sample.png")), frames[idx])
    before = (tmp_path / "sample.png").read_bytes()
    assert command(tmp_path, *args, "--frame", "4").returncode == 1
    assert command(tmp_path, *args, "--frame", "-1").returncode == 2
    assert (tmp_path / "sample.png").read_bytes() == before
    assert not (tmp_path / "frc_scorer.db").exists()


def synthetic_match(root, isolated):
    """Noncoplanar front-facing tags in a known 1280-by-720 pinhole view."""
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    tags = []
    image = np.full((760, 1328, 3), 255, np.uint8)
    for v in (135, 290, 550):
        for u, size in zip((170, 460, 820, 1110), (64, 52, 48, 46)):
            number = len(tags) + 1
            depth = 0.1651 * 1400 / size
            position = {
                "x": 8 + (u - 640) * depth / 1400,
                "y": depth - 3,
                "z": 1.4 - (v - 360) * depth / 1400,
            }
            normal = {"W": math.sqrt(0.5), "X": 0, "Y": 0, "Z": -math.sqrt(0.5)}
            pose = {"translation": position, "rotation": {"quaternion": normal}}
            tags.append({"ID": number, "pose": pose})
            marker = cv2.aruco.generateImageMarker(family, number, size)
            x, y = 24 + u - size // 2, 20 + v - size // 2
            image[y : y + size, x : x + size] = marker[::-1, ::-1, None]

    data = root / "data/field"
    data.mkdir(parents=True)
    field = {"field": {"length": 16.0, "width": 8.0}, "tags": tags}
    (data / "2026-rebuilt-welded.json").write_text(json.dumps(field))
    layout = {"cameras": {"main": {"crop": [24, 20, 1280, 720]}}}
    (data / "composite_layout.json").write_text(json.dumps(layout))
    out = root / "web/uploads"
    out.mkdir(parents=True)
    previous = {
        "image_size": [1280, 720],
        "field_season": "2026-rebuilt-welded",
        "mode": "homography",
        "H": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "masks": [[10, 20, 40, 80]],
        "robot_track_top_crop": 0.125,
    }
    (out / "calibration_2026sim_main.json").write_text(json.dumps(previous))
    writer = cv2.VideoWriter(
        str(root / "match.avi"), cv2.VideoWriter_fourcc(*"FFV1"), 2, (1328, 760)
    )
    assert writer.isOpened()
    if isolated:
        # The solve sees tags on frame 1 only. The 12 validation probes miss it.
        for i in range(22):
            writer.write(image if i == 1 else np.full_like(image, 255))
    else:
        for i in range(12):
            writer.write(np.roll(image, 15, axis=1) if i == 0 else image)
    writer.release()
    return out


def run_calibration(root, *options):
    result = command(
        root, "calibrate-from-match", "--event", "2026sim", "--video", "match.avi",
        "--match-key", "2026sim_qm8", *options,
    )
    if "AprilTag library is unavailable" in result.stderr:
        pytest.skip("libapriltag.so.3 unavailable")
    return result


def test_match_calibration_saves_only_on_request(tmp_path):
    out = synthetic_match(tmp_path, False)
    args = ["--window", "0", "6", "--mad-px", "5"]
    dry = run_calibration(tmp_path, *args)
    assert dry.returncode == 0, (dry.stdout, dry.stderr)
    assert "dry-run" in dry.stdout and "RESULT: PASS" in dry.stdout
    assert "5/6" in dry.stdout and "solved from 12 tags" in dry.stdout
    assert not list(out.glob("*__*.json"))
    saved = run_calibration(tmp_path, *args, "--save")
    assert saved.returncode == 0, (saved.stdout, saved.stderr)
    (version,) = out.glob("calibration_2026sim_main__*.json")
    record = json.loads(version.read_text())
    assert record["start_match"] == "2026sim_qm8"
    assert record["calibration"]["masks"] == [[10, 20, 40, 80]]
    assert record["calibration"]["robot_track_top_crop"] == 0.125
    source = record["source"]
    assert source["method"] == "aggregate_from_match"
    assert source["window"] == [0, 6] and source["stride_sec"] == 1
    assert source["crop"] == [24, 20, 1280, 720]
    assert len(source["auto_tags"]) == 12
    assert not (tmp_path / "frc_scorer.db").exists()


def test_match_calibration_refuses_unvalidated_save(tmp_path):
    out = synthetic_match(tmp_path, True)
    result = run_calibration(
        tmp_path, "--window", "0.5", "0.5", "--stride-sec", "0.5", "--save"
    )
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert "RESULT: FAIL" in result.stdout and "refusing to save" in result.stderr
    assert not list(out.glob("*__*.json"))
