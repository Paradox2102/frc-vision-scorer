"""Black-box coverage of calibration endpoints on the isolated native host."""

import json
import shutil
import subprocess
import time

import pytest

from tests.test_native_host import ROOT, native_server  # noqa: F401


@pytest.fixture
def calibration(native_server):
    client, db = native_server
    (db.parent / "data").mkdir()
    (db.parent / "data/field").symlink_to(ROOT / "data/field", target_is_directory=True)
    uploads = db.parent / "web/uploads"
    uploads.mkdir(exist_ok=True)
    return client, uploads


API = "/api/calibration"
EVENT = "2026abc"


def test_native_calibration_versions_masks_and_epoch(calibration):
    client, uploads = calibration
    query = {"event": EVENT}
    initial = client.get(API, params=query)
    assert initial.json() == {
        "has_calibration": False,
        "masks": [],
        "rms_error": None,
        "robot_track_top_crop": 0,
    }
    saved = client.post(f"{API}/masks", json={**query, "masks": [[10, 5, 30, 12]]})
    assert saved.json() == {"status": "ok", "masks": [[10, 5, 30, 12]]}
    crop = client.post(f"{API}/robot-track-top-crop", json={**query, "robot_track_top_crop": 0.9})
    assert crop.json() == {"status": "ok", "robot_track_top_crop": 0.5}
    assert client.get(API, params=query).json()["masks"] == [[10, 5, 30, 12]]
    first = client.get(f"{API}/epoch", params=query).json()["version"]
    assert first["source"]["crop"] == [0, 0, 1920, 723]
    assert first["mode"] == "pinhole"
    points = [{"x": x, "y": y, "u": x * 100 + 20, "v": 500 - y * 100}
              for x, y in [(0, 0), (4, 0), (4, 3), (0, 3)]]
    solved = client.post(f"{API}/solve-homography", json={
        **query, "points": points, "start_match": f"{EVENT}_qm8", "label": "after the move",
    })
    assert solved.status_code == 200, solved.text
    assert solved.json()["rms_error"] < 1e-6
    assert solved.json()["n_points"] == 4
    assert solved.json()["overlay"] is None
    versions = client.get(f"{API}/versions", params=query).json()["versions"]
    assert len(versions) == 2
    for number, expected in [(7, "pinhole"), (8, "homography"), (11, "homography")]:
        row = client.get(f"{API}/epoch", params={**query, "match": f"{EVENT}_qm{number}"})
        assert row.json()["version"]["mode"] == expected
    current = client.get(f"{API}/epoch", params={**query, "match": f"{EVENT}_qm9"}).json()["version"]
    file = uploads / f"calibration_{EVENT}_main__{current['version_id']}.json"
    cal = json.loads(file.read_text())["calibration"]
    assert cal["robot_track_top_crop"] == 0.5
    assert cal["masks"] == [[10, 5, 30, 12]]
    assert client.post(f"{API}/solve-homography", json={**query, "points": points[:2]}).status_code == 400


def test_native_calibration_tag_map(calibration):
    client, _ = calibration
    for year, tags in [(2023, 8), (2024, 16), (2025, 22), (2026, 32)]:
        response = client.get(f"{API}/tag-map", params={"event": f"{year}abc"})
        assert response.status_code == 200, response.text
        data = response.json()
        assert len(data["tags"]) == tags
        assert data["field"]["length"] > data["field"]["width"]
        assert data["season_info"]["year"] == year
        assert isinstance(data["wireframe_legend"], list)
        if year == 2026:
            assert data["marker_groups"][0] == ["2", "3", "4", "5", "8", "9", "10", "11"]
    assert client.get(f"{API}/tag-map", params={"season": "../private"}).status_code == 404
    assert client.get(f"{API}/landmarks").json()["landmarks"]


def test_native_staged_fix_does_not_modify_epoch_until_approval(calibration):
    client, uploads = calibration
    query = {"event": EVENT, "camera": "corner_left"}
    key = f"{EVENT}_qm11"
    client.post(f"{API}/masks", json={**query, "masks": [[1, 2, 3, 4]]}).raise_for_status()
    original = client.get(f"{API}/versions", params=query).json()["versions"][0]["version_id"]
    pending = uploads / f"calibration_autofix_{EVENT}_corner_left.json"
    drift = uploads / f"calibration_drift_{EVENT}.json"
    drift.write_text(json.dumps({"corner_left": {key: {"epoch": original, "error_m": 1.2}}}))
    candidate = {
        "summary": {"n_tags": 9}, "base_epoch": original, "created_at": "2026-05-01T00:00:00",
        "calibration": {"image_size": [960, 377], "mode": "homography", "rms_error": 0.3,
                        "H": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
    }
    pending.write_text(json.dumps({key: candidate}))
    result = client.get(f"{API}/autofix", params={**query, "match": key}).json()
    assert result["autofix"]["base_epoch"] == original
    record = client.get(f"{API}/drift", params=query).json()["drift"]["corner_left"][key]
    assert record["autofix_pending"] and not record["recalibrated"]
    rejected = client.post(f"{API}/autofix/reject", json={**query, "match_key": key})
    assert rejected.json()["redirect"] == f"/calibrate?match={key}&camera=corner_left"
    assert not json.loads(pending.read_text())
    assert len(client.get(f"{API}/versions", params=query).json()["versions"]) == 1
    pending.write_text(json.dumps({key: candidate}))
    approved = client.post(f"{API}/autofix/approve", json={**query, "match_key": key})
    assert approved.status_code == 200, approved.text
    assert approved.json()["version_id"] != original
    assert key not in json.loads(drift.read_text())["corner_left"]
    assert not json.loads(pending.read_text())


def test_auto_calibration_worker_and_recovery(calibration):
    client, uploads = calibration
    query = {"event": EVENT, "camera": "main"}
    result = client.post(f"{API}/auto/run", json=query)
    assert result.status_code == 200, result.text
    assert result.json()["cameras"] == ["main"]
    for _ in range(200):
        state = client.get(f"{API}/auto/status", params=query).json()
        if not state["running"]:
            break
        time.sleep(0.05)
    assert not state["running"]
    assert state["cameras"]["main"]["status"] == "failed"
    assert "footage" in state["cameras"]["main"]["reason"]
    assert not list(uploads.glob("calibration_run_*"))
    rec = uploads / f"calibration_auto_{EVENT}_main.json"
    rec.write_text('{"status":"running"}')
    assert client.get(f"{API}/auto/status", params=query).json()["cameras"]["main"]["status"] == "failed"
    assert json.loads(rec.read_text())["status"] == "failed"


def test_review_candidate_per_match_and_stale_crop(calibration):
    client, uploads = calibration
    query = {"event": EVENT, "camera": "main"}
    key = f"{EVENT}_qm15"
    path = uploads / f"calibration_auto_{EVENT}_main.json"
    candidate = {
        "status": "ready", "match_key": key, "method": "full", "crop": [5, 0, 1920, 723],
        "preview": f"{path.stem}.jpg",
        "calibration": {"image_size": [1920, 723], "mode": "homography", "rms_error": 0.3,
                        "H": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
    }
    path.write_text(json.dumps(candidate))
    path.with_suffix(".jpg").write_bytes(b"image")
    preview = client.get(f"{API}/auto/preview", params=query)
    assert preview.headers["Cache-Control"] == "no-store"
    assert preview.content == b"image"
    assert client.post(f"{API}/auto/confirm", json=query).status_code == 409
    candidate["crop"][0] = 4
    path.write_text(json.dumps(candidate))
    result = client.post(f"{API}/auto/confirm", json=query).json()
    version = result["version_id"]
    assert result["start_match"] is None
    assert result["record"]["status"] == "confirmed"
    assert "calibration" not in result["record"]
    assert client.post(f"{API}/auto/dismiss", json=query).json()["record"]["status"] == "failed"
    assert client.post(f"{API}/auto/accept", json=query).status_code == 400
    candidate.update(epoch=version, status="failed")
    path.write_text(json.dumps(candidate))
    accepted = client.post(f"{API}/auto/accept", json=query)
    assert accepted.json()["record"]["operator_confirmed"]["epoch"] == version

    per_match = uploads / f"calibration_permatch_{EVENT}_main.json"
    per_match.write_text(json.dumps({key: {"version_id": version, "status": "adopted"}}))
    for decision, status, count in [("reject", "rejected", 0), ("reject", "rejected", 0), ("restore", "adopted", 1)]:
        updated = client.post(f"{API}/per-match/{decision}", json={**query, "match_key": key})
        assert updated.json()["entry"]["status"] == status
        assert len(client.get(f"{API}/versions", params=query).json()["versions"]) == count


def test_manual_fit_holdouts_borrow_and_joint_lens(calibration):
    client, uploads = calibration
    base = {"event": EVENT, "camera": "corner_left", "image_size": [960, 540]}
    tags = client.get(f"{API}/tag-map", params={"event": EVENT}).json()["tags"]

    def clicks(cx):
        # Synthetic projection for a 120-degree x rotation. Focal length is 864 px.
        result = []
        c = 3**0.5 / 2
        for key, tag in tags.items():
            x, y, z = tag["x"] - cx, tag["y"] + 4, tag["z"] - 6
            depth = c*y - 0.5*z
            a, b = x / depth, (-0.5*y - c*z) / depth
            gain = 864 * (1 - 0.12 * (a*a + b*b))
            result.append({"id": int(key), "u": 480 + a*gain, "v": 270 + b*gain})
        return result

    payload = {**base, "manual_tags": clicks(8), "holdout_ids": [2], "k1": -0.12}
    path = f"{API}/solve-tags"
    assert client.post(path, json={**payload, "k1": 2.2}).status_code == 400
    dry = client.post(path, json={**payload, "dry_run": True, "allow_implausible": True})
    assert dry.status_code == 200, dry.text
    assert dry.json()["k1_manual"]
    assert dry.json()["n_points"] == len(tags)
    assert dry.json()["holdout_error_m"] < 0.001
    assert not dry.json()["saved"]
    assert not list(uploads.glob("calibration_*__*.json"))
    saved = client.post(path, json={**payload, "allow_implausible": True}).json()
    assert saved["saved"] and saved["model"] == "pp_k1_manual"
    assert saved["f_px"] == pytest.approx(864, abs=0.01)
    params = {"event": EVENT, "camera": "corner_right"}
    options = client.get(f"{API}/lens-options", params=params).json()
    assert options["default"] == "joint:corner_left"
    assert [o["kind"] for o in options["options"]] == ["own", "joint", "borrow"]
    partner = {**base, **params, "manual_tags": clicks(9), "allow_implausible": True}
    assert client.post(path, json={**partner, "lens_from": "main"}).status_code == 400
    borrowed = client.post(path, json={**partner, "lens_from": "corner_left", "dry_run": True})
    assert borrowed.status_code == 200, borrowed.text
    assert borrowed.json()["lens_from"]["camera"] == "corner_left"
    assert borrowed.json()["rms_error"] < 0.001
    joint = client.post(path, json={**partner, "joint_with": "corner_left"})
    assert joint.status_code == 200, joint.text
    assert joint.json()["model"] == "joint"
    assert joint.json()["joint"]["n_points"] == 2 * len(tags) - 1
    assert joint.json()["joint"]["partner_version_id"]
    assert joint.json()["joint"]["rms_px"] == 0.0
    ids = []
    for name in ("corner_left", "corner_right"):
        version = client.get(f"{API}/epoch", params={"event": EVENT, "camera": name, "match": f"{EVENT}_qm2"}).json()["version"]
        assert version["source"]["lens_kind"] == "joint"
        ids.append(version["source"]["joint_id"])
    assert ids[0] == ids[1]


def test_layout_edits_keep_crop_provenance_and_invalidate_stale_candidates(calibration):
    client, uploads = calibration
    params = {"event": EVENT}
    root = f"{API}/layout"
    initial = client.get(root, params=params).json()
    assert initial["record"] is None
    assert initial["effective"]["cameras"]["main"]["crop"] == [0, 0, 1920, 723]
    assert client.get(f"{root}/frame", params=params).status_code == 404
    assert client.get(f"{root}/preview", params=params).status_code == 404
    assert client.post(root, json={**params, "cameras": {}}).status_code == 400
    assert client.post(root, json={**params, "cameras": {"main": {"crop": [0, 0, 0, 9]}}}).status_code == 400
    client.post(f"{API}/masks", json={**params, "masks": [[1, 2, 3, 4]]}).raise_for_status()
    body = {**params, "cameras": {"main": {"crop": [9, 0, 1911, 720], "masks": [[10, 10, 20, 30]]}}}
    blocked = client.post(root, json=body)
    assert blocked.status_code == 409, blocked.text
    assert blocked.json()["conflicts"] == ["main x 0 vs new 9"]
    rec = uploads / f"calibration_auto_{EVENT}_main.json"
    rec.write_text('{"status":"ready"}')
    frame = uploads / f"composite_layout_{EVENT}_frame.jpg"
    frame.write_bytes(b"P6\n200 100\n255\n" + bytes(200 * 100 * 3))
    updated = client.post(root, json={**body, "force": True}).json()
    assert updated["record"]["source"] == "manual"
    assert updated["record"]["status"] == "confirmed"
    assert "diag" not in updated["record"]
    assert updated["effective"]["cameras"] == body["cameras"]
    assert updated["has_preview"]
    assert json.loads(rec.read_text())["status"] == "failed"
    assert client.get(f"{root}/preview", params=params).content.startswith(b"\xff\xd8")
    saved = client.get(f"{root}/frame", params={**params, "saved": True})
    assert saved.content == frame.read_bytes()
    assert saved.headers["X-Frame-Source"] == "saved"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required for the video fixture")
def test_layout_redetection_respects_confirmation_and_preserves_the_median_frame(calibration):
    client, uploads = calibration
    layout = f"{API}/layout"
    params = {"event": EVENT}
    assert client.post(f"{layout}/redetect", json=params).status_code == 400
    footage = uploads.parents[1] / "data/test_footage"
    footage.mkdir()
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "nullsrc=size=320x180:rate=6:duration=5,geq=lum='mod(3*X+5*Y+19*N,100)+70':cb=128:cr=128",
        "-c:v", "mpeg4", "-q:v", "2", str(footage / f"{EVENT}_qm1.mp4"),
    ], check=True)
    detected = client.post(f"{layout}/redetect", json=params)
    assert detected.status_code == 200, detected.text
    initial = detected.json()
    assert initial["record"]["status"] == "auto"
    assert initial["frame_size"] == [320, 180]
    assert initial["has_preview"]
    frame = client.get(f"{layout}/frame", params={**params, "t": 4})
    assert frame.headers["X-Frame-Source"] == "video"
    assert frame.headers["X-Video-Time"] == "4.00"
    assert frame.headers["X-Video-Duration"] == "5.00"
    saved = client.get(f"{layout}/frame", params={**params, "saved": 1})
    assert saved.headers["X-Frame-Source"] == "saved"
    assert saved.content.startswith(b"\xff\xd8")
    manual = {"main": {"crop": [13, 10, 220, 150], "masks": []}}
    client.post(layout, json={**params, "cameras": manual}).raise_for_status()
    kept = client.post(f"{layout}/redetect", json=params).json()
    assert kept["record"]["source"] == "manual"
    assert kept["record"]["status"] == "confirmed"
    assert kept["effective"]["cameras"] == manual
    assert kept["record"]["detected"] == initial["effective"]["cameras"]
    reused = client.post(f"{layout}/redetect", json={**params, "replace_confirmed": True}).json()
    assert reused["record"]["status"] == "auto"
    assert reused["effective"] == initial["effective"]
