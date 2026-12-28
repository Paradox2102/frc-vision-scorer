"""Additional loopback annotator contracts using the isolated replay library."""

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess

import pytest

from tests.test_native_annotate import EVENT, MATCH, _video_id, client  # noqa: F401


def test_annotation_validation_backup_and_link_safety(client, tmp_path):
    target = f"/api/gt/{MATCH}/111"
    row, vid = _video_id(client)
    video = tmp_path / "match.mp4"
    digest = hashlib.sha1(video.read_bytes()[:4 * 1024**2]).hexdigest()[:16]
    assert row["videos"][0]["fingerprint"] == f"{video.stat().st_size}:{digest}"
    assert client.get(target).json() == {"doc": None}
    body = {
        "video_id": vid,
        "keyframes": [
            {"frame": 0, "state": "visible", "uv": [1937, 720]},
            {"frame": "4", "state": "visible", "uv": [203.328, 710], "field_xy": [9, 9]},
        ],
        "notes": "Ω" * 4300,
        "annotator": "🤖" * 100,
    }
    for headers in (
        {"Origin": "http://other.invalid"},
        {"Host": "spoofed.invalid"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Content-Type": "text/plain"},
    ):
        assert client.put(target, json=body, headers=headers).status_code == 403
    assert not client.gt_dir.exists()

    origin = str(client.base_url).rstrip("/")
    response = client.put(target, json=body, headers={"Origin": origin})
    assert response.status_code == 200, response.text
    assert response.json()["unprojectable_frames"] == [0]
    doc = response.json()["doc"]
    # The main view takes precedence in the area where two views overlap.
    assert doc["keyframes"][1]["view"] == "main"
    assert doc["keyframes"][1]["field_xy"] == [2.0333, 7.1]
    assert doc["annotator"] == "🤖" * 80 and doc["notes"] == "Ω" * 4000
    path = client.gt_dir / MATCH / "111.json"
    original = path.read_bytes()
    for invalid in (
        {"state": "bad", "frame": 4},
        {"frame": -1, "state": "unknown"},
        {},
        {"frame": 1, "state": "visible", "uv": [None, 40]},
        {"frame": 1, "state": "estimated", "uv": [1]},
        {"frame": 3, "state": "visible", "uv": ["NaN", 10]},
        9,
    ):
        bad = client.put(target, json={"video_id": vid, "keyframes": [invalid]})
        assert bad.status_code == 400, (invalid, bad.text)
        assert path.read_bytes() == original

    doc["click_height_m"] = 0.19
    doc["video"]["fingerprint"] = "0:different"
    path.write_text(json.dumps(doc))
    prior = path.read_bytes()
    assert client.put(target, json=body).status_code == 409
    response = client.put(target, json={**body, "force_video": True})
    assert response.status_code == 200, response.text
    new = response.json()["doc"]
    assert new["click_height_m"] == 0.19
    assert new["created_at"] == doc["created_at"]
    assert path.with_suffix(".json.bak").read_bytes() == prior

    outside = tmp_path / "outside.json"
    path.rename(outside)
    path.symlink_to(outside)
    assert client.put(target, json=body).status_code == 400
    assert client.get(target).json() == {"doc": None}
    assert client.get(f"/api/gt/{MATCH}").json() == {"docs": []}


def test_field_drawing_and_epoch_change(client, tmp_path):
    drawing = client.get("/api/field2d?season=2025-reefscape-andymark").json()
    assert drawing["image_url"] == "/api/field2d/2025_andymark.jpg"
    assert client.get(drawing["image_url"]).content.startswith(b"\xff\xd8")
    assert client.get("/api/field2d?season=bad").status_code == 400
    assert client.get("/api/field2d?season=2010").status_code == 404
    views = f"/api/event/{EVENT}/views"
    info = client.get(views).json()
    assert "grid" not in info
    assert info["calibration"] == {"main": "v-main", "corner_left": "v-cl"}

    uploads = tmp_path / "web/uploads"
    epoch = json.loads((uploads / f"calibration_{EVENT}_main__v-main.json").read_text())
    epoch.update(start_match=f"{EVENT}_qm10", version_id="v2", created_at="2026-01-02T00:00:00")
    epoch["calibration"]["H"][0][0] = 0.02
    (uploads / f"calibration_{EVENT}_main__v2.json").write_text(json.dumps(epoch))
    first = client.get(f"{views}?match_key={MATCH}&grid=true").json()
    second = client.get(f"{views}?match_key={EVENT}_qm11&grid=true").json()
    assert first["calibration"]["main"] == "v-main"
    assert second["calibration"]["main"] == "v2"
    assert first["grid"][0]["xy"][100] == [8, 0]
    assert second["grid"][0]["xy"][100] == [16, 0]
    assert "box" not in first["grid"][0]


def test_ranges_and_stale_file(client, tmp_path):
    _, vid = _video_id(client)
    url = f"/api/video/{vid}"
    video = tmp_path / "match.mp4"
    data = video.read_bytes()
    for request, expected in (
        ("bytes=-13", data[-13:]),
        ("bytes=0-0", data[:1]),
        ("bytes=400-", data[400:]),
        ("bytes=400-10000", data[400:]),
    ):
        result = client.get(url, headers={"Range": request})
        assert result.status_code == 206 and result.content == expected
    for request in ("bytes=999999-", "bytes=-0", "bytes=40-30", "other=3-5"):
        result = client.get(url, headers={"Range": request})
        assert result.status_code == 416
        assert result.headers["Content-Range"] == f"bytes */{len(data)}"
    assert client.head(url).status_code == 200
    video.write_bytes(b"x")
    assert client.get(url).status_code == 404


def test_pipeline_roster_and_duplicate_uploads(client, tmp_path):
    with sqlite3.connect(tmp_path / "t.db") as db:
        db.execute("DELETE FROM match_robots")
        db.execute(
            "INSERT INTO replays SELECT 'r2',created_at,label,event_key,match_key,"
            "source_video_path,meta_path,status FROM replays WHERE id='r1'"
        )
    row, _ = _video_id(client)
    assert row["roster_source"] == "pipeline"
    assert row["roster"] == {"blue": [{"team": "111", "station": None}], "red": []}
    assert len(row["videos"]) == 1 and row["videos"][0]["replays"] == 2


def test_browser_selects_team_and_saves_projected_click(client, tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is unavailable")
    encoders = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"], text=True)
    if " libx264 " not in encoders:
        pytest.skip("FFmpeg lacks libx264")
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "lavfi",
            "-i", "testsrc2=size=640x360:rate=30", "-t", "3", "-vcodec", "libx264",
            "-threads", "2", "-movflags", "+faststart", str(tmp_path / "match.mp4"),
        ],
        check=True,
        timeout=15,
    )
    origin = str(client.base_url).rstrip("/")
    with playwright.sync_playwright() as runner:
        try:
            browser = runner.chromium.launch(
                headless=True,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path), "TMPDIR": str(tmp_path)},
            )
        except playwright.Error as error:
            if "Executable doesn't exist" in str(error):
                pytest.skip("Chromium is unavailable")
            raise
        page = browser.new_page()
        if not page.evaluate("""!!document.createElement('video').canPlayType('video/mp4; codecs="avc1.42E01E"')"""):
            pytest.skip("Chromium lacks H.264 support")
        page.route(
            "**/*",
            lambda route: route.continue_() if route.request.url.startswith(origin + "/") else route.abort(),
        )
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(origin + "/")
        page.locator('button[data-team="111"]').click()
        page.wait_for_selector('button.sel[data-team="111"]')
        page.wait_for_function('document.querySelector("#vid").readyState >= 2')
        target = f"/api/gt/{MATCH}/111"
        with page.expect_response(lambda r: r.request.method == "PUT" and r.url == origin + target) as save:
            page.locator("#ov").click()
            page.locator("#saveBtn").click()
        assert save.value.ok
        doc = client.get(target).json()["doc"]
        assert doc["keyframes"][0]["view"] == "main"
        assert doc["keyframes"][0]["field_xy"] == pytest.approx([3.2, 1.8], abs=0.02)
        assert not errors
        browser.close()
