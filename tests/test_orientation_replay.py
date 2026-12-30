"""Exercise the normal job recorder, HUD subprocess entry point and replay API."""

import asyncio
import gzip
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.field.test_robot_orientation import bumper, camera
from tests.test_hud_golden import scene
from tests.test_hud_render import make_replay
from web import app as app_mod
from web import database, hud_render
from web.field.camera_view import CameraView
from web.job_config import JobConfig


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    asyncio.run(database.init_db())
    return TestClient(app_mod.app)


def test_job_pins_calibration_only_for_opt_in():
    job, _ = scene()
    job.overhead_height = 160
    job._radar_reference_paths = []
    job.event_key, job.camera = "2026cur", "main"
    job.calib = camera()
    job.views = [
        CameraView("main", (0, 0, 320, 160), (), job.calib, active_until_frame=17)
    ]
    job.config = JobConfig({"robot_orientation": False, "hud_post_render": False})
    assert job._new_replay_recorder().record_video
    assert "orientation_cameras" not in job._hud_static()
    job.config = JobConfig({"robot_orientation": True, "hud_post_render": False})
    assert not job._new_replay_recorder().record_video
    assert job._replay_draw_list
    static = json.loads(json.dumps(job._hud_static()))
    assert static["robot_orientation"] is True
    assert static["orientation_cameras"] == [
        {"name": "main", "calibration": job.calib.to_json(), "start": None, "end": 17}
    ]


def test_opt_in_renders_switchable_video_and_preserves_raw_results(tmp_path, client):
    cal = camera()
    rid, root, db = make_replay(
        tmp_path,
        robots=[
            {
                "slot": "B1",
                "team_number": "111",
                "alliance": "blue",
                "field_pos": [0, 0],
            }
        ],
    )
    api = f"/api/replays/{rid}"
    assert hud_render.run(rid, db)[0] == 0
    assert not (root / hud_render.ORIENTATION_VIDEO).exists()
    assert "orientation" not in hud_render.read_stats(root)
    assert client.get(api + "/video?orientation=true").status_code == 404
    assert client.get(api + "/download/orientation").status_code == 404
    # Feed a synthetic blue robot through real video decode and both encoders.
    path = database.get_replay_sync(rid)["source_video_path"]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(40):
        writer.write(np.vstack((bumper(cal, 25), np.zeros((80, 320, 3), np.uint8))))
    writer.release()
    meta = json.loads((root / "meta.json").read_text())
    static = meta["summary"]["hud_static"]
    static.update(
        robot_orientation=True,
        orientation_cameras=[{"name": "main", "calibration": cal.to_json()}],
    )
    with gzip.open(root / "draw.jsonl.gz", "wt") as f:
        for i, row in enumerate(meta["frames"]):
            line = {
                "i": i,
                "frame_num": row["frame_num"],
                "main": [{"slot": "B1", "box": [104, 32, 210, 120]}],
            }
            f.write(json.dumps(line) + "\n")
    raw = json.dumps(meta)
    (root / "meta.json").write_text(raw)
    ret, stats = hud_render.run(rid, db)
    assert ret == 0
    assert stats["orientation"]["status"] == "available"
    assert stats["orientation"]["directed"] == 0
    assert (root / "meta.json").read_text() == raw
    base = client.get(api + "/video").content
    overlay = client.get(api + "/video?orientation=true").content
    assert base != overlay
    assert base == (root / "hud.mp4").read_bytes()
    assert overlay == (root / hud_render.ORIENTATION_VIDEO).read_bytes()
    assert client.get(api + "/download/video?orientation=true").content == overlay
    seek = client.get(
        api + "/video?orientation=true", headers={"Range": "bytes=101-133"}
    )
    assert seek.status_code == 206 and seek.content == overlay[101:134]
    data = client.get(api + "/download/orientation").json()
    assert (
        len(data["frames"])
        == len(meta["frames"])
        == hud_render._video_frame_count(root / hud_render.ORIENTATION_VIDEO)
    )
    assert data["frames"][0]["robots"][0]["heading_deg"] is None
    assert (
        client.get(api).json()["replay_info"]["render_stats"]["orientation"]["status"]
        == "available"
    )
    # A different replay's stats cannot authorize the optional downloads.
    hud_render._write_json_atomic(
        root / hud_render.STATS_FILE, {**stats, "replay_id": "other"}
    )
    for suffix in [
        "/video?orientation=true",
        "/download/video?orientation=true",
        "/download/orientation",
    ]:
        assert client.get(api + suffix).status_code == 404
    assert client.get(api + "/video").content == base


@pytest.mark.parametrize("fail", [False, True])
def test_unavailable_orientation_preserves_normal_video(
    tmp_path, client, monkeypatch, fail
):
    rid, root, db = make_replay(tmp_path)
    meta = json.loads((root / "meta.json").read_text())
    static = meta["summary"]["hud_static"]
    static["robot_orientation"] = True
    if fail:
        static["orientation_cameras"] = [
            {"name": "main", "calibration": camera().to_json()}
        ]

        def broken(*args):
            raise RuntimeError("simulated render failure")

        monkeypatch.setattr(hud_render, "_orientation_render", broken)
    (root / "meta.json").write_text(json.dumps(meta))
    rc, stats = hud_render.run(rid, db)
    assert rc == 0
    assert stats["orientation"]["status"] == "unavailable"
    if fail:
        assert any("simulated render failure" in m for m in stats["warnings"])
    assert client.get(f"/api/replays/{rid}/video").status_code == 200
    assert client.get(f"/api/replays/{rid}/video?orientation=true").status_code == 404
