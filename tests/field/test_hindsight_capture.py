from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS

import numpy as np
import pytest

from web.field.fusion import fuse_detections
from web.field.hindsight import capture
from web.field.tracker import FieldDetection, FieldTracker


def record(home, name, cap=1 << 20, enabled=True, finish=True):
    video = home / f"{name}.mp4"
    video.write_bytes(b"test")
    job = NS(
        job_id=name,
        match_key="test",
        config=NS(
            hindsight_capture=enabled,
            to_dict=lambda: {
                "api_token": "secret",
                "tracking_backend": "sam3",
                "window_labels": True,
            },
        ),
        match_red_teams=["123"],
        match_blue_teams=["456"],
        video_path=video,
        video_fps=30,
        frame_skip=6,
        field_tracker=FieldTracker(16.5),
    )
    cap = (
        capture.Capture(job, home, cap=cap, assets=0) if enabled else capture.start(job)
    )
    frames = []
    for frame in (0, 6):
        d = FieldDetection(
            (1.0, 2.0),
            "blue",
            (1, 2, 3, 4),
            track_id=5,
            embedding=None if frame else np.ones(4),
        )
        raw = {"main": [(d, None)]} if not frame else {}
        if cap:
            cap.raw(frame, raw, {"main": (1.0, -2.0)})
        obs = fuse_detections(raw, weights={"main": 1.0})
        if cap:
            cap.fusion(obs)
            cap.registry(obs)
            cap.before(frame, obs, {}, 0.2, None)
        outs = job.field_tracker.update(
            [o.detection for o in obs], {}, 0.2, frame_num=frame
        )
        if cap:
            cap.after(outs)
        frames.append(
            {
                "frame_num": frame,
                "robots": [
                    {
                        "slot": capture.slot(o.slot_id),
                        "field_pos": o.pos,
                        "state": o.state,
                    }
                    for o in outs
                ],
            }
        )
        if obs:
            obs[0].detection.pos = (100, 300)
    if cap and finish:
        params = NS(seed=1, view=(0, 0, 1, 1), event_lineup=False, deinterlace=False)
        cap.digits(
            frames,
            [NS(wid=1, slot="B1", samples=[0])],
            {1: {1: np.ones((1, 1))}},
            {0: [(1, 1, 1, 2, 3)]},
            params,
            {"calls": {1: [None]}, "fingerprints": {}},
        )
        cap.lineup("all", {"A": "456"}, b"card", {}, [1], [], {"456": []}, failed=True)
        cap.finish(frames, {"window_labels": {"lineup_failed": "secret"}}, "complete")
    return frames


def test_parallel_and_disabled(tmp_path):
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(lambda n: record(tmp_path, n), ["one", "two"]))
    assert rows[0] == rows[1] == record(tmp_path, "off", enabled=False)
    assert not (tmp_path / "off").exists()
    for name in ("one", "two"):
        root = tmp_path / name
        assert root.stat().st_mode & 0o077 == 0
        meta, data = capture.load_bundle(root)
        assert meta["assets_omitted"] == 3
        assert "secret" not in str(meta)
        assert data["lineup"][0]["answers"][0]["scores"] is None
        assert data["update"][0]["raw"][0]["id"].startswith(name + "/0/main/")
        assert data["update"][0]["dets"][0]["pos"] == [1.0, 2.0]
        assert capture.verify(meta, data)["coasting"]
        data["update"][0]["assigned"].clear()
        with pytest.raises(ValueError, match="mismatch"):
            capture.verify(meta, data)


def test_interruption_and_corruption(tmp_path):
    record(tmp_path, "stopped", finish=False)
    record(tmp_path, "full", cap=1)
    for name in ("stopped", "full"):
        assert not (tmp_path / name / "manifest.json").exists()
    record(tmp_path, "ok")
    with pytest.raises(FileExistsError):
        record(tmp_path, "ok")
    (tmp_path / "ok" / "00000.jsonl.gz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        capture.load_bundle(tmp_path / "ok")
