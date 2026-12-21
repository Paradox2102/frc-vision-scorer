"""Opt-in recorded broadcast test. Requires the local camera epochs and source matches.

FRC_ORIENTATION_FOOTAGE=1 .venv/bin/python -m pytest -q tests/field/test_camera_orientation_footage.py
"""

import os

import cv2
import pytest

from scripts.camera_orientation_stress import LEFT, RIGHT, inject
from web.field import auto_calibrate as ac
from web.field import camera_orientation as co
from web.field import store
from web.field.camera_view import CameraView
from web.field.composite_layout import (
    layout_to_cameras,
    load_event_layout_record,
    save_event_layout,
)
from web.field.detect_bridge import corner_blue_end
from web.field.field_model import FieldModel
from web.field.match_order import select_epoch
from web.field.season import DEFAULT_LAYOUT

pytestmark = pytest.mark.skipif(
    os.environ.get("FRC_ORIENTATION_FOOTAGE") != "1", reason="opt in to local broadcast tests"
)


def _clips(source, layout, start, paths):
    """Same 30 seconds of play in each clip, decimated to 3 fps before encoding."""
    cap = cv2.VideoCapture(str(source))
    writers = [
        cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 3, (1920, 1080)) for p in paths
    ]
    try:
        assert cap.isOpened() and all(w.isOpened() for w in writers)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
        pos = 0
        for i in range(90):
            while pos < round(i * fps / 3):
                assert cap.grab()
                pos += 1
            ok, frame = cap.read()
            assert ok and frame.shape[:2] == (1080, 1920)
            pos += 1
            writers[0].write(frame)
            writers[1].write(inject(frame, layout, swap=True, flips=("main",)))
            writers[2].write(frame)
            writers[3].write(frame if i < 45 else inject(frame, layout, flips=("main",)))
    finally:
        cap.release()
        for writer in writers:
            writer.release()


@pytest.mark.parametrize(
    "match,start,blue_left",
    [
        ("2026capoh_qm3", 55, True),
        ("2026casgv_qm37", 55, True),
        ("2026cc_qm2", 73, False),
        ("2026cascmp_qm45", 55, True),
    ],
)
def test_correct_main_and_follow_swapped_panels(match, start, blue_left, tmp_path, monkeypatch):
    from web import app
    from web.job_config import JobConfig

    event = match.split("_")[0]
    source = ac.local_video_for(match)
    record = load_event_layout_record(event)
    epochs = {n: select_epoch(store.load_versions(event, n), match) for n in (LEFT, RIGHT)}
    if not source or not record or not all(epochs.values()):
        pytest.skip("missing source, event layout or trusted corner calibration")
    layout = layout_to_cameras(record)
    fm = FieldModel.load(DEFAULT_LAYOUT)
    dims = (fm.length_m, fm.width_m)
    assert corner_blue_end(epochs[LEFT]["calibration"], dims) is blue_left
    assert corner_blue_end(epochs[RIGHT]["calibration"], dims) is not blue_left

    # All writable state, including the source matches of any adopted poses,
    # lives in this test's directory. Disable the judge and never submit a job.
    monkeypatch.setattr(store, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(app, "_auto_calib_judge", lambda: None)
    save_event_layout(event, {"cameras": record["cameras"]})
    selection = {
        n: store.save_version(event, n, ep["calibration"], source=ep["source"])
        for n, ep in epochs.items()
    }
    paths = [tmp_path / f"{event}_qm{i}.mp4" for i in range(9001, 9005)]
    _clips(source, layout, start, paths)
    monkeypatch.setattr(ac, "FOOTAGE_DIRS", (tmp_path, *ac.FOOTAGE_DIRS))
    mixed = co.inspect_video(paths[3], layout, fm.season)
    assert mixed["main"]["status"] == "conflict"
    assert co.oriented(paths[3], mixed) == paths[3]

    for i, path in enumerate(paths[:3]):
        job = app.InferenceJob.__new__(app.InferenceJob)
        job.config = JobConfig({"calib_auto_on_move": True, "corner_per_match_calib": True})
        job.event_key, job.match_key = event, path.stem
        job.video_path, job.video_fps = str(path), 3
        job.field_model, job.field_dims = fm, dims
        job.processing_ranges, job.timings = [(0, 89)], {}
        job.camera_orientation = co.inspect_video(path, layout, fm.season)
        assert job.camera_orientation["main"]["status"] == ("mirrored" if i == 1 else "normal")
        job._view_selection, job.views = selection.copy(), []
        for name in (LEFT, RIGHT):
            assert job.camera_orientation[name]["status"] == "normal"
            epoch = next(
                v for v in store.load_versions(event, name) if v["version_id"] == selection[name]
            )
            cl = layout[name]
            job.views.append(CameraView(name, cl.crop, cl.masks, epoch["calibration"]))
        outcomes = job._corner_per_match_step()
        expect_blue = blue_left != (i == 1)
        assert job._corner_blue == {LEFT: expect_blue, RIGHT: not expect_blue}, outcomes
        if i:
            assert all(row["status"] == "adopted" for row in outcomes.values())
        selection = job._view_selection
