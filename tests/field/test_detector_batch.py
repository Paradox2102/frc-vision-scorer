"""Exercise the ordered, detector-only path without loading model weights."""
import cv2
import numpy as np
import pytest

from web.field.detector_batch import predict_frames
from web.field.mask_tracker import DetectorFieldTracker
from web.field.selective_prop import SelectiveConfig
from web.job_config import knob_default


def write_frames(directory, widths):
    paths = []
    for i, width in enumerate(widths):
        path = str(directory / f"{i:05}.jpg")
        assert cv2.imwrite(path, np.full((100, width, 3), i, np.uint8))
        paths.append(path)
    return paths


def test_grouping_and_tail(tmp_path):
    assert knob_default("detector_batch_size") == 1
    paths = write_frames(tmp_path, [120] * 11 + [160] * 4)
    calls = []

    def model(images, *, conf, imgsz, verbose):
        assert imgsz == 960 and verbose is False
        assert len({im.shape for im in images}) == 1
        calls.append((len(images), conf))
        return [int(im[0, 0, 0]) for im in images]

    rows = predict_frames(paths, model, 960, 8, lambda pair: .12 if pair else .25,
                          lambda: False)
    assert [i for _, i in rows] == list(range(15))
    assert calls == [(1, .25), (8, .12), (2, .12), (1, .25), (3, .12)]


def test_shape_alone_splits_batch(tmp_path):
    paths = write_frames(tmp_path, [120, 120, 160, 120])
    calls = []

    def model(images, **kwargs):
        calls.append(len(images))
        return [0] * len(images)

    assert len(list(predict_frames(paths, model, None, 8, lambda _: .25,
                                   lambda: False))) == 4
    assert calls == [2, 1, 1]


@pytest.mark.parametrize("stop_at", ["before", "inference", "progress", "never"])
def test_order_and_cancellation(tmp_path, stop_at):
    write_frames(tmp_path, [120] * 11)
    calls, events = [], []
    stopped = stop_at == "before"

    def model(images, **kwargs):
        nonlocal stopped
        calls.append(len(images))
        stopped = stop_at == "inference"
        return [int(im[0, 0, 0]) for im in images]

    def prepare(paths, stop):
        return predict_frames(paths, model, 1024, 8, lambda _: .12, stop)

    def detect(i, path, img, result):
        events.append(("detect", i, result))
        return [((20, 20, 55, 55), "blue", None, .9)]

    def embed(i, path, boxes):
        events.append(("embed", i))
        return [None]

    def progress(done, total):
        nonlocal stopped
        events.append(("step", done))
        stopped = stop_at == "progress" and done == 3

    tracker = DetectorFieldTracker()
    tracks = tracker.track_selective(
        str(tmp_path), detect, SelectiveConfig(app_weight=.3),
        prepare_frames=prepare, embed_frame_fn=embed, progress_cb=progress,
        should_stop=lambda: stopped)
    n = {"before": 0, "inference": 0, "progress": 3, "never": 11}[stop_at]
    assert list(tracks) == list(range(n))
    assert events == [e for i in range(n) for e in
                      (("detect", i, i), ("embed", i), ("step", i + 1))]
    assert calls == ([] if stop_at == "before" else [8, 3] if n == 11 else [8])


def test_failures_are_not_empty_detections(tmp_path):
    paths = write_frames(tmp_path, [120] * 2)
    with pytest.raises(RuntimeError, match="result count"):
        list(predict_frames(paths, lambda *a, **kw: [1], 960, 8,
                            lambda _: .12, lambda: False))
    with pytest.raises(ValueError, match="Missing detector frame 0"):
        list(predict_frames(["missing.jpg"], None, 960, 8,
                            lambda _: .12, lambda: False))
