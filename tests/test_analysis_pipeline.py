"""The faster four-match pipeline must preserve frame order and evidence."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from web.field.floor_fuel import ViewSpec
from web.field.fuel_launch import moving_pixels
from web.field.yolo_piece_detector import YOLOPieceDetector
from web.video_io import FrameReader


def test_prefetched_positions_belong_to_each_frame():
    from threading import Event

    ahead = Event()

    class Capture:
        pos = 17

        def read(self):
            self.pos += 1
            if self.pos == 24:
                ahead.set()
            return (True, self.pos - 1) if self.pos <= 25 else (False, None)

        def get(self, prop):
            return self.pos

    reader = FrameReader(Capture(), record_position=True)
    try:
        assert ahead.wait(3)
        for frame in range(17, 25):
            assert reader.read() == (True, frame)
            assert reader.position == frame + 1
        assert reader.read() == (False, None)
        assert reader.position is None
    finally:
        reader.close()


def test_reader_order_eof_and_failure():
    frames = iter([(True, n) for n in range(14)] + [(False, None)])
    reader = FrameReader(SimpleNamespace(read=frames.__next__), depth=2)
    try:
        assert [reader.read() for _ in range(14)] == [(True, n) for n in range(14)]
        assert reader.read() == (False, None)
    finally:
        reader.close()

    def broken():
        raise OSError("decoder failure")

    reader = FrameReader(SimpleNamespace(read=broken))
    try:
        with pytest.raises(OSError, match="decoder failure"):
            reader.read()
    finally:
        reader.close()


def test_stop_with_full_queue():
    full = Event()
    calls = []

    def read():
        calls.append(True)
        if len(calls) == 2:
            full.set()
        return True, len(calls)

    reader = FrameReader(SimpleNamespace(read=read), depth=1)
    try:
        assert full.wait(2)
    finally:
        reader.close()
    assert len(calls) == 2


@pytest.mark.parametrize("density", [0, 0.01, 0.5, 1])
def test_motion_mask_preserves_component_order(density):
    mask = np.random.default_rng(57).random((120, 237)) < density
    for sample in (mask, mask[:, ::-1], mask[::2, 5:55]):
        assert np.array_equal(moving_pixels(sample), np.nonzero(sample))


def test_early_detection_filters_current_frame_exactly_once():
    import torch

    calls = []

    def predict(images, **kwargs):
        calls.append(len(images))
        boxes = torch.tensor([[1.0, 2, 3, 4], [6, 2, 8, 4]])
        result = SimpleNamespace(xyxy=boxes, conf=torch.tensor([0.9, 0.8]))

        # Supply the boxes interface used by the real detector.
        class Boxes:
            xyxy, conf = result.xyxy, result.conf

            def __len__(self):
                return len(self.xyxy)

        return [SimpleNamespace(boxes=Boxes())]

    cal = SimpleNamespace(image_size=(20, 10), image_to_field=lambda pt, z: pt)
    detector = YOLOPieceDetector(
        (16, 8), [ViewSpec("main", cal)], model=SimpleNamespace(predict=predict)
    )
    views = {"main": np.zeros((10, 20, 3), np.uint8)}
    with ThreadPoolExecutor(max_workers=1) as pool:
        prediction = pool.submit(detector.predict_views, views)
        masks = {"main": [(0, 0, 4, 5)]}
        result = detector.detect(views, robot_boxes=masks, prediction=prediction)
        assert calls == [1]
        assert result == detector.detect(views, robot_boxes=masks)
        assert [row[:2] for row in result[0]] == [(7, 3)]
        with pytest.raises(ValueError, match="another frame"):
            detector.detect(dict(views), prediction=prediction)
