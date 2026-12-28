"""Bounded lookahead for one exported view and one unified robot model."""

import cv2


def predict_frames(paths, model, imgsz, batch_size, confidence, should_stop):
    """Yield (image, prediction) in order, splitting on shape or confidence.

    The first frame after a shape change has no motion pair. Its confidence
    floor can differ from that of the next frame even in the same view.
    """
    kwargs = {} if imgsz is None else {"imgsz": imgsz}

    def predict(images, floor):
        if should_stop():
            return
        # Match the scalar predictor’s FP32 default on both old and new Ultralytics.
        results = model(images, conf=floor, verbose=False, **kwargs)
        if len(results) != len(images):
            raise RuntimeError("Detector result count differs from input count")
        for pair in zip(images, results):
            if should_stop():
                return
            yield pair

    images = []
    previous_shape = floor = None
    for i, path in enumerate(paths):
        if should_stop():
            return
        image = cv2.imread(path)
        if image is None:
            raise ValueError(f"Missing detector frame {i}")
        next_floor = confidence(previous_shape == image.shape)
        if images and (previous_shape != image.shape or floor != next_floor):
            yield from predict(images, floor)
            if should_stop():
                return
            images = []
        images.append(image)
        previous_shape, floor = image.shape, next_floor
        if len(images) == batch_size:
            yield from predict(images, floor)
            images = []
    if images:
        yield from predict(images, floor)
