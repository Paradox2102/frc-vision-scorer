"""Exact numeric checks independent of any private capture or machine dispatch."""

from hashlib import sha256

import numpy as np
import pytest

from scripts.whole_match_correlation import match


# Full response maps from the original ARM64 opencv-python-headless 5.1.0.95
# cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED), before the fix.
# Include the central patch, larger gap crops, and odd transform dimensions.
@pytest.mark.parametrize(
    "shape, template_shape, digest",
    [
        (
            (47, 52),
            (33, 38),
            "38dfec3454f6c1ef32f95b6c00413ae0d80debfd1b2acb72de751f0b76e64419",
        ),
        (
            (119, 173),
            (39, 93),
            "93aab68f6d880e1e630def3aea615476fdb2eb4a7e0ebbd2d9b1daf7c4c963c4",
        ),
        (
            (126, 177),
            (46, 97),
            "62aaddd6a1f2e37dcf45d84d8818900adcb0de6896556bbf16d19ff0920fab61",
        ),
        (
            (121, 174),
            (41, 94),
            "f827a7eb07116611dfd6912530a621ecf163671cf9d76903793d8cb044f058cc",
        ),
        (
            (123, 157),
            (43, 77),
            "b99d3d6e59e1f52ec63b6fbb2121db19ab92d1e78d576d9ef69ec74f5338cc86",
        ),
        (
            (100, 108),
            (40, 48),
            "13e01ae131e9faf543763922cebcc8bcc5c9979fe0361ced8d04f1eae864f70f",
        ),
        (
            (21, 25),
            (11, 15),
            "bb18fc13dac2306ff7e2e4e9386740044485846f8d8c93398d689cbc55519f08",
        ),
    ],
)
def test_portable_response_bytes(shape, template_shape, digest):
    rng = np.random.default_rng(86)
    image = rng.integers(256, size=shape, dtype=np.uint8)
    template = rng.integers(256, size=template_shape, dtype=np.uint8)
    scores = match(image, template)
    assert scores.dtype == np.float32
    assert scores.shape == tuple(n - m + 1 for n, m in zip(shape, template_shape))
    assert sha256(scores.astype("<f4").tobytes()).hexdigest() == digest


def test_contrast_and_constant_windows():
    image = np.array([[0, 0, 255, 255], [255, 255, 0, 0]], dtype=np.uint8)
    template = image[:, :2]
    np.testing.assert_array_equal(match(image, template), [[1, 0, -1]])
    np.testing.assert_array_equal(match(image * 0, template), [[0, 0, 0]])
    np.testing.assert_array_equal(match(image, template * 0), [[1, 1, 1]])
    # A single five-point butterfly can leave the inverse strided.
    tile = np.tile(image, (5, 3))[:, :10]
    assert match(tile, tile[:5, :5]).shape == (6, 6)
    with pytest.raises(ValueError, match="fit"):
        match(template, image)
    with pytest.raises(ValueError, match="grayscale"):
        match(image, template.astype(np.float32))
