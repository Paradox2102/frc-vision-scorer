import numpy as np
import pytest

from scripts.whole_match_barrier import align, crop, extend, validate


def test_shift_and_unrelated_frames():
    rng = np.random.default_rng(31)
    im = rng.integers(0, 255, (80, 128, 3), dtype=np.uint8)
    stack = np.stack([np.roll(im, i - 2, axis=1) for i in range(5)])
    stack[0] = 0
    fused, src = align(stack, (40, 30, 80, 52))
    assert src == [1, 2, 3, 4]
    assert np.array_equal(fused[30:52, 40:80], im[30:52, 40:80])
    stack[1:2] = 0
    stack[3:] = 0
    assert align(stack, (40, 30, 80, 52)) == (None, [])
    assert align(np.zeros_like(stack), (40, 30, 80, 52)) == (None, [])


def test_crop_avoids_horizontal_rail():
    im = np.full((56, 90, 3), 75, np.uint8)
    im[41:45] = 255
    box = (24, 20, 66, 40)
    assert crop(im, box, 0.49, False).max() == 255
    assert crop(im, box, 0.49, True).max() < 255


def test_extension_needs_cloth_and_unique_post():
    im = np.full((64, 128, 3), 105, np.uint8)
    box = (45, 22, 77, 42)
    im[:, 76:82] = 10
    assert extend(im, box) is None
    im[:, 82:105] = (160, 95, 49)
    im[27:35, 86:90] = 190
    assert extend(im, box)[2] > 82
    im[:, 42:46] = 10
    im[:, 20:42] = (160, 95, 49)
    im[27:35, 32:36] = 190
    assert extend(im, box) is None


def test_saved_support_is_complete_and_local():
    original = {"frame": 18, "origin": 0, "color": "blue", "box": [1, 2, 30, 12]}
    center = dict(original, chip=0, method="prep", support=[18])

    def check(rows):
        validate({"version": 2, "stamp": "s", "rows": rows}, "s", [original], {18: [0]})

    check([center, dict(center, method="fusion", support=[16, 18, 20])])
    for frames in ([18, 18, 19], [17, 18, 21], [16, 17, 19], [18, 19]):
        with pytest.raises(ValueError):
            check([center, dict(center, method="fusion", support=frames)])
    with pytest.raises(ValueError):
        check([])
    with pytest.raises(ValueError):
        check([center, center])
