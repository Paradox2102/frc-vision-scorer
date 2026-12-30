import cv2
import numpy as np
import pytest

from scripts.whole_match_perspective import (
    geometry,
    independent,
    patches,
    select,
    support_sets,
)


def test_reject_projective_fold_stretch_and_bad_registration():
    assert geometry(np.eye(3), 52, 21)
    assert not geometry(None, 52, 21)
    assert not geometry(np.diag([-1.0, 1.0, 1.0]), 52, 21)
    assert not geometry(np.diag([2.0, 1.0, 1.0]), 52, 21)
    assert not geometry(np.full((3, 3), np.nan), 52, 21)


def test_rank_with_bilateral_support_and_no_double_votes():
    assert select({7: 1.0, 8: 1.0}, 10) == []
    assert select({n: n for n in range(10) if n != 1}, 1) == [0, 9, 8, 7, 6, 5]
    r = [{"face": 0, "parent": 1, "frame": 12}]
    s = support_sets(r, [{"ref": 1, "frame": 12, "offsets": {"10": {}, "15": {}}}], 8)
    a = {"frame": 12, "ref": 8}
    b = {"frame": 18, "ref": 9}
    assert independent(a, b, s)
    assert not independent(a, b, {**s, 9: {15, 18, 20}})
    with pytest.raises(ValueError):
        support_sets(r, [{"ref": 2, "frame": 12}], 8)


def test_projective_texture_selection_and_reject_short_only():
    rng = np.random.default_rng(12)
    img = cv2.GaussianBlur(
        rng.integers(0, 255, (140, 190, 3), dtype=np.uint8), (3, 3), 0.7
    )
    args = (0, (0, 0, 190, 140), (50, 45, 140, 95), (45, 25, 65, 30, 0, 70, 32))

    def warp(n):
        mat = np.float64([[1, 0.001 * n, n], [0, 1, 0.03 * n], [0.000004 * n, 0, 1]])
        return cv2.warpPerspective(img, mat, (190, 140))

    images = {n: warp(n) for n in [-5, -1, 0, 2, 5, 6]}
    result = patches(images, *args)
    assert result is not None
    a, b, offsets, valid = result
    assert any(abs(int(f)) > 2 for f in offsets) and "6" not in offsets
    assert valid > 0.9 and np.abs(a.astype(float) - b).mean() < 8
    assert patches({n: images[n] for n in [-1, 0, 2]}, *args) is None
    assert patches({n: img for n in images}, *args) is None
