import numpy as np
import pytest

from scripts.whole_match_reconstruct import candidates, fuse, patches, register


def test_unique_motion_and_bilateral_support():
    rng = np.random.default_rng(117)
    a = rng.integers(20, 235, (100, 140, 3), dtype=np.uint8)
    images = {i: np.roll(a, i, axis=1) + abs(i) for i in [-2, 0, 1]}
    args = (0, (0, 0, 140, 100), (40, 35, 100, 65), (30, 15, 42, 18, 0, 48, 22))
    center, result, offsets, valid = patches(images, *args)
    assert valid > 0.99 and offsets["-2"][0] == pytest.approx(-2, abs=0.1)
    assert np.abs(center.astype(float) - result).mean() < 2
    assert patches({0: a, 1: images[1], 2: images[-2]}, *args) is None


def test_reject_missing_ambiguous_and_outlier_pixels():
    a = np.full((16, 32, 3), 50, np.uint8)
    assert fuse(a, {1: a.copy(), 2: a + 1}) is None
    assert fuse(a, {1: a + 70, 2: a + 120}) is None
    outlier = a.copy()
    outlier[:4] += 150
    b, _, _ = fuse(a, {1: a + 1, 2: a - 1, 3: outlier})
    assert np.array_equal(b, a)
    assert register(a[:, :, 0], np.pad(a[:, :, 0], 8), 8) is None
    search = np.tile(np.arange(4, dtype=np.uint8) * 60, (32, 12))
    assert register(search[8:-8, 8:-8], search, 8) is None


def test_conflicting_read_veto():
    x = {"frame": 12, "color": "red", "confidence": 0.9, "team": None, "text": ""}
    a = {
        "ref": 0,
        "index": 0,
        "frame": 12,
        "offsets": {},
        "text": "12345",
        "team": "12345",
        "p": 0.98,
    }
    roster = {"12345": "red", "2345": "red"}
    assert len(candidates([x], [a, a], [a, a], roster)) == 1
    assert not candidates([x], [a], [dict(a, text="2345")], roster)
    assert not candidates([x], [dict(a, text="2345")], [a], roster)
    with pytest.raises(ValueError):
        candidates([x], [a], [dict(a, index=1)], roster)
