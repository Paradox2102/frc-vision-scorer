from types import SimpleNamespace

import numpy as np
import pytest

from scripts.whole_match_short_gap import recover, tiles, track, verify_path

BOX = [40, 40, 150, 140]
CAM = SimpleNamespace(image_to_field=lambda pt, z: (4.0, 2.0))
BODY = {"has_main_box": True, "main_box": BOX, "color": "blue", "pos": [4, 2]}


def example(n=1):
    tr = [
        {"frame": i * 6, "fused": [BODY.copy()] if i in (0, n + 1) else []}
        for i in range(n + 2)
    ]
    rng = np.random.default_rng(52)
    pixels = rng.integers(0, 256, (200, 200), dtype=np.uint8)
    return tr, {s["frame"]: pixels.copy() for s in tr}


@pytest.mark.parametrize("n", [1, 2, 3])
def test_real_pixels_only(n):
    tr, images = example(n)
    repairs, _ = recover(tr, images, CAM, "both")
    assert list(repairs) == list(range(1, n + 1))
    assert repairs[1]["flanks"] == [0, 6 * (n + 1)]
    assert repairs[1]["pos"] == [4.0, 2.0]
    images[6][:] = 0
    assert not recover(tr, images, CAM, "both")[0]


@pytest.mark.parametrize(
    "kind", ["cut", "color", "crossing", "projection", "conflict", "long", "missing"]
)
def test_reject_unsafe_gap(kind):
    tr, images = example(4 if kind == "long" else 1)
    cam = CAM
    if kind == "cut":
        tr[-1]["frame"] += 12
    if kind == "color":
        tr[-1]["fused"][0]["color"] = "red"
    if kind == "crossing":
        tr[-1]["fused"].append(BODY)
    if kind == "projection":
        cam = SimpleNamespace(image_to_field=lambda pt, z: (7.0, 2.0))
    if kind == "conflict":
        tr[1]["fused"].append({"has_main_box": False, "pos": [4.2, 2]})
    if kind == "missing":
        tr[-1]["fused"] = []
    assert not recover(tr, images, cam, "both")[0]


def test_track_texture_and_translation():
    _, images = example()
    img = images[0]
    shifted = np.roll(img, 2, axis=1)
    assert tiles(img, shifted, BOX)[0] == [42, 40, 152, 140]
    assert track([img, shifted], [BOX] * 2)[0] == [42, 40, 152, 140]
    post = np.zeros_like(img)
    post[:, 90:96] = img[:, 90:96]
    assert track([post, post], [BOX] * 2) is None
    assert track([img, post, img], [BOX] * 3) is None


def test_path_rechecks_motion_before_video():
    path = [SimpleNamespace(xy=(x, 2), box=BOX) for x in (4, 4.4, 3.6)]
    assert verify_path(path, None, None) is None


def test_reference_gray_limited_bt709():
    # Includes clipped colours, odd crop offsets and padded plane strides.
    import av

    from scripts.whole_match_short_gap import _bt709_gray

    samples = np.array(
        [
            [16, 235, 81, 145, 210, 49],
            [26, 108, 130, 220, 230, 63],
            [128, 90, 150, 128, 240, 25],
        ],
        dtype=np.uint8,
    )
    frame = av.VideoFrame.from_ndarray(samples, format="yuv420p")
    expected = np.array(
        [[0, 255, 90, 142, 191, 61], [12, 107, 130, 203, 198, 73]], np.uint8
    )
    np.testing.assert_array_equal(_bt709_gray(frame, (0, 0, 6, 2)), expected)
    np.testing.assert_array_equal(_bt709_gray(frame, (1, 1, 4, 1)), expected[1:, 1:5])
    with pytest.raises(ValueError, match="outside"):
        _bt709_gray(frame, (1, 0, 6, 2))


def test_private_gap_window_if_present():
    """Recompute the entire interval. Do not let subsequence repair mask a lost track."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from scripts import hindsight as h
    from scripts import whole_match_batch as batch
    from scripts.whole_match_regression import index
    from scripts.whole_match_trajectory import finish

    home = h.HOME
    plan = home / "geometry-pilot/plan.json"
    if not (home / "subsequences/regression.json").exists():
        pytest.skip("No local pilot review archive")
    match = "2026ilpe_qm32"
    entry = next(e for e in batch.read(plan) if e["match"] == match)
    with TemporaryDirectory(dir=home) as work:
        tmp_path = Path(work)
        finish(
            home,
            batch.read(home / "barrier-v1.json"),
            entry,
            home / "continuity",
            tmp_path,
            archived=True,
        )
        for stage, manifest in [
            ("short_gap", "short-gap-v1"),
            ("paths", "experimental-baseline"),
        ]:
            ref = Path(batch.read(home / (manifest + ".json"))["reference"])
            expected = index(batch.read(ref / match / "paths.json"))
            actual = index(batch.read(tmp_path / match / (stage + ".json")))
            for frame in range(3912, 3984, 6):
                key = (frame, "8096")
                row = actual[key]
                assert row["state"] == "visible" and row["mode"] == "pixel tracks"
                assert row["gap_frames"] == [3930]
                assert row["corner_counts"] == expected[key]["corner_counts"]
                assert row["field_pos"] == expected[key]["field_pos"]
                assert row["source"] == expected[key]["source"]
            assert actual[3978, "8096"] == expected[3978, "8096"]
