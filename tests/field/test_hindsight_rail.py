from types import SimpleNamespace

import numpy as np

from scripts.whole_match_rail import gaps, locate, missing

BOX = [150, 520, 300, 660]
BODY = {"box": BOX, "p": 0.85}
D = {"has_main_box": True, "main_box": BOX, "pos": [3, 1], "color": "blue"}
CAM = SimpleNamespace(image_to_field=lambda pt, z: (3.1, 1))


def grid():
    return [{"frame": 12 + 6 * i, "fused": [D] if i != 1 else []} for i in range(3)]


def test_actual_pixels_required():
    rng = np.random.default_rng(5)
    src = rng.integers(0, 256, (704, 512), dtype=np.uint8)
    assert locate(src, np.roll(src, 3, axis=1), BOX)[0] == [153, 520, 303, 660]
    assert locate(src, np.zeros_like(src), BOX) is None
    assert locate(np.zeros_like(src), src, BOX) is None
    shifted = src.copy()
    shifted[570:620] = np.roll(src[570:620], 12, axis=1)
    assert locate(src, shifted, BOX) is None


def test_one_gap_uses_measurement():
    trace = grid()
    assert gaps(trace, 1920, 704) == {18: [0]}
    assert missing(1, trace, BODY, CAM, 704)["pos"] == [3.1, 1]
    assert not missing(1, trace, dict(BODY, p=0.4), CAM, 704)
    assert not missing(1, trace, dict(BODY, box=[150, 520, 300, 704]), CAM, 704)
    trace[0]["frame"] = 0
    assert not missing(1, trace, BODY, CAM, 704)


def test_no_duplicate_or_competitor():
    for q in [D, dict(D, has_main_box=False), dict(D, main_box=[500, 530, 600, 666])]:
        trace = grid()
        trace[1]["fused"] = [q]
        assert not missing(1, trace, BODY, CAM, 704)
    for other in [[], [dict(D, color="red")], [D, D]]:
        trace = grid()
        trace[-1]["fused"] = other
        assert not missing(1, trace, BODY, CAM, 704)


def test_recovery_requires_three_observations():
    from scripts.whole_match_rail import middle_vote

    vote = {"frame": 18, "ref": 1}
    votes = {2: {("123", "main", 1): vote}}
    assert middle_vote([1, 2, 3], {2}, votes, "123", 1) == vote
    assert middle_vote([1, 2, 3], {2}, {}, "123", 1) is None
    assert middle_vote([1, 2, 3], {2}, votes, "456", 1) is None
    assert middle_vote([1, 2, 3], {2}, votes, "123", 2) is None
    assert middle_vote([1, 2, 3], {1, 2}, votes, "123", 1) is None
