import pytest

from scripts.whole_match_six_step import in_window, pairs


@pytest.mark.parametrize("fps", [59.46, 59.90])
def test_fractional_fps(fps):
    assert in_window(6, 36 / fps)
    assert not in_window(6, 36 / fps, False)
    assert in_window(6, 0.600, False)
    assert in_window(6, 0.620)
    assert not in_window(6, 0.621)
    assert not in_window(7, 0.610)
    assert not in_window(5, 0.610)


def pair(
    *, blocked=(), overlap=False, skip=False, epoch="a", extend=True, occlusion=False
):
    votes = {
        0: {("1", "main", "a"): {"ref": 1, "frame": 0}},
        6: {("1", "main", epoch): {"ref": 2, "frame": 36}},
    }
    links = {j: j + 1 for j in range(6)}
    if skip:
        links[2] = 4
    support = {1: {0, 3}, 2: {36, 3 if overlap else 35}}
    return list(
        pairs(
            votes,
            links,
            lambda j, t: not (occlusion and j == 2),
            list(range(7)),
            [i * 6 / 59.46 for i in range(7)],
            support=support,
            conflicts={"1": set(blocked)},
            extend=extend,
        )
    )


def test_disjoint_six_steps():
    assert pair()[0][1] == list(range(7))
    assert not pair(extend=False)
    assert not pair(skip=True)
    assert not pair(overlap=True)
    assert not pair(epoch="b")
    assert not pair(occlusion=True)


@pytest.mark.parametrize("i", [0, 3, 6])
def test_competing_number_at_either_endpoint_or_between(i):
    assert not pair(blocked=[i])
