from types import SimpleNamespace

import cv2
import numpy as np

from scripts.whole_match_guided import (
    consensus,
    guided_votes,
    localize,
    regions,
    targets,
)


def test_search_uses_cloth_and_body():
    im = np.zeros((180, 300, 3), np.uint8)
    im[104:146, 40:220] = (185, 70, 40)
    cv2.putText(
        im, "1234", (93, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (244, 244, 244), 2
    )
    box = [40, 14, 220, 143]
    assert regions(im, box, "blue")
    assert not regions(im, box, "red")
    assert not regions(im, [40, 0, 220, 60], "blue")
    assert not regions(np.zeros_like(im), box, "blue")


def test_no_corrected_or_single_vote():
    roster = {"1234": "blue", "2345": "blue"}
    good = {"text": "1234", "team": "1234", "p": 0.99}

    def read(*items):
        return consensus({"variants": items, "color": "blue"}, roster)

    assert read(good, good)["agreement"] == 2
    assert not read(good, dict(good, text="123"))
    assert not read(good, dict(good, p=0.94))
    assert not read(good, good, dict(good, text="2345"))


def test_unique_geometry():
    z = {"origin": 0, "box": [20, 85, 80, 103], "color": "blue"}
    d = {"main_box": [0, 0, 100, 100], "has_main_box": True, "color": "blue"}
    n = SimpleNamespace(xy=(2, 1))
    cam = SimpleNamespace(image_to_field=lambda point, z: (2.7, 1))
    assert localize(z, [d], [n], cam)
    assert not localize(z, [d, d], [n, n], cam)
    assert not localize(z, [d, {}], [n, SimpleNamespace(xy=(3, 1))], cam)
    assert not localize(z, [d], [SimpleNamespace(xy=(1, 1))], cam)


def test_one_vote_and_conflicts():
    x = {"team": "1234", "frame": 18, "epoch": "e", "overlap": False}
    votes, ok = guided_votes({}, [(1, 0), (1, 1)], [x, x], "both")
    assert len(votes[1]) == 1 and ok(1, 18, "1234")
    assert not guided_votes({}, [(1, 0)], [x], "overlap")[0]
    for j, t in [(1, "3456"), (2, "1234")]:
        _, ok = guided_votes({}, [(1, 0), (j, 1)], [x, dict(x, team=t)], "both")
        assert not ok(1, 18, "1234")


def test_locked_or_above_rail():
    d = {"main_box": [0, 0, 80, 680], "has_main_box": True, "color": "blue"}
    trace = [{"frame": 12, "fused": [d, d, dict(d, main_box=[0, 0, 80, 306])]}]
    base = {"frames": [{"frame_num": 12, "robots": [{"source": "fused/0"}]}]}
    assert targets(trace, base, 704) == {12: [1]}
