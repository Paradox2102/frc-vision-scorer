import cv2
import numpy as np
import pytest

from scripts.whole_match_faces import accepted, faces, supported


def test_localize_two_printed_faces():
    image = np.zeros((45, 240, 3), np.uint8)
    image[:, :, 2] = 185
    assert not list(faces(image, "red"))
    for x in (5, 140):
        cv2.putText(
            image, "12345", (x, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.84, (240, 240, 240), 2
        )
    centers = [rect[0] for rect, _ in faces(image, "red")]
    assert min(centers) < 100 and max(centers) > 140
    assert not list(faces(image, "blue"))


def test_no_double_votes_or_corrections():
    r = {"ref": 0, "text": "12345", "team": "12345", "p": 0.99}
    src = {"color": "red", "confidence": 0.8, "team": None, "text": "123"}

    def accept(*rows):
        return list(accepted([src], rows, {"12345": "red", "345": "red"}))

    assert len(accept(r, r)) == 1
    assert not accept(r, dict(r, text="345", team="345"))
    assert not accept(dict(r, text="1234"))
    assert not accept(dict(r, p=0.94))
    src["team"] = "345"
    assert not accept(r)


@pytest.mark.parametrize(
    "failure",
    ["none", "same_frame", "epoch", "gap", "blocked", "late", "team", "no_cross"],
)
def test_independent_support(failure):
    votes = {
        0: {("12345", "main", "a"): {"frame": 1, "new": True}},
        2: {
            (
                "345" if failure == "team" else "12345",
                "main" if failure == "epoch" else "left",
                "b",
            ): {"frame": 1 if failure == "same_frame" else 3, "new": True}
        },
    }
    paths = list(
        supported(
            votes,
            {} if failure == "gap" else {0: 1, 1: 2},
            lambda j, t: failure != "blocked" or j != 1,
            [0, 1, 2],
            [0, 0.1, 0.7 if failure == "late" else 0.2],
            cross=failure != "no_cross",
            localized=True,
        )
    )
    assert bool(paths) == (failure == "none")
