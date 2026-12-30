"""Synthetic positive and rejection controls for detached gap recovery."""

from collections import Counter

import numpy as np
import pytest

from scripts import whole_match_stationary as station
from scripts.whole_match_partial import aligned


def decode(texts, weak=False):
    samples = []
    for i, s in enumerate(texts):
        p = np.zeros((7, 11))
        for j, c in enumerate(s):
            p[j, int(c) + 1] = 1
        p[len(s), 0] = 1
        if weak and i == 0:
            p[0, int(s[0]) + 1] = 0.4
        samples.append((i, s, p))
    return aligned(samples, Counter())


def test_unique_complementary_digits():
    assert decode(["1234", "123", "2345", "345"]) == ("12345", 1.0)
    assert decode(["1234", "123", "2345", "345"], True) is None
    assert decode(["123", "123", "234", "234"]) == ("1234", 1.0)
    assert decode(["123", "123", "123"]) is None
    assert decode(["123", "123", "124", "124"]) is None
    assert decode(["123", "123", "234"]) is None
    assert (
        aligned([(1, "123", None), (1, "123", None), (2, "234", None)], Counter())
        is None
    )


def trial(monkeypatch, case):
    team = "1234"
    frames = [{"frame_num": i, "robots": []} for i in range(170)]
    info = {
        "teams": {
            team: {
                "state": "unknown" if case == "unknown" else "moving",
                "intervals": [],
                "measured": 0,
                "additional_measurements": 0,
            }
        }
    }
    base = {
        "frames": frames,
        "participation": info,
        "projection": {},
        "recovery": {"trial_participation": info},
        "summary": {"processing_ranges": [[0, 169]]},
    }
    meta = {"frames": frames, "summary": {"output_center_push": {}}}
    d = {"pos": [2, 3], "color": "blue", "has_main_box": True, "main_box": [0, 0, 80, 80]}
    trace = [
        {"frame": i, "fused": [d] if 75 <= i <= 90 else [], "det_to_slot": {}}
        for i in range(170)
    ]
    if case == "gap":
        trace[81]["fused"] = []
    if case == "motion":
        trace[81]["fused"] = [dict(d, pos=[2.25, 3])]
    if case == "competing":
        trace[81]["fused"].append(dict(d, pos=[2.7, 3]))
    if case == "lost":
        trace[87]["fused"] = []
    reads = []
    projected = {}
    for f in (78, 78 if case == "duplicate" else 84):
        raw = {
            "frame": f,
            "text": team,
            "team": team,
            "view": "main",
            "box": [10, 42, 58, 76],
            "confidence": 0.9,
            "p": 0.99,
            "color": "blue",
        }
        if f == 84 and case == "corrected":
            raw["text"] = "123"
        projected.setdefault(f, []).append(
            dict(raw, exact=raw["text"] == team, xy=[2, 3], ref=len(reads))
        )
        reads.append(raw)
    img = np.random.default_rng(4).integers(0, 256, (80, 80, 3), dtype=np.uint8)
    img[48:, :, 0] = 240

    def decode_video(video, requests, origin):
        return {
            (f, box): img
            if case == "background"
            or 75 <= f <= 90
            and not (case == "disappear" and f == 86)
            else np.zeros_like(img)
            for f, boxes in requests.items()
            for box in boxes
        }

    monkeypatch.setattr(station, "read_images", decode_video)
    out = station.recover(
        base,
        meta,
        trace,
        {team: "blue"},
        10,
        projected,
        {"reads": reads, "views": {"main": [0, 0, 80, 80]}},
        None,
    )
    return [f["frame_num"] for f in out["frames"] if f["robots"]]


def test_visible_support_only(monkeypatch):
    assert trial(monkeypatch, "valid") == list(range(75, 91))
    assert trial(monkeypatch, "lost") == list(range(75, 87))
    assert trial(monkeypatch, "disappear") == list(range(75, 86))


@pytest.mark.parametrize(
    "case",
    ["duplicate", "corrected", "unknown", "gap", "motion", "background", "competing"],
)
def test_no_stationary_bridge(monkeypatch, case):
    assert trial(monkeypatch, case) == []
