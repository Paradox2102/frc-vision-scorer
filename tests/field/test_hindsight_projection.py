"""Projection uncertainty must never invent coordinates or establish participation."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts import whole_match_projection as camera


class Lens:
    def image_to_field(self, uv, z):
        return (uv[0] - 10 * z, uv[1])


def test_depth_is_not_a_circle():
    seg = camera.envelope(Lens(), [4, 1, 6, 3])
    assert camera.unique(seg, [SimpleNamespace(xy=(5.4, 2))]) == 0
    assert camera.unique(seg, [SimpleNamespace(xy=(4, 2.4))]) is None
    assert (
        camera.unique(seg, [SimpleNamespace(xy=(5, 2)), SimpleNamespace(xy=(4, 2))])
        is None
    )
    assert (
        camera.envelope(SimpleNamespace(image_to_field=lambda uv, z: None), [0] * 4)
        is None
    )


def row(source, x):
    return {
        "state": "visible",
        "team_number": "123",
        "field_pos": [x, 2],
        "source": source,
    }


def fixture():
    frames = [{"frame_num": i, "robots": []} for i in range(5)]
    frames[0]["robots"] = [row("fused/0", 5)]
    frames[4]["robots"] = [row("fused/0", 5.4)]
    frames[2]["robots"] = [row("panel/2", 4.2)]
    info = {
        "teams": {
            "123": {
                "state": "moving",
                "intervals": [],
                "measured": 3,
                "additional_measurements": 0,
            }
        }
    }
    base = {
        "frames": frames,
        "participation": info,
        "recovery": {"trial_participation": deepcopy(info)},
        "summary": {"processing_ranges": [[0, 4]]},
    }
    meta = {
        "frames": [{"frame_num": i, "robots": []} for i in range(5)],
        "summary": {"output_center_push": {}},
    }
    trace = [
        {
            "frame": i,
            "fused": [{"pos": [5 + i / 10, 2], "color": "blue", "has_main_box": True}],
            "det_to_slot": {},
        }
        for i in range(5)
    ]
    proj = {
        i: [
            {
                "ref": i,
                "team": "123",
                "view": "corner_left",
                "confidence": 0.9,
                "epoch": "a",
                "exact": True,
                "p": 0.99,
                "xy": [4 + i / 10, 2],
            }
        ]
        for i in range(5)
    }
    packet = {
        "views": {"corner_left": [0, 0, 10, 5]},
        "reads": [
            {
                "box": [4 + i / 10, 1, 6 + i / 10, 3],
                "text": "123",
                "team": "123",
                "p": 0.99,
            }
            for i in range(5)
        ],
    }
    return base, meta, trace, {"123": "blue"}, 10, proj, packet, None, "event_qm1"


def test_position_from_fused_only(monkeypatch):
    monkeypatch.setattr(camera, "load_camera", lambda *a, **kw: Lens())
    args = fixture()
    original = deepcopy(args[0])
    result = camera.recover(*args)
    assert args[0] == original
    assert result["projection"]["added"] == {"123": 2}
    assert result["projection"]["replaced_panel"] == {"123": 1}
    r = result["frames"][2]["robots"][0]
    assert r["field_pos"] == [5.2, 2]
    assert r["position_evidence"]["prior_error_m"] == pytest.approx(1)
    assert r["identity_evidence"]["frames"] == list(range(5))


@pytest.mark.parametrize(
    "barrier",
    [
        "unknown",
        "stationary",
        "correction",
        "duplicate",
        "epoch",
        "ambiguous",
        "no_main",
        "unbracketed",
        "conflict",
    ],
)
def test_no_replacement(monkeypatch, barrier):
    monkeypatch.setattr(camera, "load_camera", lambda *a, **kw: Lens())
    args = fixture()
    base, _, trace, _, _, proj, packet, _, _ = args
    if barrier == "unknown":
        base["participation"]["teams"]["123"]["state"] = "unknown"
    elif barrier == "stationary":
        base["recovery"]["trial_participation"]["teams"]["123"]["state"] = "stationary"
    elif barrier == "correction":
        for r in packet["reads"]:
            r["text"] = "124"
    elif barrier == "duplicate":
        for i in [0, 1, 3, 4]:
            proj[i] = []
        proj[2] *= 3
    elif barrier == "epoch":
        for i in proj:
            proj[i][0]["epoch"] = str(i)
    elif barrier == "ambiguous":
        trace[2]["fused"].append({"color": "blue", "pos": [4, 2], "has_main_box": True})
    elif barrier == "no_main":
        trace[2]["fused"][0]["has_main_box"] = False
    elif barrier == "unbracketed":
        base["frames"][4]["robots"] = []
    elif barrier == "conflict":
        packet["reads"][2]["text"] = "321"
        args[3]["321"] = "blue"
    r = camera.recover(*args)
    assert not r["projection"]["replaced_panel"]
    assert r["frames"][2]["robots"] == base["frames"][2]["robots"]


def test_keep_identity_only_for_conflicting_uncertain_neighbor():
    base = fixture()[0]
    base["frames"][1]["robots"] = [row("panel/1", 3.6)]
    proposal = dict(row("fused/0", 5.2), position_evidence={"camera": "left"})
    assert not camera.reconcile(base, {(2, "123"): proposal}, 10)["projection"][
        "replaced_panel"
    ]
    out = camera.reconcile(
        base, {(2, "123"): proposal}, 10, {(1, "123"): {"camera": "left", "ref": 1}}
    )
    assert out["frames"][1]["robots"] == []
    assert out["projection"]["identity_only"][0]["ref"] == 1
    assert out["frames"][2]["robots"] == [proposal]
