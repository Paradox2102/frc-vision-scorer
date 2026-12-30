"""Synthetic CPU checks for the independent replay experiments. No model assets."""

from copy import deepcopy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.robot_motion import (
    association,
    bridge,
    data,
    motion,
    reconnect,
    refine,
    replays,
    review,
)


def snapshot(count=22):
    frames = []
    for i in range(count):
        robots = [
            {
                "team_number": str(t + 1),
                "alliance": "blue" if t < 3 else "red",
                "slot": str(t),
                "state": "visible",
                "field_pos": [float(t * 2), 1.0],
            }
            for t in range(6)
        ]
        frames.append({"frame_num": 3 * i, "robots": robots})
    return {"summary": {"source_fps": 30.0}, "frames": frames}


def test_equivariance_and_exact_motion_endpoints():
    net = motion.MotionNet().eval()
    x = torch.arange(48, dtype=torch.float32).view(2, 2, 6, 2) / 10
    u = torch.tensor([0.4, 0.7])
    dt = torch.tensor([0.7, 1.5])
    r = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    a, link, err = net(x, dt, u)
    b, link2, err2 = net(x @ r + 4, dt, u)
    torch.testing.assert_close(b, a @ r + 4)
    torch.testing.assert_close(link, link2)
    torch.testing.assert_close(err, err2)
    for k in (0, 1):
        torch.testing.assert_close(net(x, dt, torch.full_like(u, k))[0], x[:, k, 0])


def test_heading_wraparound_and_limits():
    net = motion.MotionNet()
    for p in net.parameters():
        p.data.zero_()
    yaw = np.deg2rad(np.full((22, 3), 179.0))
    yaw[10:] = -np.deg2rad(179)
    yaw[6:11, 0] = np.nan
    yaw[6:12, 1] = np.nan
    yaw[0:2, 2] = np.nan
    yaw[6:11, 2] = np.nan
    restored = review.restore_heading(net, yaw, 10.0)
    assert np.isclose(abs(restored[8, 0]), np.pi)
    assert np.isnan(restored[:, 1:]).sum() == 13
    assert np.isfinite(restored[:, 0]).all()
    np.testing.assert_array_equal(yaw[np.isfinite(yaw)], restored[np.isfinite(yaw)])
    with pytest.raises(ValueError, match="10 Hz"):
        review.restore_heading(net, yaw, 30.0)


def test_fill_preserves_measurements_and_existing_estimates():
    source = snapshot()
    source["frames"][6]["robots"].pop(0)
    source["frames"][7]["robots"][0]["state"] = "estimated"
    copy = deepcopy(source)
    grid = replays.arrays(source)
    pos = np.array([[0.2, 1.0], [0.3, 1.0]])

    def trial(score=0.9, margin=2.0, error=0.15, samples=6, target=pos):
        return [(0, 5, 8, target, pos, score, error, margin, samples)]

    filled = bridge.apply(source, grid, trial())
    assert source == copy
    assert filled["frames"][6]["robots"][-1]["state"] == "estimated"
    assert filled["frames"][7:] == source["frames"][7:]
    for result in [
        trial(score=0.2),
        trial(error=0.72),
        trial(margin=0.1),
        trial(samples=1),
        trial(target=pos + [1.6, 0.0]),
    ]:
        assert bridge.apply(source, grid, result) == source
    adjusted = bridge.apply(source, grid, trial(), "adjust")
    assert adjusted["frames"][7]["robots"][0]["original_field_pos"] == [0.0, 1.0]
    with pytest.raises(ValueError, match="measurement"):
        bridge.apply(snapshot(), replays.arrays(snapshot()), trial())


def test_discontinuities_and_duplicate_names():
    s = snapshot()
    s["frames"][7]["robots"].pop(0)
    for f in s["frames"][8:]:
        f["frame_num"] += 300
    assert bridge.review(s, motion.MotionNet()) == s
    s["summary"]["source_fps"] = 60
    with pytest.raises(ValueError, match="10 Hz"):
        bridge.review(s, motion.MotionNet())
    s["frames"][1]["robots"].append(s["frames"][1]["robots"][0])
    with pytest.raises(ValueError, match="Conflicting"):
        replays.arrays(s)


def test_appearance_evidence_cannot_use_hidden_samples_or_answer():
    frames, _, xy, visible, seg = replays.arrays(snapshot())
    labels = np.broadcast_to(np.arange(6), visible.shape)
    i, j, t, c, answer = next(association.probes(visible, seg, labels, frames))
    ids = np.broadcast_to(np.eye(6), (len(frames), 6, 6)).copy()
    net = motion.MotionNet()
    before = association.evidence(net, xy, ids, [(i, j, t, c, answer)])
    xy[i + 1 : j] = np.nan
    ids[i + 1 : j] = np.nan
    after = association.evidence(net, xy, ids, [(i, j, t, c[::-1], None)])
    np.testing.assert_allclose(before, after[::-1], atol=1e-6)
    assert np.isfinite(after).all()


def test_open_set_allows_no_return_and_masks_padding():
    frames, _, xy, visible, seg = replays.arrays(snapshot())
    visible[6:, 0] = False
    q = list(reconnect.candidates(visible, seg, frames))
    assert q and all(t == 0 and list(c) == [1, 2] for _, _, t, c, _ in q)
    net = reconnect.Linker()
    for p in net.parameters():
        p.data.zero_()
    net.score[-1].bias.data.fill_(-1.0)
    probs, _, _ = reconnect.predict(net, motion.MotionNet(), xy, np.ones_like(xy), q)
    assert np.all(probs.argmax(1) == 3)
    assert np.all(probs[:, 2] == 0)
    frames[7:] += 9
    assert not list(reconnect.candidates(visible, seg, frames))


def test_refiner_cannot_see_across_missing_track():
    frames, _, xy, visible, _ = replays.arrays(snapshot())
    xy[10, 0] = np.nan
    visible[10, 0] = False
    net = refine.Refiner().eval()
    delta, _ = refine.predict(net, xy, visible, frames)
    xy[11:, 0, 0] += np.arange(len(xy) - 11)
    modified, _ = refine.predict(net, xy, visible, frames)
    np.testing.assert_array_equal(delta[:10, 0], modified[:10, 0])
    np.testing.assert_array_equal(delta[10, 0], [0.0, 0.0])


def test_offscreen_crop_does_not_wrap():
    img = np.zeros((80, 80, 3), np.uint8)
    assert data.square(img, (-60, 0, -35, 25)) is None
    assert data.square(img, (0, 0, 25, 25)).shape == (48, 48, 3)


def test_explicit_processing_break_between_adjacent_samples():
    s = snapshot()
    s["frames"][7]["robots"].pop(0)
    net = motion.MotionNet()
    for parameter in net.parameters():
        parameter.data.zero_()
    net.head.bias.data[4:] = torch.tensor([4.0, -4.0])
    # A stationary teammate has the same link score. Remove rivals at the
    # return frame to give the valid stationary candidate a clear margin.
    for t in (2, 1):
        s["frames"][8]["robots"].pop(t)
    result = bridge.review(s, net)
    assert result["frames"][7]["robots"][-1]["source"] == "motion_estimate"
    s["summary"]["processing_ranges"] = [[0, 21], [24, 63]]
    assert bridge.review(s, net) == s


def test_replacement_models_use_exact_fused_keys_and_preserve_names(
    tmp_path, monkeypatch
):
    from scripts.robot_motion import vision
    from web.field.hindsight import learned

    monkeypatch.setattr(learned, "MODELS", tmp_path)
    for tag, cls in [
        ("vision", vision.VisionNet),
        ("motion", motion.MotionNet),
        ("refine", refine.Refiner),
        ("linker", reconnect.Linker),
    ]:
        net = cls().eval()
        if tag != "vision":
            for p in net.parameters():
                p.data.zero_()
        if tag == "motion":
            net.head.bias.data[4:] = torch.tensor([4.0, -4.0])
        if tag == "linker":
            net.score[-1].bias.data.fill_(4.0)
        torch.save({tag: net.state_dict()}, tmp_path / (tag + ".pt"))
    monkeypatch.setattr("web.device.best_device", lambda: "cpu")
    encoder = learned.Appearance()
    vector = encoder.embed_crops([np.zeros((40, 50, 3), np.uint8)])
    assert vector.shape == (1, 64)
    s = snapshot()
    for f in s["frames"]:
        for j, r in enumerate(f["robots"]):
            r["source"] = f"fused/{j}"
    s["frames"][6]["robots"][0]["state"] = "estimated"
    s["frames"][6]["robots"][0]["source"] = None
    s["frames"][7]["robots"].pop(0)
    for j in (2, 1):
        s["frames"][8]["robots"].pop(j)
    old = deepcopy(s)
    packed = {"keys": [(0, 0), (3, 1)], "vectors": np.repeat(vector, 2, axis=0)}
    aligned = learned.align(s, packed, replays.arrays(s)[1])
    np.testing.assert_array_equal(aligned[0, 0], vector[0])
    np.testing.assert_array_equal(aligned[1, 1], vector[0])
    np.testing.assert_array_equal(aligned[1, 0], 0.0)
    result, info = learned.replace_positions(s, packed, True)
    assert info["matched_vectors"] == 2 and info["linked_estimates"] == 1
    assert result["frames"][6]["robots"][0]["source"] == "learned_interpolation"
    assert result["frames"][7]["robots"][-1]["source"] == "motion_estimate"
    assert old == s
    for f, a in zip(s["frames"], result["frames"], strict=True):
        for r, new in zip(f["robots"], a["robots"], strict=False):
            assert (r["state"], r["team_number"]) == (new["state"], new["team_number"])
            assert np.linalg.norm(np.array(r["field_pos"]) - new["field_pos"]) <= 0.35


def test_refinement_only_preserves_credit_evidence(monkeypatch):
    from web.field.hindsight import learned
    from web.field.hindsight.delivery import build

    s = snapshot()
    before = deepcopy(s)

    # Move every output 30 cm right. This would take team 1 beyond
    # the 60 cm live-slot threshold if the new positions were used.
    def correction(net, xy, visible, frames):
        step = np.zeros_like(xy)
        step[..., 0] = 0.30
        return step, np.zeros_like(visible, dtype=float)

    monkeypatch.setattr(refine, "load", lambda path: None)
    monkeypatch.setattr(refine, "predict", correction)
    out, info = learned.refine_paths(s, {"seconds": 0, "added": 0, "status": "complete"})
    assert s == before and info["refined"] == len(s["frames"]) * 6
    assert out["frames"][0]["robots"][0]["field_pos"][0] == pytest.approx(0.3)
    roster = {r["team_number"]: r["alliance"] for r in s["frames"][0]["robots"]}
    live = [
        {
            "frame_num": f["frame_num"],
            "robots": [{"slot": "B1", "alliance": "blue", "field_pos": [-0.5, 1.0]}],
        }
        for f in s["frames"]
    ]
    trace = [{"frame": f["frame_num"], "det_to_slot": {}} for f in live]

    def deliver(data):
        return build(
            live,
            [{"frame_num": 2, "slot": "B1", "alliance": "blue"}],
            data["frames"],
            trace,
            roster,
            [],
            30,
        )

    first, second = deliver(s), deliver(out)
    assert first.fuel_frames == second.fuel_frames
    assert first.events == second.events and second.events[0]["team_number"] == "1"
    assert second.frames[0]["robots"][0]["tracking_slot"] == "B1"
