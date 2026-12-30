"""Small, model-free checks for the offline square-robot heading study."""

import hashlib
import json

import numpy as np
import pytest

from scripts.heading.decoder import anchored, error, nearest_front, smooth
from scripts.heading.evaluate import (
    first_anchor,
    gap_masks,
    main_support,
    metrics,
    reference_offset,
)
from scripts.heading.prepare import aligned_truth, crops, replay_positions
from web.field.ground_truth import video_fingerprint


def test_heading_uses_matching_30_hz_truth(tmp_path):
    pose = {"schema": "manta-broadcast-v1"}
    image = {"schema": "manta-image-truth-v1"}
    (tmp_path / "truth-1080p30.json").write_text(json.dumps(pose))
    (tmp_path / "image-truth-1080p60.json").write_text(json.dumps(image))
    with pytest.raises(FileNotFoundError):
        aligned_truth(tmp_path)
    visibility = tmp_path / "image-truth-1080p30.json"
    visibility.write_text(json.dumps(image))
    assert aligned_truth(tmp_path) == (pose, image)
    visibility.write_text(json.dumps(pose))
    with pytest.raises(ValueError, match="schema"):
        aligned_truth(tmp_path)


def test_four_sides_have_the_same_axis_but_distinct_headings():
    truth = np.deg2rad(13)
    choices = truth + np.arange(4) * np.pi / 2
    np.testing.assert_allclose(error(choices, truth, 4), 0, atol=1e-12)
    np.testing.assert_allclose(
        error(nearest_front(truth, choices), choices), 0, atol=1e-12
    )
    assert np.rad2deg(error(np.deg2rad(359), np.deg2rad(1))) == pytest.approx(2)


def test_anchor_crosses_wrap_but_can_slip_after_occlusion():
    yaw = np.deg2rad([350, 385, 420, 455, 490])
    phase = np.angle(np.exp(4j * yaw)) / 4
    np.testing.assert_allclose(error(anchored(phase, yaw[0]), yaw), 0, atol=1e-12)
    keep = np.array([True, False, True, True, True])[:, None]
    est = first_anchor(phase[:, None], yaw[:, None], keep)
    assert np.isnan(est[1, 0])
    np.testing.assert_allclose(error(est[2:, 0], yaw[2:]), np.pi / 2)


def test_no_directed_confidence_from_symmetric_inputs():
    # A square and a rectangle with distinguishable long and short sides.
    for orders in ([0, 0, 1], [0, 1, 1]):
        moments = np.broadcast_to(np.array(orders), (50, 2, 3))
        _, strength = smooth(moments)
        assert strength.max() < 1e-10


def test_directional_cue_recovers_branch_after_gap():
    angle = np.deg2rad([178] * 12 + [0] * 12 + [-92] * 12)
    moments = np.exp(1j * angle[:, None, None] * [1, 2, 4])
    moments[12:24] = 0
    est, score = smooth(moments)
    assert np.rad2deg(error(est[-1, 0], angle[-1])) < 2
    assert score[-1, 0] > 0.95
    assert score[18, 0] < score[-1, 0]


def test_missing_reports_and_branch_errors_partition_population():
    actual = np.zeros(5)
    estimates = np.deg2rad([3, 90, -90, 180, np.nan])
    row = metrics(actual, estimates)
    assert (row["total"], row["reported"], row["within15"]) == (5, 4, 1)
    assert (row["correct"], row["quarter"], row["opposite"]) == (1, 2, 1)


def test_gaps_exclude_leading_and_trailing_hidden_frames():
    visible = np.array([[0, 1], [1, 0], [0, 0], [1, 1], [0, 0]], bool)
    before, after = gap_masks(visible)
    assert np.argwhere(before).tolist() == [[0, 1], [1, 0]]
    assert np.argwhere(after).tolist() == [[3, 0], [3, 1]]


def test_heading_crops_use_rendered_principal_point_and_lens_distortion():
    from scripts.heading.prepare import project_panel

    class Camera:
        panel = (10, 20, 200, 100)
        R_cv = np.eye(3)
        t_cv = np.array([0, 0, 2])

    calibration = {
        "crop": list(Camera.panel),
        "K": [[100, 0, 95], [0, 100, 42], [0, 0, 1]],
        "D": [-0.2, 0, 0, 0, 0],
    }
    points = np.array([[[0, 0, 0], [1, 0, 0], [0, 0, -3]]])
    pixels, front = project_panel(Camera(), points, calibration)
    np.testing.assert_allclose(pixels[:2], [[105, 62], [152.5, 62]])
    assert front.tolist() == [True, True, False]


def test_camera_relative_yaw_rotates_with_view():
    class Camera:
        panel = (0, 0, 80, 80)
        centre = np.array([0, -5, 3])

        def project(self, xyz):
            return np.full((xyz.size // 3, 2), 40.0), np.ones(xyz.size // 3, bool)

    xy = np.array([[0, 0], [5, 0], [-5, 0]])
    _, bearing = crops(np.zeros((80, 80, 3), np.uint8), Camera(), xy)
    np.testing.assert_allclose(np.rad2deg(bearing), [0, -45, 45])


def test_replay_requires_matching_recording_and_exact_clock(tmp_path):
    video = tmp_path / "clip"
    video.write_bytes(b"fixture")
    info = {"fingerprint": video_fingerprint(video), "roster": {"42": "red"}}
    (tmp_path / "inputs.json").write_text(json.dumps(info))
    row = {"frame_num": 3, "robots": []}
    (tmp_path / "paths.json").write_text(json.dumps({"frames": [row]}))
    assert np.isnan(replay_positions(tmp_path, video, [42], [3])).all()
    with pytest.raises(ValueError, match="clock"):
        replay_positions(tmp_path, video, [42], [0])
    video.write_bytes(b"other")
    with pytest.raises(ValueError, match="mismatch"):
        replay_positions(tmp_path, video, [42], [3])


def test_reference_offsets_only_use_early_labels_and_preserve_quarter_turns():
    yaw = np.linspace(0, 4 * np.pi, 260)[:, None] + np.arange(4)[None]
    measured = yaw - np.arange(4) * np.pi / 2
    visible = np.ones_like(yaw, bool)
    refs = yaw.copy()
    refs[200:] = np.nan
    # One reference is wrong on every robot, but the majority still agrees.
    refs[100] += np.pi
    offsets = reference_offset(measured, refs, visible, 3)
    np.testing.assert_allclose(error(measured + offsets, yaw), 0, atol=1e-12)
    visible[:200] = False
    assert np.isnan(reference_offset(measured, yaw, visible, 1)).all()


def test_support_requires_a_nearby_main_box_in_the_matching_trace(tmp_path):
    root = tmp_path / "corner-holdout-dec20"
    inputs = root / "solved" / "2026woven116_qm116" / "inputs.json"
    trace = root / "results" / "base-2026woven116_qm116" / "trace.json"
    inputs.parent.mkdir(parents=True)
    trace.parent.mkdir(parents=True)
    main = [{"pos": [1, 1], "has_box": True}, {"pos": [3, 1], "has_box": False}]
    raw = {"main": main, "corner_left": [{"pos": [3, 1], "has_box": True}]}
    trace.write_text(json.dumps([{"frame": 3, "raw": raw}]))
    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    inputs.write_text(json.dumps({"hashes": {"trace": digest}}))
    xy = np.array([[[1.2, 1], [1.51, 1], [3, 1], [np.nan, np.nan]]])
    assert main_support(tmp_path, 116, [3], xy).tolist() == [
        [True, False, False, False]
    ]
    with pytest.raises(ValueError, match="clock"):
        main_support(tmp_path, 116, [6], xy)
    trace.write_text("[]")
    with pytest.raises(ValueError, match="trace"):
        main_support(tmp_path, 116, [3], xy)


def test_curie_checks_do_not_overlap_reference_frames_even_across_views():
    from scripts.heading.curie_refs import annotations

    rows = list(annotations())
    checks = {(q, f) for q, f, *_, role in rows if role == "check"}
    references = {(q, f) for q, f, *_, role in rows if role != "check"}
    assert checks and references and checks.isdisjoint(references)
    assert all(q == 8 for q, _ in checks)


def test_live_heading_uses_the_corner_then_expires_without_future_information():
    from scripts.heading.curie_track import follow

    vectors = np.zeros((8, 1, 3), complex)
    vectors[0, 0, 1] = 1j
    vectors[-1, 0, 0] = -1j
    yaw, source = follow(vectors)
    np.testing.assert_array_equal(source[:, 0], [2, 4, 4, 4, 4, 4, 0, 1])
    assert np.isnan(yaw[6, 0])
    np.testing.assert_allclose(yaw[:6, 0], np.pi / 2)
    assert yaw[-1, 0] == pytest.approx(-np.pi / 2)
    np.testing.assert_allclose(follow(vectors[:-1])[0], yaw[:-1], equal_nan=True)


def test_disagreeing_views_do_not_invent_a_front():
    from scripts.heading.curie_track import follow

    yaw, source = follow(np.array([[[1.0, -1.0, 0.0]]]))
    assert np.isnan(yaw[0, 0])
    assert not source[0, 0]


def test_replay_interpolates_across_zero_and_preserves_gaps():
    from scripts.heading.curie_export import upsample

    y = np.deg2rad([[358.0], [1.0], [np.nan], [42.0]])
    angles = upsample(y)
    np.testing.assert_allclose(np.rad2deg(angles[:6, 0]), [358, 359, 360, 1, 1, 1])
    assert np.isnan(angles[6:]).all()


def test_bumper_interpolation_does_not_turn_90_degrees_when_front_is_lost():
    from scripts.heading.bumper_track import complete_axes, interpolate

    yaw = np.deg2rad([[93.0], [np.nan], [183.0]])
    axes = complete_axes(yaw, np.exp(4j * np.deg2rad([[3.0]] * 3)))
    shown = interpolate(axes, np.isfinite(yaw))
    np.testing.assert_allclose(error(shown, np.deg2rad(3), 4), 0, atol=1e-8)
    assert np.isnan(yaw[1, 0])


def test_bumper_projection_has_same_corners_but_different_front_on_quarter_turn():
    from scripts.heading.bumper_style import project

    class TopDown:
        def project_checked(self, points, margin_px):
            return points[:, :2], np.ones(len(points), bool)

    base, turned = project(TopDown(), np.array([0.0, 0.0]), [0, np.pi / 2])
    np.testing.assert_allclose(np.roll(base, 1, axis=1), turned)
    np.testing.assert_allclose(base[1, :2].mean(0), [0.43, 0])
    np.testing.assert_allclose(turned[1, :2].mean(0), [0, 0.43], atol=1e-10)


@pytest.mark.parametrize("style", [1, 3])
def test_bumper_intake_cue_is_conditional_on_direction(style):
    from scripts.heading.bumper_style import GOLD, draw

    tile = np.zeros((130, 180, 3), np.uint8)
    mid = np.array([[120, 40], [140, 80], [40, 80], [60, 40]])
    rings = np.stack([mid - [0, 8], mid, mid + [0, 8]])
    neutral = draw(tile, rings, style, False, directed=False)
    shown = draw(tile, rings, style, False, directed=True)
    assert neutral.any()
    assert not (neutral == GOLD).all(axis=-1).any()
    assert (shown == GOLD).all(axis=-1).any()
    assert not tile.any()


def test_bumper_projection_scales_length_and_width_in_body_coordinates():
    from scripts.heading.bumper_style import project

    class TopDown:
        def project_checked(self, points, margin_px):
            return points[:, :2], np.ones(len(points), bool)

    mid = project(
        TopDown(), np.zeros((2, 1, 2)), [0, np.pi / 2], [0.72, 0.84], length=[0.9, 0.8]
    )[:, 1]
    np.testing.assert_allclose(mid[:, :2].mean(1), [[0.45, 0], [0, 0.40]], atol=1e-10)
    np.testing.assert_allclose(np.ptp(mid, axis=1), [[0.9, 0.72], [0.84, 0.8]])


def test_offline_heading_keeps_a_turn_across_zero_despite_a_bad_observation():
    from scripts.heading.wireframe_refine import decode

    angle = np.deg2rad(np.arange(300, 440, 10))
    observations = np.exp(1j * angle[:, None, None] * [1, 2, 4])
    observations[6] *= np.exp(0.5j * np.pi * np.array([1, 2, 4]))
    trajectory = decode(observations)[:, 0]
    assert np.rad2deg(error(trajectory, angle)).max() < 5
    assert np.all(np.diff(trajectory) > 0)
    assert np.rad2deg(np.diff(trajectory)).max() < 14


def test_short_gap_can_cross_north_but_cannot_cross_hub_or_large_pose_change():
    from scripts.heading.wireframe_refine import bridge

    mask = np.array([1] * 3 + [0] * 6 + [1] * 3, bool)
    points = np.zeros((len(mask), 2))
    angles = np.deg2rad([355] * 6 + [5] * 6)
    blocked = np.zeros_like(mask)
    assert bridge(mask, points, angles, blocked).all()
    for disallowed in (
        bridge(mask, points, angles, blocked, max_frames=5),
        bridge(mask, points, angles, ~mask),
        bridge(mask, points, np.r_[angles[:9], np.pi, 0, 0], blocked),
        bridge(
            mask,
            np.where(np.arange(len(mask))[:, None] >= 9, 2, points),
            angles,
            blocked,
        ),
    ):
        np.testing.assert_array_equal(disallowed, mask)
    np.testing.assert_array_equal(
        bridge(mask[1:], points[1:], angles[1:], blocked[1:]), mask[1:]
    )


def test_gap_filling_never_extrapolates_or_merges_two_internal_gaps():
    from scripts.heading.wireframe_refine import gaps

    assert list(gaps(np.array([0, 1, 0, 1, 1, 0, 0, 1, 0], bool))) == [(2, 3), (5, 7)]


def test_optical_turn_measurement_rejects_translation_and_preserves_sign():
    from scripts.heading.turn_flow import shear

    x = np.linspace(-24, 24, 17)
    start = np.column_stack([x, np.full_like(x, 60)])
    for delta in [0, 0.12, -0.12]:
        end = start + np.column_stack([np.full_like(x, 4), -3 - x * delta * 0.35])
        rate, weight = shear(start, end, 0.35, fabric=True)
        assert weight > 0.9
        assert rate == pytest.approx(delta, abs=1e-6)
    assert shear(start[:2], start[:2], 0.35, fabric=True) == (0, 0)


def test_turn_path_follows_fast_rotation_through_an_ambiguous_front():
    from scripts.heading.turn_track import path

    yaw = np.deg2rad(350 + np.arange(61)[:, None] * [12, -9])
    rate = np.gradient(yaw, axis=0)
    m = np.exp(1j * yaw[..., None] * [1, 2, 4])
    m[14:46, :, :2] = 0
    m[29:33] = 0
    decoded = path(m, rate / 1.75, np.ones_like(rate))
    assert np.max(np.degrees(error(yaw[2:-2], decoded[2:-2]))) < 2
    assert np.all(np.abs(np.diff(decoded, axis=0)) < np.deg2rad(14))


def test_whole_turn_requires_support_from_visible_motion():
    from scripts.heading.turn_track import pick

    curve = np.deg2rad(np.clip((np.arange(81) - 20) * 9, 0, 360))[:, None]
    orig = np.zeros_like(curve)
    rate = np.gradient(curve, axis=0)
    mask = np.ones_like(curve, bool)
    confidence = np.ones_like(rate)
    directed = pick(orig, curve, rate, confidence, mask)
    assert directed[-1, 0] - directed[0, 0] == pytest.approx(2 * np.pi)
    for speeds, vis in [(rate, ~mask), (-rate, mask), (rate * 0, mask)]:
        result = pick(orig, curve, speeds, confidence, vis)
        assert np.max(abs(result)) < 0.001


def test_turn_labels_do_not_reuse_training_samples():
    from pathlib import Path

    from scripts.heading import turn_evaluate
    from scripts.heading.curie import TEAM

    labels = Path(turn_evaluate.__file__).with_name("turn_checks.csv")
    rows = np.loadtxt(labels, skiprows=1, delimiter=",", dtype=int)
    assert len(rows) == len(set(zip(rows[:, 0], rows[:, 2])))
    assert set(rows[:, 0]) == set(TEAM)
    # Main and corner reference images from QM8 are on the 10 Hz grid.
    assert np.all(rows[:, 2] % 3)


def test_playoff_references_exclude_relabelled_or_replaced_matches():
    from scripts.heading.holdout_data import check_split, harvest

    check_split({"sf3m1": "abc"}, {"sf13m1": "def"})
    for key, digest in [("sf13m1", "abc"), ("sf3m1", "def")]:
        with pytest.raises(ValueError, match="Held-out"):
            check_split({key: digest}, {"sf13m1": "def"})
    with pytest.raises(ValueError, match="Not a reference"):
        harvest("f1m1")


def test_playoff_gallery_and_scoring_labels_are_disjoint():
    from scripts.heading.holdout_data import REF, TEAMS, TEST
    from scripts.heading.holdout_refs import rows
    from scripts.heading.holdout_report import checks

    assert set(REF).isdisjoint(TEST)
    refs = list(rows())
    assert len(refs) == len({(m, team, f) for m, team, f, _ in refs}) == 900
    for team in TEAMS:
        sources = {m for m, t, _, a in refs if t == team and a != "-"}
        assert len(sources) == 2 and sources <= REF.keys()
    for m, roster in TEST.items():
        team, _, i, angle = checks(m).T
        assert set(team) == set(roster)
        assert len(team) == len(set(zip(team, i)))
        assert set(i) <= set(range(120, 5025, 300))
        assert np.all((angle >= 0) & (angle < 360))


def test_projected_heading_uses_match_roster_camera_and_front_visibility():
    from scripts.heading.turn_evaluate import turn_errors

    class Overhead:
        def image_to_field(self, point, z):
            assert z == 0.21
            return point

    roster = (3197, 166)
    ring = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * 8
    poses = {
        "teams": roster,
        "visible": np.ones((2, 2, 1), bool),
        "directed": np.array([[True, True], [False, True]]),
        "rings": np.broadcast_to(ring, (2, 2, 1, 1, 4, 2)),
    }
    poses["visible"][1, 1, 0] = False
    bearing = np.broadcast_to(np.array([0, np.pi / 2])[None, :, None], (2, 2, 1))
    labels = np.array(
        [[166, 0, 0, 270], [3197, 0, 0, 270], [3197, 0, 1, 0], [166, 0, 1, 0]]
    )
    actual = turn_errors(poses, bearing, labels, teams=roster, main=Overhead())
    np.testing.assert_allclose(actual, [0, 90, np.nan, np.nan], atol=1e-7)
    with pytest.raises(ValueError, match="Unexpected team order"):
        turn_errors(poses, bearing, labels, teams=roster[::-1], main=Overhead())


def test_anonymous_slot_recovery_needs_unambiguous_paths():
    from scripts.heading.recover_views import associate

    xy = np.zeros((10, 3, 2))
    xy[:, :, 0] = [1, 4, 6]
    xy[5:, [1, 2]] = xy[5:, [2, 1]]
    labels = np.full(xy.shape[:2], -1, int)
    seen = np.ones_like(labels, bool)
    assert (associate(xy, labels, seen) == -1).all()
    labels[0] = [0, 1, 2]
    labels[-1] = [0, 2, 1]
    seen[2, 1] = False
    result = associate(xy, labels, seen)
    assert result[2, 1] == -1
    assert (result[4] == [0, 1, 2]).all()
    assert (result[5] == [0, 2, 1]).all()


def test_heading_recovery_requires_sustained_visible_evidence_during_turn():
    from scripts.heading.recover_overlay import confidence

    yaw = np.deg2rad(np.arange(40) * 10.0)[:, None]
    visible = np.zeros((40, 1, 3), bool)
    visible[:12, 0, 0] = True
    visible[18:, 0, 1] = True
    z = 0.6 * np.exp(1j * yaw)
    accepted = confidence(z, yaw, visible)
    np.testing.assert_array_equal(accepted, visible.any(-1))
    assert not confidence(-z, yaw, visible).any()
    assert not confidence(1j * z, yaw, visible).any()
    spike = np.zeros_like(z)
    spike[20] = z[20]
    assert not confidence(spike, yaw, visible).any()


def test_heading_reentry_handles_wrap_and_hides_large_seam_jump():
    from scripts.heading.recover_overlay import transition

    old = np.full((40, 1), np.deg2rad(358))
    available = np.ones_like(old, bool)
    available[10:30] = False
    visible = available[..., None]
    yaw, known = transition(
        old, np.full_like(old, np.deg2rad(2)), available, visible, ~available
    )
    assert known.all()
    assert np.degrees(error(yaw, 0)).max() <= 2.001
    yaw, known = transition(
        old, np.full_like(old, np.pi / 2), available, visible, ~available
    )
    assert not known[10, 0] and not known[29, 0]
    assert known[available].all()
    np.testing.assert_allclose(yaw[available], old[available])


def test_recovery_rejects_wide_painted_ramps():
    from scripts.heading.recover_track import narrow_band

    eligible = np.ones((1, 6, 1), bool)
    tiles = np.zeros((1, 6, 1, 96, 96, 3), np.uint8)
    tiles[0, :2, 0, 58:66, :, 0] = 120
    tiles[0, 1, 0, 43:77, :, 0] = 120
    tiles[0, 3:5, 0, 58:66, :] = [32, 34, 150]
    tiles[0, 4, 0, 43:77, :] = [32, 34, 150]
    assert narrow_band({"eligible": eligible}, tiles).ravel().tolist() == [
        True,
        False,
        False,
        True,
        False,
        False,
    ]


def test_reentry_timing_uses_fixed_input_grid_and_counts_unreported_cases():
    from scripts.heading.recovery_report import delay, returns

    mask = np.ones((36, 1), bool)
    mask[1:5] = False
    mask[10:15] = False
    mask[18:25] = False
    mask[26:] = False
    assert returns(mask) == [(45, 0, 5)]
    heading = np.zeros((105, 1), bool)
    assert delay(heading, 45, 0) == 30
    heading[52] = True
    assert delay(heading, 45, 0) == 7
    heading[45] = True
    assert delay(heading, 45, 0) == 0
