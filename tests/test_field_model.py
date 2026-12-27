import json
import math
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from web.field import field_model, keypoints_2026
from web.field.field_model import FieldModel


def test_loads_2026_layout():
    fm = FieldModel.load("2026-rebuilt-welded")
    assert len(fm.tags) == 32
    assert math.isclose(fm.length_m, 16.541, abs_tol=1e-3)
    assert math.isclose(fm.width_m, 8.069, abs_tol=1e-3)


def test_tag_pose_matches_known_value():
    fm = FieldModel.load("2026-rebuilt-welded")
    t = fm.tag_translation(1)
    np.testing.assert_allclose(t, [11.8779798, 7.4247756, 0.889], atol=1e-6)


def test_alliance_side_split_at_midline():
    fm = FieldModel.load("2026-rebuilt-welded")
    assert fm.alliance_side((1.0, 4.0)) == "blue"   # near x=0 (blue corner)
    assert fm.alliance_side((15.0, 4.0)) == "red"    # near far wall
    assert fm.alliance_side((fm.length_m / 2 - 0.01, 4.0)) == "blue"
    assert fm.alliance_side((fm.length_m / 2 + 0.01, 4.0)) == "red"


def test_unknown_tag_raises():
    fm = FieldModel.load("2026-rebuilt-welded")
    with pytest.raises(KeyError):
        fm.tag_translation(999)


def _centered_layout(season):
    """Re-express the checked-in legacy fixture with independent rotation math."""
    data = json.loads((field_model.DATA_DIR / f"{season}.json").read_text())
    dims = data["field"]
    turn = Rotation.from_euler("z", 180, degrees=True)
    for tag in data["tags"]:
        pose = tag["pose"]
        tr = pose["translation"]
        tr["x"] = dims["length"] / 2 - tr["x"]
        tr["y"] = dims["width"] / 2 - tr["y"]
        q = pose["rotation"]["quaternion"]
        rot = turn * Rotation.from_quat([q[k] for k in "XYZW"])
        q.update(zip("XYZW", rot.as_quat().tolist()))
    return {"program": "frc", "field-dimensions": dims, "field-tags": data["tags"]}


@pytest.mark.parametrize("legacy_keys", [False, True])
def test_refreshed_rebuilt_preserves_both_walls_and_projection(tmp_path, monkeypatch, legacy_keys):
    from tests._field_synth import truth_pinhole_camera

    season = "2026-rebuilt-welded"
    old = FieldModel.load(season)
    camera = truth_pinhole_camera()
    args = camera.K, camera.D, camera.rvec, camera.tvec, camera.image_size
    expected_uv, expected_visible = keypoints_2026.project_keypoints(*args, season=season)
    layout = _centered_layout(season)
    if legacy_keys:
        layout = {"field": layout["field-dimensions"], "tags": layout["field-tags"]}
    (tmp_path / f"{season}.json").write_text(json.dumps(layout))
    monkeypatch.setattr(field_model, "DATA_DIR", tmp_path)
    monkeypatch.setattr(keypoints_2026, "_CACHE_BY_SEASON", {})
    field = FieldModel.load(season)
    assert field.source_frame == "field-centered"
    assert field.tags.keys() == old.tags.keys()
    for tid in field.tags:
        np.testing.assert_allclose(field.tag_corners_3d(tid), old.tag_corners_3d(tid), atol=1e-12)
    for tid in (13, 14, 15, 16):
        assert field.alliance_side(field.tag_translation(tid)) == "red"
    for tid in (29, 30, 31, 32):
        assert field.alliance_side(field.tag_translation(tid)) == "blue"
    uv, visible = keypoints_2026.project_keypoints(*args, season=season)
    np.testing.assert_allclose(uv, expected_uv, atol=1e-9)
    np.testing.assert_array_equal(visible, expected_visible)


def _tag(tid, xyz, wxyz):
    return {"ID": tid, "pose": {"translation": dict(zip("xyz", xyz)),
                               "rotation": {"quaternion": dict(zip("WXYZ", wxyz))}}}


def test_centered_layout_with_tilted_tag_and_nonstandard_dimensions(tmp_path, monkeypatch):
    season = "2027-example"
    layout = {"field-dimensions": {"length": 18, "width": 10}, "field-tags": [
        _tag(42, [9, 3, 1], [0, 0, 0, 1]),  # Blue wall faces -X in WPILib 2027.
        _tag(7, [-9, -4, 2], [1, 0, 0, 0]),
        _tag(17, [1, 2, 3], [math.cos(0.2), 0, math.sin(0.2), 0]),
    ]}
    (tmp_path / f"{season}.json").write_text(json.dumps(layout))
    extra = {"keypoints": [{"name": "base", "x": 2, "y": 3, "z": 1}]}
    (tmp_path / f"{season}_extra_keypoints.json").write_text(json.dumps(extra))
    monkeypatch.setattr(field_model, "DATA_DIR", tmp_path)
    monkeypatch.setattr(keypoints_2026, "_CACHE_BY_SEASON", {})
    points = keypoints_2026.keypoints_for_season(season)
    assert [p.tag_id for p in points[:3]] == [7, 17, 42]
    assert points[0].xyz == (18, 9, 2) and points[0].normal == (-1, 0, 0)
    assert points[2].xyz == (0, 2, 1) and points[2].normal == (1, 0, 0)
    assert points[1].xyz == (8, 3, 3)
    np.testing.assert_allclose(points[1].normal, [-math.cos(0.4), 0, -math.sin(0.4)])
    assert [p.xyz for p in points[3:]] == [
        (0, 0, 0), (0, 10, 0), (18, 0, 0), (18, 10, 0),
        (9, 0, 0), (9, 10, 0), (9, 5, 0), (2, 3, 1),
    ]


def test_legacy_wall_overhang_is_not_a_frame_signal():
    field = FieldModel.load("2024-crescendo")
    assert field.source_frame == "blue-corner"
    assert field.tag_translation(7)[0] == pytest.approx(-0.0381)


def test_reject_mixed_layout_and_wrong_program(tmp_path):
    path = tmp_path / "bad.json"
    layout = _centered_layout("2026-rebuilt-welded")
    layout["field-tags"][12]["pose"]["translation"]["x"] = 16.533
    path.write_text(json.dumps(layout))
    with pytest.raises(ValueError, match="field bounds"):
        FieldModel.from_path(path)
    layout["program"] = "ftc"
    path.write_text(json.dumps(layout))
    with pytest.raises(ValueError, match="FRC"):
        FieldModel.from_path(path)
