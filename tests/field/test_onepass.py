"""One-pass engine pieces that need no GPU, video or trained weights."""

import cv2
import numpy as np
import pytest
import torch

from scripts.onepass import few_tags
from scripts.onepass.only_2026 import allowed
from web.field.field_model import FieldModel
from web.field.onepass import credit
from web.field.onepass.shots import ShotNet, rates


def test_a_volley_starts_high_and_ends_low():
    rate = np.array([0, 0.4, 0.6, 0.4, 0.3, 0.2, 0.4])
    assert credit.spells(rate).tolist() == [False, False, True, True, True, False, False]


def test_balls_are_counted_where_the_running_total_passes_each_half():
    rate, times = np.array([0.5, 0.5, 1.0, np.nan, 1.0]), np.arange(5) / 10
    assert credit.balls(rate, times, np.ones(5, bool)) == pytest.approx([0.0, 0.2, 0.4])
    assert credit.balls(rate, times, np.zeros(5, bool)) == []


def test_shot_network_ignores_cameras_that_do_not_see_the_robot():
    net = ShotNet().eval()
    z, seen = torch.randn(1, 48, 3, 128), torch.zeros(1, 48, 3)
    seen[..., 1] = 1
    with torch.no_grad():
        a = net.follow(z, seen)
        z[:, :, 0] = 100.0  # the main camera is marked unseen, so this must not matter
        b = net.follow(z, seen)
    assert torch.allclose(a, b)


def test_shot_rates_are_unknown_without_a_view():
    out = rates(ShotNet().eval(), {"254": [(3, 2, np.zeros(128, np.float32))], "2102": []}, 20, device="cpu")
    assert np.isfinite(out["254"][3]).all() and np.isnan(out["254"][4]).all() and np.isnan(out["2102"]).all()


@pytest.mark.parametrize(("name", "keep"), [
    ("hz_2026cur_qm5_f005304.jpg", True), ("aug_comb_00800_hz_2026utwv_qm1_f004956.jpg", True), ("ch_corner_right_005226_0.jpg", True),
    ("mv_2025hop_qm3_main_f00120.jpg", False), ("aug_occ_00012_mv_2025cur_qm1_main_f0.jpg", False),
    ("bumper_equip_0061_jpg.rf.7112aeb12026769e71563.jpg", False), ("rf_frc_train_358_jpg.rf.2faae.jpg", False)])
def test_only_proven_2026_pictures_train_the_generalisation_detector(name, keep):
    assert allowed(name) is keep


def test_tag_matching_recovers_a_known_camera():
    """Draw the 2025 reef end through a known lens, blur it as a broadcast does, and solve it again."""
    fm, size = FieldModel.load("2025-reefscape-welded"), (955, 435)
    R = np.array([[0, 1.0, 0], [0.30, 0, -0.954], [-0.954, 0, -0.30]])  # looks along -x and down, right-handed
    R = np.stack([np.cross(R[1], R[2]), R[1], R[2]])
    at = np.array([8.4, 4.05, 2.1])
    p = np.concatenate([[650, 5, -8, -0.25], cv2.Rodrigues(R)[0].ravel(), -R @ at])
    picture = np.full((size[1], size[0]), 120, np.uint8)
    facing = {t: c for t, (c, area) in few_tags.expected(p, fm, size).items() if area < 0}
    for tag, corners in facing.items():
        art, H = few_tags.template(tag), cv2.getPerspectiveTransform(few_tags.SQUARE, corners.astype(np.float32))
        mask = cv2.warpPerspective(np.full_like(art, 255), H, size)
        picture = np.where(mask > 127, cv2.warpPerspective(art, H, size, flags=cv2.INTER_AREA), picture)
    picture = cv2.cvtColor(cv2.GaussianBlur(picture, (0, 0), 0.6), cv2.COLOR_GRAY2BGR)
    cal, report = few_tags.solve(picture, fm)
    assert report["status"] == "ready", report
    assert np.linalg.norm(np.array(report["camera_at"]) - at) < 0.15
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    for tag, corners in facing.items():
        assert [t for t in fm.tags if few_tags.is_tag(t, corners, grey, fm.tags)] in ([tag], [])  # never another tag
    assert few_tags.is_tag(21, facing[21], grey, fm.tags) and not few_tags.is_tag(21, facing[21][[1, 0, 3, 2]], grey, fm.tags)  # nor its mirror image
