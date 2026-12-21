"""Unit tests for cross-view main camera calibration from calibrated corners."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from web.field import crossview_calib as cvc
from web.field.calibration import CameraCalibration, CalibrationError
from web.field.field_model import FieldModel


def _make_camera(eye, target, f_px, size, mode="fisheye", k1=0.08, pp=None, season="2024-crescendo"):
    w, h = size
    eye = np.asarray(eye, float)
    target = np.asarray(target, float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    R = np.stack([right, -up, fwd])
    rvec, _ = cv2.Rodrigues(R)
    tvec = (-R @ eye).reshape(3, 1)
    cx, cy = pp if pp is not None else (w * 0.5, h * 0.6)
    K = np.array([[f_px, 0.0, cx], [0.0, f_px, cy], [0.0, 0.0, 1.0]], float)
    D = np.array([k1, 0.0, 0.0, 0.0], float) if mode == "fisheye" else np.array([k1, 0.0, 0.0, 0.0, 0.0], float)
    return CameraCalibration(
        mode=mode, K=K, D=D, rvec=rvec, tvec=tvec,
        image_size=(w, h), crop_region=(0, 0, w, h), field_season=season,
    )


def _synth_detections(fm, cal_main, cal_l, cal_r, seed=7, n_frames=50, noise_px=1.5):
    rng = np.random.default_rng(seed)
    L, W = fm.length_m, fm.width_m
    main_dets, l_dets, r_dets = [], [], []
    for _ in range(n_frames):
        # 2 robots on left half (1 blue, 1 red), 2 on right half (1 blue, 1 red)
        robots = [
            ("blue", rng.uniform(1.0, L * 0.45), rng.uniform(0.8, W - 0.8)),
            ("red",  rng.uniform(1.0, L * 0.45), rng.uniform(0.8, W - 0.8)),
            ("blue", rng.uniform(L * 0.55, L - 1.0), rng.uniform(0.8, W - 0.8)),
            ("red",  rng.uniform(L * 0.55, L - 1.0), rng.uniform(0.8, W - 0.8)),
        ]
        dm, dl, dr = [], [], []
        for al, x, y in robots:
            p3 = np.array([[x, y, 0.05]], float)
            for cal, dst in ((cal_main, dm), (cal_l, dl), (cal_r, dr)):
                uv, ok = cal.project_checked(p3, margin_px=-10.0)
                if ok[0]:
                    u = float(uv[0, 0] + rng.normal(0.0, noise_px))
                    v = float(uv[0, 1] + rng.normal(0.0, noise_px))
                    dst.append(cvc.BumperDet(alliance=al, cx=u, by=v, conf=0.9))
        main_dets.append(dm)
        l_dets.append(dl)
        r_dets.append(dr)
    return main_dets, {"corner_left": l_dets, "corner_right": r_dets}


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("season,eye_main,expected_side", [
    ("2024-crescendo", [8.2, -9.5, 3.8], "near"),
    ("2023-chargedup", [8.2, 13.5, 2.6], "far"),
])
def test_solve_main_from_synthetic_detections(season, eye_main, expected_side, swap):
    fm = FieldModel.load(season)
    L, W = fm.length_m, fm.width_m
    main_size = (1920, 520)
    corner_size = (950, 540)

    cal_main_gt = _make_camera(
        eye_main, [L / 2.0, W / 2.0, 0.3], f_px=900.0, size=main_size,
        mode="fisheye", k1=0.10, pp=(960.0, 320.0), season=season,
    )
    # Corner cameras match main's left/right orientation
    if expected_side == "near":
        cal_l = _make_camera([0.5, -2.5, 3.2], [5.5, W / 2.0, 0.2], 700.0, corner_size, mode="pinhole", k1=-0.05, season=season)
        cal_r = _make_camera([L - 0.5, -2.5, 3.2], [L - 5.5, W / 2.0, 0.2], 700.0, corner_size, mode="pinhole", k1=-0.05, season=season)
    else:
        cal_l = _make_camera([L - 0.5, W + 2.5, 3.2], [L - 5.5, W / 2.0, 0.2], 700.0, corner_size, mode="pinhole", k1=-0.05, season=season)
        cal_r = _make_camera([0.5, W + 2.5, 3.2], [5.5, W / 2.0, 0.2], 700.0, corner_size, mode="pinhole", k1=-0.05, season=season)

    main_dets, corner_dets = _synth_detections(fm, cal_main_gt, cal_l, cal_r, seed=42, n_frames=55, noise_px=1.5)
    # Inject a fake scoreboard false positive inside corner_left's mask to verify mask filtering
    fake_mask = [(40, 440, 200, 80)]
    for dl in corner_dets["corner_left"]:
        dl.append(cvc.BumperDet(alliance="blue", cx=140.0, by=490.0, conf=0.95))

    masks = {"corner_left": fake_mask, "corner_right": ()}
    if swap:
        cal_l, cal_r = cal_r, cal_l
        for data in (masks, corner_dets):
            data["corner_left"], data["corner_right"] = data["corner_right"], data["corner_left"]

    fit = cvc.solve_main_from_detections(
        main_dets,
        corner_dets,
        {"corner_left": cal_l, "corner_right": cal_r},
        main_size,
        fm,
        corner_masks=masks,
    )
    assert fit.y_side == expected_side
    assert fit.n_inliers >= 60
    assert fit.median_px < 4.0
    assert fit.median_ground_m < 0.15
    assert np.linalg.norm(fit.calibration.camera_center - cal_main_gt.camera_center) < 1.2


def test_solve_main_rejects_insufficient_correspondences():
    fm = FieldModel.load("2024-crescendo")
    cal_l = _make_camera([0.5, -2.5, 3.2], [5.5, 4.0, 0.2], 700.0, (950, 540), mode="pinhole", k1=-0.05)
    with pytest.raises(CalibrationError):
        cvc.solve_main_from_detections(
            [[] for _ in range(10)],
            {"corner_left": [[] for _ in range(10)]},
            {"corner_left": cal_l},
            (1920, 520),
            fm,
        )


def test_drop_stationary_dets_removes_static_false_positives_only():
    frames = []
    for i in range(40):
        # One static scoreboard hit at (120, 480) every frame, plus a moving robot
        frames.append([
            cvc.BumperDet("red", 120.0, 480.0, 0.9),
            cvc.BumperDet("red", 200.0 + i * 18.0, 250.0, 0.9),
        ])
    cleaned = cvc._drop_stationary_dets(frames)
    assert all(len(f) == 1 for f in cleaned)
    assert cleaned[0][0].cx == pytest.approx(200.0)
    assert cleaned[-1][0].cx == pytest.approx(200.0 + 39 * 18.0)


def test_main_overhead_plausibility_rejects_off_center_low_camera():
    fm = FieldModel.load("2024-crescendo")
    bad = _make_camera([3.5, -1.2, 1.0], [8.0, 4.0, 0.3], 600.0, (1920, 504))
    assert cvc.main_overhead_plausibility(bad, fm=fm) is not None
    good = _make_camera([8.2, -9.5, 3.8], [8.2, 4.0, 0.3], 1000.0, (1920, 504))
    assert cvc.main_overhead_plausibility(good, fm=fm) is None
