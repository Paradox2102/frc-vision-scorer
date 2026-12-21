"""Cross-view calibration of an overhead ``main`` camera from already-calibrated
corner cameras using synchronized robot-bumper detections.

Used as a fallback when ``main`` cannot decode AprilTags directly (e.g. wide-angle
or cropped overhead broadcast strips where tags are <10 px wide, such as Champs
Curie 2024 CRESCENDO and 2023 CHARGED UP).

Pipeline:
1. Sample synchronized frames across the match for ``main`` and each calibrated
   corner view (``corner_left``, ``corner_right``).
2. Detect red/blue robot bumpers in every view (filtering out overlay ``masks``),
   and project corner bumper bottoms ``(cx, y2)`` onto the field carpet
   ``z = z_bumper_m`` using the corner cameras' calibrations.
3. Pass 1 (bootstrap): try both sideline orders, matching each projected
   robot's field X to a main image half. Use unambiguous same-alliance pairs
   and keep the better supported initial fisheye pose.
4. Pass 2 (all-frame refinement): project every corner robot into ``main`` using
   the Pass-1 pose, match the closest same-alliance detection within 25 px, and
   refine the 1-parameter fisheye model (``k1 in [0.0, 0.18]``, centered ``pp_x``,
   bounded ``pp_y``) with robust soft-L1 loss.
5. Validate pose plausibility, field coverage span, reprojection error, and
   round-trip carpet agreement with the corner cameras.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from scipy.optimize import least_squares

from web.field.camera_orientation import open_capture
from web.field import auto_calibrate as ac
from web.field.calibration import CameraCalibration, CalibrationError, pose_plausibility
from web.field.field_model import FieldModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CROSSVIEW_METHOD = "crossview_robots"

DEFAULT_BUMPER_WEIGHTS_CANDIDATES = (
    PROJECT_ROOT / "runs/train/frc_bumpers_equipment_hardneg/weights/best.pt",
    PROJECT_ROOT / "runs/train/frc_bumpers/weights/best.pt",
)


@dataclass(frozen=True)
class BumperDet:
    """Single bumper detection in crop-local pixel coordinates."""
    alliance: str          # "blue" or "red"
    cx: float              # horizontal center (px)
    by: float              # bottom edge y2 (px) — sits near floor z ~ 0.05 m
    conf: float = 1.0


@dataclass
class CrossViewFit:
    calibration: CameraCalibration
    n_pass1: int
    n_matched: int
    n_inliers: int
    median_px: float
    rms_px: float
    median_ground_m: float
    x_span_m: float
    y_span_m: float
    corners_used: list[str]
    y_side: str            # "near" (y < 0) or "far" (y > W)


def default_bumper_weights() -> Optional[Path]:
    env = os.environ.get("FRC_BUMPER_MODEL", "").strip()
    if env:
        p = Path(env)
        if p.is_file():
            return p
    for p in DEFAULT_BUMPER_WEIGHTS_CANDIDATES:
        if p.is_file():
            return p
    return None


def make_yolo_bumper_detector(
    weights: Optional[Path] = None,
    conf: float = 0.45,
) -> Callable[[list[np.ndarray]], list[list[BumperDet]]]:
    """Build a batched YOLO bumper detector returning ``list[list[BumperDet]]``."""
    w = weights or default_bumper_weights()
    if w is None or not Path(w).is_file():
        raise CalibrationError(
            "bumper detector weights not found (set FRC_BUMPER_MODEL or train frc_bumpers)"
        )
    from ultralytics import YOLO
    model = YOLO(str(w))

    def _detect(frames: list[np.ndarray]) -> list[list[BumperDet]]:
        if not frames:
            return []
        res = model.predict(frames, conf=conf, verbose=False)
        out: list[list[BumperDet]] = []
        for r in res:
            items: list[BumperDet] = []
            names = r.names
            if r.boxes is not None and len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy()
                cls = r.boxes.cls.cpu().numpy().astype(int)
                cfs = r.boxes.conf.cpu().numpy()
                for (x1, _y1, x2, y2), c, cf in zip(xyxy, cls, cfs):
                    cname = str(names[int(c)]).lower()
                    alliance = "blue" if "blue" in cname else "red" if "red" in cname else ""
                    if not alliance:
                        continue
                    items.append(BumperDet(
                        alliance=alliance,
                        cx=float(0.5 * (x1 + x2)),
                        by=float(y2),
                        conf=float(cf),
                    ))
            out.append(items)
        return out

    return _detect


def _in_any_mask(u: float, v: float, masks: Sequence[Sequence[int]], pad: float = 4.0) -> bool:
    for m in masks or ():
        x, y, w, h = m
        if (x - pad) <= u <= (x + w + pad) and (y - pad) <= v <= (y + h + pad):
            return True
    return False


def _drop_stationary_dets(
    per_frame: list[list[BumperDet]],
    radius_px: float = 10.0,
    min_frac: float = 0.25,
) -> list[list[BumperDet]]:
    """Remove static false positives (scoreboard graphics, field banners,
    painted subwoofers) that trigger YOLO at the exact same pixel across many
    frames. Real robots move during a match."""
    n = len(per_frame)
    if n < 12:
        return per_frame
    min_hits = max(6, int(math.ceil(n * min_frac)))
    # Bin detections on a coarse grid and count distinct frames hitting each cell.
    cell = max(4.0, radius_px)
    frame_hits: dict[tuple[str, int, int], set[int]] = {}
    for fi, dets in enumerate(per_frame):
        for d in dets:
            gx, gy = int(round(d.cx / cell)), int(round(d.by / cell))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    frame_hits.setdefault((d.alliance, gx + dx, gy + dy), set()).add(fi)
    static_cells = {k for k, s in frame_hits.items() if len(s) >= min_hits}
    if not static_cells:
        return per_frame
    cleaned: list[list[BumperDet]] = []
    for dets in per_frame:
        cleaned.append([
            d for d in dets
            if (d.alliance, int(round(d.cx / cell)), int(round(d.by / cell))) not in static_cells
        ])
    return cleaned


def main_overhead_plausibility(cal: CameraCalibration, fm: FieldModel) -> Optional[str]:
    """Stricter plausibility check specifically for a broadcast overhead ``main``
    camera: must sit near midfield horizontally, elevated >= 1.8 m, set back at
    least 2.5 m outside a sideline, and frame most of the field width."""
    why = pose_plausibility(cal, fm=fm)
    if why is not None:
        return why
    L, W = fm.length_m, fm.width_m
    cx, cy, cz = [float(v) for v in cal.camera_center]
    if not (0.25 * L <= cx <= 0.75 * L):
        return f"main camera x={cx:.2f} m not near midfield ([{0.25*L:.1f}, {0.75*L:.1f}])"
    if -2.5 < cy < W + 2.5:
        return f"main camera y={cy:.2f} m too close to sideline"
    if cz < 1.8:
        return f"main camera z={cz:.2f} m too low for overhead view"
    # Field corners should span at least 60% of the main image width
    corners3d = np.array([
        [0.0, 0.0, 0.0], [L, 0.0, 0.0], [L, W, 0.0], [0.0, W, 0.0],
    ], float)
    uv, ok = cal.project_checked(corners3d, margin_px=float(cal.image_size[0]) * 0.15)
    if int(ok.sum()) < 3:
        return "fewer than 3 field corners project into main frame"
    u_span = float(uv[ok, 0].max() - uv[ok, 0].min())
    if u_span < cal.image_size[0] * 0.60:
        return f"projected field spans only {u_span:.0f}/{cal.image_size[0]} px"
    return None


def _project_fisheye(obj: np.ndarray, rvec: np.ndarray, tvec: np.ndarray,
                     K: np.ndarray, D: np.ndarray) -> np.ndarray:
    pts, _ = cv2.fisheye.projectPoints(
        obj.reshape(-1, 1, 3), rvec, tvec, K, D.reshape(4, 1)
    )
    return pts.reshape(-1, 2)


def _initial_extrinsics(L: float, W: float, y_side: float) -> tuple[np.ndarray, np.ndarray]:
    eye0 = np.array([L / 2.0, -7.0 if y_side < 0 else W + 7.0, 4.0], float)
    tgt0 = np.array([L / 2.0, W / 2.0, 0.3], float)
    fwd = tgt0 - eye0
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    R0 = np.stack([right, -up, fwd])
    rv0, _ = cv2.Rodrigues(R0)
    tv0 = (-R0 @ eye0).reshape(3, 1)
    return rv0, tv0


def fit_main_fisheye_from_ground(
    obj_xy: np.ndarray,
    img_uv: np.ndarray,
    image_size: tuple[int, int],
    fm: FieldModel,
    *,
    z_plane: float = 0.05,
    strict_bounds: bool = True,
    inlier_thresh_px: float = 18.0,
    min_inliers: int = 12,
) -> Optional[tuple[CameraCalibration, np.ndarray, np.ndarray, str]]:
    """Fit a physically bounded 1-parameter fisheye overhead camera from
    ``(X, Y, z_plane) <-> (u, v)`` carpet correspondences.

    Returns ``(cal, inlier_mask, per_point_err_px, y_side_label)`` or ``None``.
    """
    obj_xy = np.asarray(obj_xy, float).reshape(-1, 2)
    img = np.asarray(img_uv, float).reshape(-1, 2)
    if len(obj_xy) < min_inliers:
        return None
    w, h = int(image_size[0]), int(image_size[1])
    L, W = fm.length_m, fm.width_m
    obj = np.column_stack([obj_xy[:, 0], obj_xy[:, 1], np.full(len(obj_xy), z_plane)])

    # Decide which sideline (y < 0 vs y > W) the overhead camera sits on.
    # Positive corr(X, u) means Blue (X=0) is on the left -> camera at y < 0.
    # Negative corr(X, u) means Red (X=L) is on the left -> camera at y > W.
    std_x = float(np.std(obj[:, 0]))
    std_u = float(np.std(img[:, 0]))
    if std_x > 1e-6 and std_u > 1e-6:
        corr_xu = float(np.corrcoef(obj[:, 0], img[:, 0])[0, 1])
    else:
        corr_xu = 0.0
    if abs(corr_xu) >= 0.2:
        y_sides = (-1.0,) if corr_xu > 0 else (1.0,)
    else:
        y_sides = (-1.0, 1.0)

    if strict_bounds:
        # Broadcast overhead strips are horizontally centered; fisheye k1 in
        # [0.0, 0.18] spans equidistant fisheye (k1=0) through mild barrel
        # broadcast lenses without folding or over-flaring edges.
        ppx_lo, ppx_hi = w * 0.48, w * 0.52
        ppy_lo, ppy_hi = h * 0.30, h * 0.88
        k1_lo, k1_hi = 0.0, 0.18
    else:
        ppx_lo, ppx_hi = w * 0.42, w * 0.58
        ppy_lo, ppy_hi = h * 0.15, h * 0.90
        k1_lo, k1_hi = -0.10, 0.25

    lb = np.array([-4.0, -4.0, -4.0, -40.0, -40.0, -40.0,
                   np.log(w * 0.28), ppx_lo, ppy_lo, k1_lo], float)
    ub = np.array([ 4.0,  4.0,  4.0,  40.0,  40.0,  40.0,
                   np.log(w * 1.45), ppx_hi, ppy_hi, k1_hi], float)

    def unpack(p: np.ndarray):
        f = float(np.exp(p[6]))
        K = np.array([[f, 0.0, p[7]], [0.0, f, p[8]], [0.0, 0.0, 1.0]], float)
        D = np.array([p[9], 0.0, 0.0, 0.0], float)
        return K, D, p[0:3].reshape(3, 1), p[3:6].reshape(3, 1)

    def resid(p: np.ndarray, o: np.ndarray, i: np.ndarray) -> np.ndarray:
        K, D, rv, tv = unpack(p)
        return (_project_fisheye(o, rv, tv, K, D) - i).ravel()

    best = None
    best_score = None
    for y_side in y_sides:
        rv0, tv0 = _initial_extrinsics(L, W, y_side)
        for f_mult in (0.35, 0.52, 0.72, 0.98):
            p0 = np.array([
                *rv0.ravel(), *tv0.ravel(),
                np.log(w * f_mult), w * 0.5, h * 0.62, 0.08,
            ], float)
            p0 = np.clip(p0, lb + 1e-4, ub - 1e-4)
            res = least_squares(
                resid, p0, bounds=(lb, ub), args=(obj, img),
                loss="cauchy", f_scale=15.0, max_nfev=600,
            )
            K, D, rv, tv = unpack(res.x)
            errs = np.linalg.norm(_project_fisheye(obj, rv, tv, K, D) - img, axis=1)
            inl = errs < max(inlier_thresh_px + 6.0, 24.0)
            if int(inl.sum()) < min_inliers:
                continue
            res2 = least_squares(
                resid, res.x, bounds=(lb, ub), args=(obj[inl], img[inl]),
                loss="soft_l1", f_scale=3.0, max_nfev=900,
            )
            K, D, rv, tv = unpack(res2.x)
            errs = np.linalg.norm(_project_fisheye(obj, rv, tv, K, D) - img, axis=1)
            inl2 = errs < inlier_thresh_px
            if int(inl2.sum()) < min_inliers:
                continue
            rms = float(np.sqrt(np.mean(errs[inl2] ** 2)))
            cal = CameraCalibration(
                mode="fisheye",
                K=K,
                D=D,
                rvec=rv,
                tvec=tv,
                image_size=(w, h),
                crop_region=(0, 0, w, h),
                field_season=fm.season,
                rms_error=rms,
            )
            if main_overhead_plausibility(cal, fm=fm) is not None:
                continue
            score = (int(inl2.sum()), -float(np.median(errs[inl2])))
            if best_score is None or score > best_score:
                best_score = score
                best = (cal, inl2, errs, "near" if y_side < 0 else "far")
    return best


def solve_main_from_detections(
    main_dets: Sequence[Sequence[BumperDet]],
    corner_dets: dict[str, Sequence[Sequence[BumperDet]]],
    corner_cals: dict[str, CameraCalibration],
    main_size: tuple[int, int],
    fm: FieldModel,
    *,
    main_masks: Sequence[Sequence[int]] = (),
    corner_masks: Optional[dict[str, Sequence[Sequence[int]]]] = None,
    z_bumper_m: float = 0.05,
    max_corner_range_m: float = 14.5,
    pass2_match_px: float = 25.0,
) -> CrossViewFit:
    """Solve ``main`` camera calibration purely from synchronized per-frame
    bumper detections and calibrated corner cameras."""
    if not corner_cals:
        raise CalibrationError("cross-view calibration needs at least one calibrated corner camera")
    corner_masks = corner_masks or {}
    wm, hm = int(main_size[0]), int(main_size[1])
    L, W = fm.length_m, fm.width_m
    n_frames = len(main_dets)
    if n_frames == 0:
        raise CalibrationError("no synchronized frames available for cross-view calibration")

    cam_names = sorted(corner_cals)
    cam_centers = {c: corner_cals[c].camera_center for c in cam_names}

    # Drop stationary false positives (scoreboard bars, painted subwoofers, etc.)
    clean_main = _drop_stationary_dets([
        [d for d in main_dets[fi] if not _in_any_mask(d.cx, d.by, main_masks)]
        for fi in range(n_frames)
    ])
    clean_corners: dict[str, list[list[BumperDet]]] = {}
    for cam in cam_names:
        masks_c = corner_masks.get(cam) or ()
        clean_corners[cam] = _drop_stationary_dets([
            [d for d in corner_dets[cam][fi] if not _in_any_mask(d.cx, d.by, masks_c)]
            for fi in range(n_frames)
        ])

    # Project corner detections onto carpet z = z_bumper_m.
    per_frame_main: list[list[BumperDet]] = clean_main
    per_frame_corner: list[dict[str, list[tuple[str, float, float]]]] = []

    for fi in range(n_frames):
        c_dict: dict[str, list[tuple[str, float, float]]] = {}
        for cam in cam_names:
            cal_c = corner_cals[cam]
            center_c = cam_centers[cam]
            pts: list[tuple[str, float, float]] = []
            for d in clean_corners[cam][fi]:
                xy = cal_c.image_to_field((d.cx, d.by), z=z_bumper_m)
                if xy is None:
                    continue
                x, y = float(xy[0]), float(xy[1])
                if not (0.25 <= x <= L - 0.25 and 0.25 <= y <= W - 0.25):
                    continue
                dist = float(np.linalg.norm(np.array([x, y, z_bumper_m]) - center_c))
                if dist > max_corner_range_m:
                    continue
                pts.append((d.alliance, x, y))
            c_dict[cam] = pts
        per_frame_corner.append(c_dict)

    # Pass 1: the broadcast may put either corner anywhere. Try each main
    # camera sideline, assigning the image half from each robot's field X.
    # Select by geometric support, independent of panel names and ordering.
    best = None
    most_pairs = 0
    for blue_left in (True, False):
        xy, uv = [], []
        for dm, c_dict in zip(per_frame_main, per_frame_corner):
            for points in c_dict.values():
                for alliance in ("blue", "red"):
                    same = [p for p in points if p[0] == alliance]
                    if len(same) != 1:
                        continue
                    _, x, y = same[0]
                    left = (x < L / 2) == blue_left
                    candidates = [d for d in dm if d.alliance == alliance and
                                  (d.cx <= wm * 0.56 if left else d.cx >= wm * 0.44)]
                    if len(candidates) == 1:
                        xy.append((x, y))
                        uv.append((candidates[0].cx, candidates[0].by))
        most_pairs = max(most_pairs, len(xy))
        if len(xy) < 12:
            continue
        fit = fit_main_fisheye_from_ground(
            np.array(xy, float), np.array(uv, float), (wm, hm), fm,
            z_plane=z_bumper_m, strict_bounds=False, inlier_thresh_px=22.0, min_inliers=12,
        )
        if fit is not None:
            cal, inliers, errors, _ = fit
            score = (int(inliers.sum()), -float(np.median(errors[inliers])))
            if best is None or score > best[0]:
                best = score, cal, len(xy)
    if most_pairs < 12:
        raise CalibrationError(
            f"cross-view bootstrap found only {most_pairs} unambiguous robot pairs (need >= 12)"
        )
    if best is None:
        raise CalibrationError(f"cross-view Pass-1 pose failed on up to {most_pairs} robot pairs")
    _, cal1, n_pass1 = best

    # Pass 2: associate ALL frames' corner robots with main detections within pass2_match_px.
    p2_xy: list[list[float]] = []
    p2_uv: list[list[float]] = []
    for dm, c_dict in zip(per_frame_main, per_frame_corner):
        if not dm:
            continue
        for cam in cam_names:
            for alliance, x, y in c_dict[cam]:
                uv_pred, ok_p = cal1.project_checked(
                    np.array([[x, y, z_bumper_m]]), margin_px=20.0
                )
                if not ok_p[0]:
                    continue
                cands = [d for d in dm if d.alliance == alliance]
                if not cands:
                    continue
                dists = [
                    math.hypot(d.cx - float(uv_pred[0, 0]), d.by - float(uv_pred[0, 1]))
                    for d in cands
                ]
                j = int(np.argmin(dists))
                if dists[j] < pass2_match_px:
                    p2_xy.append([x, y])
                    p2_uv.append([cands[j].cx, cands[j].by])

    if len(p2_xy) < 15:
        raise CalibrationError(
            f"cross-view Pass-2 matched only {len(p2_xy)} robot observations (need >= 15)"
        )

    xy2 = np.array(p2_xy, float)
    uv2 = np.array(p2_uv, float)
    fit2 = fit_main_fisheye_from_ground(
        xy2, uv2, (wm, hm), fm,
        z_plane=z_bumper_m, strict_bounds=True, inlier_thresh_px=18.0, min_inliers=15,
    )
    if fit2 is None:
        raise CalibrationError(
            f"cross-view Pass-2 fit failed on {len(p2_xy)} matched robot observations"
        )
    cal2, inl2, errs2, y_side = fit2
    inl_xy = xy2[inl2]
    inl_uv = uv2[inl2]
    inl_errs = errs2[inl2]

    # Round-trip carpet agreement: project main inlier detections back to z_bumper_m
    ground_errs = []
    for (x, y), (u, v) in zip(inl_xy, inl_uv):
        g = cal2.image_to_field((float(u), float(v)), z=z_bumper_m)
        if g is not None:
            ground_errs.append(math.hypot(float(g[0]) - float(x), float(g[1]) - float(y)))
    med_ground_m = float(np.median(ground_errs)) if ground_errs else float("inf")

    return CrossViewFit(
        calibration=cal2,
        n_pass1=n_pass1,
        n_matched=len(p2_xy),
        n_inliers=int(inl2.sum()),
        median_px=float(np.median(inl_errs)),
        rms_px=float(cal2.rms_error),
        median_ground_m=med_ground_m,
        x_span_m=float(inl_xy[:, 0].max() - inl_xy[:, 0].min()),
        y_span_m=float(inl_xy[:, 1].max() - inl_xy[:, 1].min()),
        corners_used=cam_names,
        y_side=y_side,
    )


def sample_synced_crops(
    video: str | Path,
    crops: dict[str, tuple[int, int, int, int]],
    window: tuple[float, float] = (10.0, 155.0),
    n_frames: int = 90,
) -> tuple[dict[str, list[np.ndarray]], Optional[np.ndarray]]:
    """Sample ``n_frames`` synchronized crops across ``window`` from ``video``.
    Also returns a middle-of-window ``main`` frame (if ``"main"`` in ``crops``)
    for rendering a wireframe preview."""
    cap = open_capture(video)
    if not cap.isOpened():
        raise CalibrationError(f"cannot open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = n_tot / fps if fps > 0 and n_tot > 0 else window[1]
    t_lo = max(0.0, float(window[0]))
    t_hi = min(float(window[1]), max(t_lo + 5.0, dur - 4.0))
    times = np.linspace(t_lo, t_hi, max(12, int(n_frames)))

    out: dict[str, list[np.ndarray]] = {cam: [] for cam in crops}
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(float(t) * fps)))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        for cam, (x, y, w, h) in crops.items():
            out[cam].append(frame[y:y + h, x:x + w].copy())
    cap.release()

    preview_frame = None
    if "main" in out and out["main"]:
        preview_frame = out["main"][len(out["main"]) // 2].copy()
    return out, preview_frame


def calibrate_main_from_corners(
    video: str | Path,
    main_crop: tuple[int, int, int, int],
    corners: dict[str, dict],
    fm: FieldModel,
    *,
    main_masks: Sequence[Sequence[int]] = (),
    window: tuple[float, float] = (10.0, 155.0),
    n_frames: int = 90,
    detector: Optional[Callable[[list[np.ndarray]], list[list[BumperDet]]]] = None,
    match_key: Optional[str] = None,
    min_inliers: int = 20,
    max_median_px: float = 12.0,
    max_median_ground_m: float = 0.45,
    min_x_span_m: float = 6.0,
    min_y_span_m: float = 2.5,
) -> ac.AutoCalibResult:
    """Calibrate ``main`` from calibrated corner cameras on ``video`` and return
    a standard ``auto_calibrate.AutoCalibResult`` (``status="ready"`` only when
    all quality gates pass)."""
    if not corners:
        raise CalibrationError("no calibrated corner cameras available for cross-view main solve")
    det_fn = detector or make_yolo_bumper_detector()

    crops: dict[str, tuple[int, int, int, int]] = {"main": tuple(int(v) for v in main_crop)}
    corner_cals: dict[str, CameraCalibration] = {}
    corner_masks: dict[str, Sequence[Sequence[int]]] = {}
    for cam, info in corners.items():
        crops[cam] = tuple(int(v) for v in info["crop"])
        corner_cals[cam] = info["calibration"]
        corner_masks[cam] = info.get("masks") or ()

    sampled, preview_frame = sample_synced_crops(video, crops, window=window, n_frames=n_frames)
    main_frames = sampled["main"]
    if len(main_frames) < 10:
        raise CalibrationError(f"sampled only {len(main_frames)} frames from {video}")

    main_dets = det_fn(main_frames)
    corner_dets = {cam: det_fn(sampled[cam]) for cam in corner_cals}
    wm, hm = int(main_crop[2]), int(main_crop[3])

    fit = solve_main_from_detections(
        main_dets, corner_dets, corner_cals, (wm, hm), fm,
        main_masks=main_masks, corner_masks=corner_masks,
    )

    # Gate checks
    fails = []
    why_plaus = main_overhead_plausibility(fit.calibration, fm=fm)
    if why_plaus is not None:
        fails.append(f"implausible pose ({why_plaus})")
    if fit.n_inliers < min_inliers:
        fails.append(f"only {fit.n_inliers} inliers (< {min_inliers})")
    if fit.median_px > max_median_px:
        fails.append(f"median reprojection {fit.median_px:.1f} px (> {max_median_px:.1f} px)")
    if fit.median_ground_m > max_median_ground_m:
        fails.append(f"median ground agreement {fit.median_ground_m:.2f} m (> {max_median_ground_m:.2f} m)")
    if fit.x_span_m < min_x_span_m or fit.y_span_m < min_y_span_m:
        fails.append(f"narrow robot coverage {fit.x_span_m:.1f}x{fit.y_span_m:.1f} m")

    lead = (
        f"cross-view from {', '.join(fit.corners_used)} "
        f"({fit.n_inliers}/{fit.n_matched} synced robots, "
        f"{fit.median_px:.1f} px / {fit.median_ground_m:.2f} m median, "
        f"{fit.x_span_m:.1f}x{fit.y_span_m:.1f} m span, {fit.y_side} side)"
    )
    if fails:
        status = "failed"
        reason = f"{lead}: REJECTED ({'; '.join(fails)})"
    else:
        status = "ready"
        reason = f"{lead} — check the overlay, then confirm"

    metrics = {
        "n_tags": 0,
        "rms_px": round(fit.rms_px, 2),
        "val_best_m": round(fit.median_ground_m, 3),
        "val_median_m": round(fit.median_ground_m, 3),
        "val_frames": len(main_frames),
        "crossview_inliers": fit.n_inliers,
        "crossview_matched": fit.n_matched,
        "crossview_median_px": round(fit.median_px, 2),
        "crossview_x_span_m": round(fit.x_span_m, 2),
        "crossview_y_span_m": round(fit.y_span_m, 2),
        "crossview_corners": fit.corners_used,
    }
    rec = ac.new_record(
        status,
        reason,
        method=CROSSVIEW_METHOD,
        match_key=match_key,
        calibration=fit.calibration.to_json(),
        metrics=metrics,
        crop=[int(v) for v in main_crop],
    )

    overlay = None
    if preview_frame is not None:
        overlay = ac.render_overlay(
            preview_frame, fit.calibration, fm, {}, [], main_masks
        )
    return ac.AutoCalibResult(
        record=rec,
        calibration=fit.calibration,
        overlay=overlay,
        median=preview_frame,
    )
