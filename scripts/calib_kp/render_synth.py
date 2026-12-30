"""Headless Blender Cycles-OptiX synthetic data generator for:
  1. Field Keypoint Auto-Calibration (SYNTH_SEASON selects the layout)
  2. High-ROI #1: Unified 5-class 1280px Detector (fuel_ball, robot, hub_opening,
     blue_bumper, red_bumper) — including close-range corner blockers & off-palette lighting!

Runs inside Blender 4.x/5.x headless:
    SYNTH_OUT=/workspace/synth_data SYNTH_COUNT=24000 SYNTH_SEED=42 \
      blender -b manta_qm8_3cam.blend -P scripts/calib_kp/render_synth.py

Key design details:
  - Uses the scorer’s field coordinates and keypoint order, including 2027 WPILib resources.
  - Uses the scene's saved lighting for new fields. The optional 2026 Manta setup
    cycles through 7 venue lighting presets in lighting_presets.py
    (champs_truss, gym_fluorescent, gym_dim, gym_blown, factory_sodium, arena_stadium,
    window_golden) with randomized jitter seeds + PBR carpet/surface wear.
  - Samples cameras spanning the measured real-world 10-event FRC distribution:
      * 45% main-family (scoring-table -y AND far-side +y, z 2.2-10m, hfov 44-82°)
      * 45% corner-family (all 4 corners, z 0.45-2.6m, hfov 52-86°, incl. close blockers!)
      * 10% overhead / diagonal / wide broadcast angles
  - Renders ideal pinhole with OpenCV overscan, then applies real Brown-Conrady radial
    barrel distortion (k1 in [-0.48, +0.06], k2) with cv2.remap and projects every
    keypoint & 3D bounding box through the EXACT same (K, D, rvec, tvec) model.
  - Uses Blender's BVH scene.ray_cast from camera center to every 3D landmark so occluded
    landmarks (behind Hubs, Trenches, or Robots) are marked invisible accurately.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bpy
from mathutils import Euler, Matrix, Vector

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "blender"))
# Optional isolated OpenCV install for Blender's bundled Python (see kickoff runbook).
sys.path.append(str(REPO / ".parallax-dev" / "blender-python"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

# Disable metering and HDRI downloads in the optional 2026 Manta setup.
os.environ.setdefault("LIGHT_METER", "0")
os.environ.setdefault("LIGHT_HDRI", "0")
os.environ.setdefault("LIGHT_SURFACES", "1")
os.environ.setdefault("LIGHT_CARPET", "1")

from scripts.calib_kp.blender_tags import place_apriltags  # noqa: E402
from web.field.field_model import FieldModel  # noqa: E402
from web.field.keypoints_2026 import (  # noqa: E402
    SEASON_2026, keypoint_normals_array, keypoints_3d_array, keypoints_for_season,
)

SEASON = os.environ.get("SYNTH_SEASON", SEASON_2026)
FIELD = FieldModel.load(SEASON)
FIELD_L, FIELD_W = FIELD.length_m, FIELD.width_m
SHIFT = Vector((FIELD_L / 2.0, FIELD_W / 2.0, 0.0))
FLIP_CV_TO_BL = Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))

PRESETS = [
    "champs_truss",
    "gym_fluorescent",
    "gym_dim",
    "gym_blown",
    "factory_sodium",
    "arena_stadium",
    "window_golden",
]


def log(msg: str) -> None:
    print(f"[synth] {msg}", file=sys.stderr, flush=True)


def enable_gpu_optix(sc) -> None:
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons.get("cycles")
    pref_order = (os.environ.get("SYNTH_DEVICE", "CUDA").upper(), "OPTIX", "CUDA")
    if prefs is not None:
        cp = prefs.preferences
        for dev_type in dict.fromkeys(pref_order):
            try:
                cp.compute_device_type = dev_type
                cp.get_devices()
                devs = [d for d in cp.devices if d.type == dev_type]
                if devs:
                    for d in cp.devices:
                        d.use = (d.type == dev_type)
                    sc.cycles.device = "GPU"
                    log(f"Cycles GPU enabled: {dev_type} ({[d.name for d in devs]})")
                    break
            except Exception:
                continue
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.08
    sc.cycles.use_denoising = True
    den = os.environ.get("SYNTH_DENOISER", "OPENIMAGEDENOISE" if sc.cycles.device == "GPU" and pref_order[0] == "CUDA" else "OPTIX")
    try:
        sc.cycles.denoiser = den
        if den == "OPENIMAGEDENOISE":
            sc.cycles.denoising_use_gpu = True
    except Exception:
        pass
    sc.cycles.max_bounces = 2
    sc.cycles.diffuse_bounces = 1
    sc.cycles.glossy_bounces = 1
    sc.cycles.transmission_bounces = 1
    sc.cycles.transparent_max_bounces = 3
    sc.cycles.volume_bounces = 0
    sc.render.use_persistent_data = True


def look_at_cv(cam_pos: np.ndarray, target: np.ndarray, roll_deg: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Compute OpenCV world->cam (R, t) looking from cam_pos toward target with world +Z up."""
    z_axis = target - cam_pos
    z_axis = z_axis / max(float(np.linalg.norm(z_axis)), 1e-9)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up_w)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0])
    else:
        x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)  # OpenCV +y points down!
    R = np.stack([x_axis, y_axis, z_axis], axis=0)
    if abs(roll_deg) > 1e-4:
        c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        R = Rz @ R
    t = -R @ cam_pos
    return R, t


def radial_overscan(K: np.ndarray, D: np.ndarray, w: int, h: int, margin: int = 4) -> Tuple[int, int, int, int]:
    """Pads (l, t, r, b) so the ideal pinhole render covers every pixel sampled by barrel distortion."""
    xs = np.linspace(0, w - 1, 48)
    ys = np.linspace(0, h - 1, 24)
    pts = np.concatenate([
        np.stack([xs, np.zeros_like(xs)], 1),
        np.stack([xs, np.full_like(xs, h - 1)], 1),
        np.stack([np.zeros_like(ys), ys], 1),
        np.stack([np.full_like(ys, w - 1), ys], 1),
    ]).reshape(-1, 1, 2).astype(np.float64)
    und = cv2.undistortPoints(pts, K, D, P=K).reshape(-1, 2)
    l = min(w // 2, max(0, int(math.ceil(-und[:, 0].min())) + margin))
    t = min(h // 2, max(0, int(math.ceil(-und[:, 1].min())) + margin))
    r = min(w // 2, max(0, int(math.ceil(und[:, 0].max() - (w - 1))) + margin))
    b = min(h // 2, max(0, int(math.ceil(und[:, 1].max() - (h - 1))) + margin))
    return l, t, r, b


def distort_pinhole_render(
    pinhole_bgr: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    w: int,
    h: int,
    pads: Tuple[int, int, int, int],
) -> np.ndarray:
    """Warp ideal pinhole render (with overscan pads) into the distorted (w, h) camera image."""
    l, t, _, _ = pads
    K_render = K.copy()
    K_render[0, 2] += l
    K_render[1, 2] += t
    # For each output distorted pixel (u, v), find its ideal undistorted pixel in pinhole_bgr
    us, vs = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    pts = np.stack([us.ravel(), vs.ravel()], axis=1).reshape(-1, 1, 2).astype(np.float64)
    und = cv2.undistortPoints(pts, K, D, P=K_render).reshape(h, w, 2)
    return cv2.remap(
        pinhole_bgr,
        und[:, :, 0].astype(np.float32),
        und[:, :, 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(12, 12, 14),
    )


def sample_camera(rng: random.Random, cam_family: str) -> dict:
    """Sample realistic randomized FRC broadcast camera intrinsics + pose + distortion."""
    if cam_family == "main":
        w, h = 768, 288  # ~2.67:1 matching 1920x705 / 1920x723 broadcast main panel
        side = rng.choice([-1, 1])  # scoring-table side (-y) or far side (+y)
        cx = FIELD_L / 2.0 + rng.uniform(-2.5, 2.5)
        cy = rng.uniform(-10.5, -3.5) if side < 0 else rng.uniform(FIELD_W + 3.5, FIELD_W + 14.0)
        cz = rng.uniform(2.5, 9.2)
        tx = FIELD_L / 2.0 + rng.uniform(-1.5, 1.5)
        ty = FIELD_W / 2.0 + rng.uniform(-1.2, 1.2)
        tz = rng.uniform(0.2, 1.0)
        hfov = rng.uniform(46.0, 80.0)
        k1 = rng.uniform(-0.40, 0.04) if rng.random() < 0.8 else 0.0
        roll = rng.uniform(-3.5, 3.5)
    elif cam_family in ("corner_blue", "corner_red"):
        w, h = 720, 270  # ~2.67:1 matching 937x330 / 960x377 corner panels
        is_blue = (cam_family == "corner_blue")
        near_y = rng.choice([True, False])
        cx = rng.uniform(-0.3, 1.6) if is_blue else rng.uniform(FIELD_L - 1.6, FIELD_L + 0.3)
        cy = rng.uniform(-0.6, 0.8) if near_y else rng.uniform(FIELD_W - 0.8, FIELD_W + 0.6)
        cz = rng.uniform(0.55, 2.4)
        # Aim diagonally across the alliance zone toward the hub / mid-field
        tx = (rng.uniform(3.8, 9.5) if is_blue else rng.uniform(FIELD_L - 9.5, FIELD_L - 3.8))
        ty = rng.uniform(2.5, FIELD_W - 2.5)
        tz = rng.uniform(0.3, 1.2)
        hfov = rng.uniform(54.0, 84.0)
        k1 = rng.uniform(-0.46, 0.05) if rng.random() < 0.85 else 0.0
        roll = rng.uniform(-4.5, 4.5)
    else:  # wide / diagonal / elevated broadcast
        w, h = 768, 384
        ang = rng.uniform(0, 2 * math.pi)
        rad_x = rng.uniform(6.0, 12.5)
        rad_y = rng.uniform(5.0, 11.0)
        cx = FIELD_L / 2.0 + rad_x * math.cos(ang)
        cy = FIELD_W / 2.0 + rad_y * math.sin(ang)
        cz = rng.uniform(1.8, 8.0)
        tx = FIELD_L / 2.0 + rng.uniform(-3.5, 3.5)
        ty = FIELD_W / 2.0 + rng.uniform(-2.0, 2.0)
        tz = rng.uniform(0.2, 1.2)
        hfov = rng.uniform(50.0, 85.0)
        k1 = rng.uniform(-0.35, 0.04) if rng.random() < 0.7 else 0.0
        roll = rng.uniform(-4.0, 4.0)

    fx = (w / 2.0) / math.tan(math.radians(hfov) / 2.0)
    fy = fx * rng.uniform(0.985, 1.015)
    ppx = w / 2.0 + rng.uniform(-0.04, 0.04) * w
    ppy = h / 2.0 + rng.uniform(-0.05, 0.05) * h
    K = np.array([[fx, 0.0, ppx], [0.0, fy, ppy], [0.0, 0.0, 1.0]], dtype=np.float64)
    k2 = rng.uniform(0.0, max(0.01, -0.35 * k1)) if k1 < 0 else 0.0
    D = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)
    cam_pos = np.array([cx, cy, cz], dtype=np.float64)
    target = np.array([tx, ty, tz], dtype=np.float64)
    R, t = look_at_cv(cam_pos, target, roll_deg=roll)
    rvec, _ = cv2.Rodrigues(R)
    return {
        "family": cam_family,
        "w": w, "h": h, "K": K, "D": D,
        "R": R, "rvec": rvec.reshape(3), "tvec": t.reshape(3),
        "cam_pos": cam_pos, "hfov": hfov,
    }


def set_blender_camera(sc, cam_obj, cam: dict) -> Tuple[int, int, int, int]:
    """Configure Blender camera to render ideal pinhole with overscan for cam."""
    w, h, K, D = cam["w"], cam["h"], cam["K"], cam["D"]
    pads = radial_overscan(K, D, w, h)
    l, t, r, b = pads
    W, H = w + l + r, h + t + b
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2] + l, K[1, 2] + t

    Rwc = Matrix(cam["R"].tolist()).transposed()
    pos_bl = Vector(cam["cam_pos"].tolist()) - SHIFT
    cam_obj.matrix_world = Matrix.Translation(pos_bl) @ (Rwc @ FLIP_CV_TO_BL).to_4x4()

    cd = cam_obj.data
    cd.type = "PERSP"
    cd.lens_unit = "MILLIMETERS"
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36.0
    cd.lens = float(fx * 36.0 / W)
    cd.shift_x = float((W / 2.0 - cx) / W)
    cd.shift_y = float((cy - H / 2.0) * (fx / fy) / W)
    cd.clip_start = 0.12
    cd.clip_end = 150.0

    sc.render.resolution_x = W
    sc.render.resolution_y = H
    sc.render.resolution_percentage = 100
    # Blender clamps both pixel aspects to >= 1. Preserve their ratio either way.
    sc.render.pixel_aspect_x = max(1.0, float(fy / fx))
    sc.render.pixel_aspect_y = max(1.0, float(fx / fy))
    return pads


def check_scene(sc, camera, faces):
    """Cross-check the placed meshes and carpet against OpenCV before rendering."""
    from bpy_extras.object_utils import world_to_camera_view

    bpy.context.view_layer.update()
    points, world = [], []
    for kp in keypoints_for_season(SEASON):
        if kp.kind == "tag":
            face = faces[kp.tag_id]
            normal = -face.matrix_world.to_3x3().col[1].normalized()
            if (normal - Vector(kp.normal)).length > 1e-4:
                raise ValueError(f"Wrong face normal for {kp.name}")
            # The print is deliberately 0.5 mm proud of the mounting plane.
            center = face.matrix_world.translation - normal * 0.0005
            if (center + SHIFT - Vector(kp.xyz)).length > 1e-4:
                raise ValueError(f"Wrong face position for {kp.name}")
            world.append(center)
        elif kp.kind == "carpet":
            world.append(Vector(kp.xyz) - SHIFT)
        else:
            continue
        points.append(kp.xyz)

    # Two oblique views with off-axis principal points and non-square pixels.
    # Use the same overscan and camera setup as a real render.
    worst = 0.0
    for side in (-1, 1):
        pos = np.array([FIELD_L / 2, FIELD_W / 2 + side * FIELD_L, FIELD_W])
        R, t = look_at_cv(pos, np.array([FIELD_L / 2, FIELD_W / 2, 0.0]))
        K = np.array([[950., 0., 651.], [0., 950. + side * 12, 345.], [0., 0., 1.]])
        cam = dict(w=1280, h=720, K=K, D=np.zeros(5), cam_pos=pos, R=R)
        left, top, _, _ = set_blender_camera(sc, camera, cam)
        bpy.context.view_layer.update()
        ndc = [world_to_camera_view(sc, camera, pt) for pt in world]
        uv = np.array([(p.x * sc.render.resolution_x - left,
                        (1 - p.y) * sc.render.resolution_y - top) for p in ndc])
        expected, _ = cv2.projectPoints(np.array(points), cv2.Rodrigues(R)[0], t, K, None)
        error = np.linalg.norm(uv - expected.reshape(-1, 2), axis=1).max()
        if not np.isfinite(error) or error > 0.05:
            raise ValueError(f"Blender and OpenCV disagree by {error:.4f} px")
        worst = max(worst, error)
        if os.environ.get("SYNTH_PREVIEW"):
            preview_overlay(sc, cam, side, Path(os.environ["SYNTH_PREVIEW"]))
    log(f"{SEASON} ({FIELD.source_frame}): {len(faces)} tags and 7 carpet points, "
        f"max Blender/OpenCV error {worst:.5f} px")
    for side in ("blue", "red"):
        ids = sorted(tid for tid in faces if FIELD.alliance_side(FIELD.tag_translation(tid)) == side)
        log(f"{side} half: {ids}")


def preview_overlay(sc, cam, side, directory):
    """Draw projected carpet boundaries and front-facing tags on a separate proof image."""
    directory.mkdir(parents=True, exist_ok=True)
    sc.render.image_settings.file_format = "PNG"
    sc.render.filepath = str((directory / f"view_{side}.png").resolve())
    bpy.ops.render.render(write_still=True, scene=sc.name)
    image = cv2.imread(sc.render.filepath)
    left, top, _, _ = radial_overscan(cam["K"], cam["D"], cam["w"], cam["h"])
    image = image[top:top + cam["h"], left:left + cam["w"]].copy()
    kps = keypoints_for_season(SEASON)
    xyz = keypoints_3d_array(SEASON)
    uv, _ = cv2.projectPoints(xyz, cv2.Rodrigues(cam["R"])[0], -cam["R"] @ cam["cam_pos"], cam["K"], None)
    pixels = np.rint(uv.reshape(-1, 2)).astype(np.int32)
    corners = [pixels[k.index] for k in kps if k.kind == "carpet"]
    cv2.polylines(image, [np.array(corners)[[0, 1, 3, 2]]], True, (0, 230, 255), 1, cv2.LINE_AA)
    cv2.line(image, corners[4], corners[5], (0, 230, 255), 1, cv2.LINE_AA)
    for kp, pixel in zip(kps, pixels):
        if kp.normal and np.dot(kp.normal, cam["cam_pos"] - kp.xyz) <= 0:
            continue
        color = (255, 190, 40) if FIELD.alliance_side(kp.xyz) == "blue" else (70, 80, 255)
        cv2.circle(image, pixel, 5, color, 1, cv2.LINE_AA)
        if kp.tag_id is not None:
            cv2.putText(image, str(kp.tag_id), pixel + (3, -6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, color, 1, cv2.LINE_AA)
    cv2.imwrite(str(directory / f"overlay_{side}.png"), image)


def compute_keypoint_labels(
    sc,
    depsgraph,
    cam: dict,
    pts3d: np.ndarray,
    normals: np.ndarray,
    has_n: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project all keypoints and verify line-of-sight visibility via Blender ray_cast."""
    w, h, K, D = cam["w"], cam["h"], cam["K"], cam["D"]
    R, t = cam["R"], cam["tvec"].reshape(3, 1)
    rvec = cam["rvec"].reshape(3, 1)
    cam_pos = cam["cam_pos"]

    cam_pts = (R @ pts3d.T + t).T
    depth = cam_pts[:, 2]
    uv, _ = cv2.projectPoints(pts3d, rvec, t, K, D)
    uv = uv.reshape(-1, 2)

    to_cam = cam_pos[None, :] - pts3d
    dist = np.linalg.norm(to_cam, axis=1)
    to_cam_unit = to_cam / np.maximum(dist[:, None], 1e-9)
    facing_ok = (~has_n) | (np.sum(normals * to_cam_unit, axis=1) >= 0.20)

    in_bounds = (
        np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
        & (uv[:, 0] >= 2.0) & (uv[:, 0] <= w - 3.0)
        & (uv[:, 1] >= 2.0) & (uv[:, 1] <= h - 3.0)
    )
    geom_ok = (depth >= 0.35) & facing_ok & in_bounds

    # Ray-cast occlusion test in Blender world coords
    vis = np.zeros(len(pts3d), dtype=bool)
    origin_bl = Vector(cam_pos.tolist()) - SHIFT
    for i in range(len(pts3d)):
        if not geom_ok[i]:
            continue
        # Target point pulled 3 cm toward camera so we don't hit the surface the landmark sits on
        p_w = pts3d[i] + 0.03 * to_cam_unit[i]
        target_bl = Vector(p_w.tolist()) - SHIFT
        vec = target_bl - origin_bl
        d_target = vec.length
        if d_target < 0.05:
            continue
        hit, loc, _norm, _idx, hit_obj, _mat = sc.ray_cast(depsgraph, origin_bl, vec.normalized(), distance=d_target - 0.06)
        if not hit:
            vis[i] = True
        else:
            # Allow transparent glass/polycarbonate guardrail hits? No, check material or distance
            if (loc - target_bl).length < 0.18:
                vis[i] = True
    return uv, vis


def collect_robot_and_fuel_objects() -> Tuple[List[dict], List[bpy.types.Object]]:
    """Index the 6 robots (with their child meshes & bumper meshes) and fuel balls."""
    robots = []
    for o in bpy.data.objects:
        n = o.name.lower()
        # Robot root empties live under parent 'robots' (e.g. robot_blue_3128)
        if (n.startswith("robot_blue_") or n.startswith("robot_red_")) and o.type == "EMPTY" and (o.parent is None or o.parent.name.lower() == "robots"):
            alliance = "blue" if "blue" in n else "red"
            meshes = []
            bumper_meshes = []
            stack = [o]
            while stack:
                cur = stack.pop()
                if cur.type == "MESH":
                    meshes.append(cur)
                    mat_names = " ".join(m.name.lower() for m in cur.data.materials if m)
                    if "bump" in cur.name.lower() or "bump" in mat_names or "cloth" in mat_names:
                        bumper_meshes.append(cur)
                stack.extend(cur.children)
            if meshes:
                robots.append({"root": o, "alliance": alliance, "meshes": meshes, "bumper_meshes": bumper_meshes})
    fuels = [o for o in bpy.data.objects if o.name.startswith("fuel_") and o.type == "MESH"]
    return robots, fuels


def extract_yolo_boxes(
    sc,
    depsgraph,
    cam: dict,
    robots: List[dict],
    fuels: List[bpy.types.Object],
) -> List[Tuple[int, float, float, float, float]]:
    """Project visible 3D objects to exact YOLO (cls, cx, cy, bw, bh) normalized boxes.
    Classes: 0: fuel_ball, 1: robot, 2: hub_opening, 3: blue_bumper, 4: red_bumper.
    """
    w, h, K, D = cam["w"], cam["h"], cam["K"], cam["D"]
    R, t = cam["R"], cam["tvec"].reshape(3, 1)
    rvec = cam["rvec"].reshape(3, 1)
    cam_pos = cam["cam_pos"]
    origin_bl = Vector(cam_pos.tolist()) - SHIFT
    boxes: List[Tuple[int, float, float, float, float]] = []

    def project_mesh_list(objs, min_px: float = 8.0, clip_z_range: Optional[Tuple[float, float]] = None):
        pts = []
        for ob in objs:
            mw = ob.matrix_world
            # Use 8 bounding-box corners + 6 face centers (fast & tight)
            bb = [mw @ Vector(c) for c in ob.bound_box]
            for v in bb:
                wp = np.array([v.x + SHIFT.x, v.y + SHIFT.y, v.z + SHIFT.z], dtype=np.float64)
                if clip_z_range is not None:
                    wp[2] = float(np.clip(wp[2], clip_z_range[0], clip_z_range[1]))
                pts.append(wp)
        if not pts:
            return None
        arr = np.array(pts, dtype=np.float64)
        cam_p = (R @ arr.T + t).T
        in_front = cam_p[:, 2] > 0.22
        if int(in_front.sum()) < 3:
            return None
        arr_f = arr[in_front]
        uv, _ = cv2.projectPoints(arr_f, rvec, t, K, D)
        uv = uv.reshape(-1, 2)
        x1 = float(np.clip(uv[:, 0].min(), 0, w - 1))
        y1 = float(np.clip(uv[:, 1].min(), 0, h - 1))
        x2 = float(np.clip(uv[:, 0].max(), 0, w - 1))
        y2 = float(np.clip(uv[:, 1].max(), 0, h - 1))
        if (x2 - x1) < min_px or (y2 - y1) < min_px:
            return None
        # Ray-cast center of object to confirm not completely hidden behind hub/wall
        center_w = arr_f.mean(axis=0)
        target_bl = Vector(center_w.tolist()) - SHIFT
        vec = target_bl - origin_bl
        d_target = vec.length
        if d_target > 0.3:
            hit, loc, _, _, hit_obj, _ = sc.ray_cast(depsgraph, origin_bl, vec.normalized(), distance=max(0.05, d_target - 0.35))
            if hit and hit_obj not in objs and (loc - target_bl).length > 0.85:
                return None
        return ((x1 + x2) / (2.0 * w), (y1 + y2) / (2.0 * h), (x2 - x1) / w, (y2 - y1) / h)

    # Robots & bumpers
    for rob in robots:
        rb = project_mesh_list(rob["meshes"], min_px=10.0)
        if rb is not None:
            boxes.append((1, *rb))
            b_cls = 3 if rob["alliance"] == "blue" else 4
            # Bumper band sits at z in [0.04, 0.24] m of the robot
            bm_objs = rob["bumper_meshes"] if rob["bumper_meshes"] else rob["meshes"]
            bb = project_mesh_list(bm_objs, min_px=6.0, clip_z_range=(0.03, 0.24))
            if bb is not None:
                boxes.append((b_cls, *bb))

    # Visible fuel balls (only those with scale > 0.5)
    for fo in fuels:
        if fo.scale.x < 0.5:
            continue
        pos_bl = fo.matrix_world.translation
        pos_w = np.array([pos_bl.x + SHIFT.x, pos_bl.y + SHIFT.y, pos_bl.z + SHIFT.z], dtype=np.float64)
        cp = (R @ pos_w.reshape(3, 1) + t).ravel()
        if cp[2] < 0.35 or cp[2] > 22.0:
            continue
        # Sphere radius ~0.075 m
        rad = 0.075
        corners = np.array([
            pos_w + np.array([rad, 0, 0]), pos_w - np.array([rad, 0, 0]),
            pos_w + np.array([0, rad, 0]), pos_w - np.array([0, rad, 0]),
            pos_w + np.array([0, 0, rad]), pos_w - np.array([0, 0, rad]),
        ])
        uv, _ = cv2.projectPoints(corners, rvec, t, K, D)
        uv = uv.reshape(-1, 2)
        x1, y1, x2, y2 = uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()
        if x2 < 2 or y2 < 2 or x1 > w - 3 or y1 > h - 3:
            continue
        x1, y1, x2, y2 = float(np.clip(x1, 0, w - 1)), float(np.clip(y1, 0, h - 1)), float(np.clip(x2, 0, w - 1)), float(np.clip(y2, 0, h - 1))
        if (x2 - x1) < 4.5 or (y2 - y1) < 4.5:
            continue
        boxes.append((0, (x1 + x2) / (2.0 * w), (y1 + y2) / (2.0 * h), (x2 - x1) / w, (y2 - y1) / h))

    return boxes


def main() -> None:
    out_dir = Path(os.environ.get("SYNTH_OUT", "/workspace/synth_data")).resolve()
    total_n = int(os.environ.get("SYNTH_COUNT", "24000"))
    samples = int(os.environ.get("SYNTH_SAMPLES", "12"))
    seed = int(os.environ.get("SYNTH_SEED", "42"))
    shard_idx = int(os.environ.get("SYNTH_SHARD_IDX", "0"))
    shard_total = int(os.environ.get("SYNTH_SHARD_TOTAL", "1"))
    det_frac = float(os.environ.get("SYNTH_DET_FRAC", "0.25"))  # export YOLO boxes on 25% (~6k) frames

    img_dir = out_dir / "images"
    det_img_dir = out_dir / "det_yolo" / "images"
    det_lbl_dir = out_dir / "det_yolo" / "labels"
    sc = bpy.data.scenes.get("cam_main") or bpy.context.scene
    bpy.context.window.scene = sc

    # The local Manta presets run scene_fixes.apply() on import, replacing
    # walls, tags and cameras with REBUILT assets. Never run them on a new field.
    preview = os.environ.get("SYNTH_PREVIEW")
    check_only = os.environ.get("SYNTH_CHECK_ONLY") == "1" or bool(preview)
    lp = None
    if not check_only and SEASON == SEASON_2026 and (REPO / "scripts/blender/lighting_presets.py").exists():
        import lighting_presets as lp
    else:
        log("Using the lighting saved in the scene")

    faces = place_apriltags(FIELD, sc)

    # Dedicated synthetic camera
    cam_data = bpy.data.cameras.new("synth_cam")
    cam_obj = bpy.data.objects.new("synth_cam", cam_data)
    sc.collection.objects.link(cam_obj)
    sc.camera = cam_obj

    pts3d = keypoints_3d_array(SEASON)
    normals, has_n = keypoint_normals_array(SEASON)
    kp_names = [kp.name for kp in keypoints_for_season(SEASON)]
    if preview:
        enable_gpu_optix(sc)
        sc.cycles.samples = samples
    check_scene(sc, cam_obj, faces)
    if check_only:
        return

    enable_gpu_optix(sc)
    sc.cycles.samples = samples
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "8"
    sc.render.image_settings.color_mode = "RGB"
    img_dir.mkdir(parents=True, exist_ok=True)
    det_img_dir.mkdir(parents=True, exist_ok=True)
    det_lbl_dir.mkdir(parents=True, exist_ok=True)


    robots, fuels = collect_robot_and_fuel_objects()
    log(f"Indexed {len(robots)} robots, {len(fuels)} fuel balls, {len(pts3d)} keypoints")

    frame_min = int(sc.frame_start)
    frame_max = max(frame_min + 1, int(sc.frame_end))
    tmp_png = str(out_dir / f"_tmp_shard{shard_idx}.png")
    manifest_path = out_dir / f"manifest_shard{shard_idx}.jsonl"

    # Resume support
    done_ids = set()
    if manifest_path.exists():
        for line in manifest_path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                if record.get("season") != SEASON or record.get("keypoint_names") != kp_names:
                    raise ValueError(f"Use an empty SYNTH_OUT for {SEASON}. Incompatible {manifest_path}")
                done_ids.add(int(record["idx"]))
    log(f"Shard {shard_idx}/{shard_total}: target {total_n} frames ({len(done_ids)} already done), {samples} spp")

    # Apply lighting preset in chunks of 40 frames so shader/BVH rebuild cost is amortized
    chunk_size = 40
    t0 = time.time()
    rendered_now = 0
    mf = open(manifest_path, "a", buffering=1)

    try:
        indices = [i for i in range(shard_idx, total_n, shard_total) if i not in done_ids]
        for pos, idx in enumerate(indices):
            # Resume must not repeat the first camera samples in the validation set.
            rng = random.Random(seed + 10007 * idx)
            if lp is not None and pos % chunk_size == 0:
                preset = PRESETS[(idx // chunk_size) % len(PRESETS)]
                lseed = (idx // chunk_size) + 1
                os.environ["LIGHT_PRESET"] = preset
                os.environ["LIGHT_SEED"] = str(lseed)
                os.environ["LIGHT_HDRI"] = "0"   # fast & self-contained without PolyHaven downloads
                os.environ["LIGHT_METER"] = "0"  # avoid extra metering render pass
                try:
                    lp.apply_preset(preset, lseed, do_meter=False)
                except Exception as e:
                    log(f"lighting preset {preset} fallback: {e}")
                # Slight random exposure jitter around the preset's calibrated range
                # (champs_truss metered around -4.5 EV; gym_fluorescent ~ -3.0 EV)
                base_ev = {"champs_truss": -4.2, "gym_fluorescent": -3.2, "gym_dim": -4.8,
                           "gym_blown": -1.8, "factory_sodium": -3.6, "arena_stadium": -3.8,
                           "window_golden": -3.5}.get(preset, -3.8)
                sc.view_settings.exposure = base_ev + rng.uniform(-1.0, 1.0)

            # 20% empty-field (median-like: hide robots & fuel), 80% active match
            empty_field = (rng.random() < 0.20)
            f_pick = rng.randint(frame_min, frame_max)
            sc.frame_set(f_pick)
            for rob in robots:
                for ob in rob["meshes"]:
                    ob.hide_render = empty_field
                    ob.hide_viewport = empty_field
            for fo in fuels:
                fo.hide_render = empty_field
                fo.hide_viewport = empty_field

            # Sample camera family
            u_fam = rng.random()
            if u_fam < 0.45:
                fam = "main"
            elif u_fam < 0.675:
                fam = "corner_blue"
            elif u_fam < 0.90:
                fam = "corner_red"
            else:
                fam = "wide"

            cam = sample_camera(rng, fam)
            pads = set_blender_camera(sc, cam_obj, cam)
            depsgraph = bpy.context.evaluated_depsgraph_get()

            uv, vis = compute_keypoint_labels(sc, depsgraph, cam, pts3d, normals, has_n)
            if int(vis.sum()) < 6:
                continue

            sc.render.filepath = tmp_png
            bpy.ops.render.render(write_still=True, scene=sc.name)

            raw_bgr = cv2.imread(tmp_png)
            if raw_bgr is None:
                continue
            final_bgr = distort_pinhole_render(raw_bgr, cam["K"], cam["D"], cam["w"], cam["h"], pads)

            fname = f"synth_{idx:06d}_{fam}.jpg"
            q = rng.randint(82, 96)
            cv2.imwrite(str(img_dir / fname), final_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])

            rec = {
                "idx": idx,
                "season": SEASON,
                "keypoint_names": kp_names,
                "image": f"images/{fname}",
                "family": fam,
                "empty_field": empty_field,
                "width": cam["w"],
                "height": cam["h"],
                "K": cam["K"].tolist(),
                "D": cam["D"].tolist(),
                "rvec": cam["rvec"].tolist(),
                "tvec": cam["tvec"].tolist(),
                "uv": np.round(uv, 2).tolist(),
                "visible": vis.astype(int).tolist(),
                "n_visible": int(vis.sum()),
            }
            mf.write(json.dumps(rec) + "\n")

            # Dual-purpose: export exact 5-class YOLO labels on robot-populated frames
            if (not empty_field) and (rng.random() < det_frac):
                yboxes = extract_yolo_boxes(sc, depsgraph, cam, robots, fuels)
                if yboxes:
                    stem = f"synth_{idx:06d}_{fam}"
                    os.link(str(img_dir / fname), str(det_img_dir / f"{stem}.jpg"))
                    with open(det_lbl_dir / f"{stem}.txt", "w") as lf:
                        for cls_id, cx, cy, bw, bh in yboxes:
                            lf.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

            rendered_now += 1
            if rendered_now == 1 or rendered_now % 50 == 0 or pos == len(indices) - 1:
                el = time.time() - t0
                rate = el / max(rendered_now, 1)
                eta_m = rate * (len(indices) - pos - 1) / 60.0
                log(f"shard {shard_idx}: {rendered_now}/{len(indices)} ({rate:.2f} s/img, ETA {eta_m:.1f} min) vis={int(vis.sum())}")
    finally:
        mf.close()
        if os.path.exists(tmp_png):
            os.remove(tmp_png)
    log(f"shard {shard_idx} DONE: {rendered_now} rendered in {(time.time() - t0) / 60.0:.1f} min")


if __name__ == "__main__":
    main()
