"""Sample the main panel at 10 Hz. Only the crop centre and camera affect sampling."""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from scripts.hindsight_weave import markings
from scripts.manta_sim_truth import sim_cameras
from web.field.ground_truth import video_fingerprint

SIDE = 64
TRAIN = (95, 96, 103, 106)
DEV = (114,)
TEST = (116, 118)
STRESS = (121,)


def project_panel(camera, points, calibration):
    """Use the rendered panel's measured optics when the archive supplies them."""
    if calibration is None:
        return camera.project(points)
    if tuple(calibration["crop"]) != camera.panel:
        raise ValueError("calibration and rendered panel disagree")
    points = points.reshape(-1, 3)
    local = points @ camera.R_cv.T + camera.t_cv
    uv, _ = cv2.projectPoints(
        local,
        np.zeros(3),
        np.zeros(3),
        np.asarray(calibration["K"], float),
        np.asarray(calibration["D"], float),
    )
    depth = local[:, 2]
    front = (depth > 0.05) & (np.linalg.norm(local[:, :2], axis=1) <= 1.5 * depth)
    return uv.reshape(-1, 2) + camera.panel[:2], front


def crops(frame, camera, xy, *, calibration=None):
    """Local perspective normalized about the robot, with +u along camera right.

    The horizontal field bearing of +u converts image-relative targets back to
    field yaw. The vertical axis lies in the image plane perpendicular to the ray.
    """
    centre = np.column_stack([xy, np.full(len(xy), 0.30)])
    ray = centre - camera.centre
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    right = np.cross(ray, [0, 0, 1])
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    down = np.cross(ray, right)
    points = np.stack([centre, centre + 0.04 * right, centre + 0.04 * down], axis=1)
    uv, front = project_panel(camera, points, calibration)
    if not front.all():
        raise ValueError("expected main camera facing the whole field")
    uv = uv.reshape(-1, 3, 2) - 0.5
    step = (uv[:, 1:] - uv[:, :1]) * (1.8 / SIDE / 0.04)
    origin = uv[:, 0] - ((SIDE - 1) / 2) * step.sum(axis=1)
    transforms = np.concatenate([step, origin[:, None]], axis=1).transpose(0, 2, 1)
    x, y, w, h = camera.panel
    transforms[:, :, 2] -= [x, y]
    panel = frame[y : y + h, x : x + w]
    tiles = [
        cv2.warpAffine(
            panel, m, (SIDE, SIDE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        )
        for m in transforms
    ]
    return np.stack(tiles), np.arctan2(right[:, 1], right[:, 0])


def replay_positions(directory, video, teams, frames):
    info = json.loads((directory / "inputs.json").read_bytes())
    if info["fingerprint"] != video_fingerprint(video) or set(
        map(int, info["roster"])
    ) != set(teams):
        raise ValueError("replay video or roster mismatch")
    positions = np.full((len(frames), len(teams), 2), np.nan)
    records = json.loads((directory / "paths.json").read_bytes())["frames"]
    for i, (f, record) in enumerate(zip(frames, records, strict=True)):
        if record["frame_num"] != f:
            raise ValueError("wrong replay clock")
        for r in record["robots"]:
            j = teams.index(int(r["team_number"]))
            if np.isfinite(positions[i, j]).any():
                raise ValueError("duplicate team in paths")
            positions[i, j] = r["field_pos"]
    return positions


def aligned_truth(root):
    """Read the matching 30 Hz pose and visibility archives for the woven video."""
    truth = json.loads((root / "truth-1080p30.json").read_bytes())
    image = json.loads((root / "image-truth-1080p30.json").read_bytes())
    if (
        truth.get("schema") != "manta-broadcast-v1"
        or image.get("schema") != "manta-image-truth-v1"
    ):
        raise ValueError("unexpected simulation truth schema")
    return truth, image


def extract(directory, paths=None, *, stress=False):
    video = directory / "video.mp4"
    truth, image = aligned_truth(directory / "aligned")
    markings(truth, stress=stress)
    camera = sim_cameras(truth)["main"]
    panel = next(p for p in truth["projection"]["panels"] if p["camera"] == "main")
    teams = image["teams"]
    if any(
        g["outerLengthIn"] != 34 or g["outerWidthIn"] != 34
        for g in truth["robotGeometry"]
    ):
        raise ValueError("expected 34-inch square fixtures")
    meta = truth["video"]
    count = meta["frameCount"]
    if (
        meta["fps"] != 30
        or len(truth["frames"]) != count
        or len(image["frames"]) != count
        or image["every"] != 1
        or truth["conventions"]["heading"] != "radians, CCW from +x"
    ):
        raise ValueError("unexpected truth clock or heading convention")
    frames = np.arange(0, count, 3)
    shape = (len(frames), len(teams))
    xy = np.empty((*shape, 2))
    heading = np.empty(shape)
    visible = np.empty(shape)
    for i, f in enumerate(frames):
        a, b = truth["frames"][f], image["frames"][f]
        robots = a["truth"]["robots"]
        if a["frame"] != f or b["frame"] != f or [r["team"] for r in robots] != teams:
            raise ValueError("frame or team order mismatch")
        xy[i] = [[r["xM"], r["yM"]] for r in robots]
        heading[i] = [r["heading"] for r in robots]
        visible[i] = [r["visible"] for r in b["cams"]["main"]]

    positions = [xy]
    if paths is not None:
        positions.append(replay_positions(paths, video, teams, frames))
    positions = np.stack(positions)
    present = np.isfinite(positions).all(axis=-1)
    tiles = np.zeros((*present.shape, SIDE, SIDE, 3), np.uint8)
    bearing = np.zeros(present.shape)
    cap = cv2.VideoCapture(str(video))
    try:
        if (
            cap.get(cv2.CAP_PROP_FPS) != 30
            or cap.get(cv2.CAP_PROP_FRAME_COUNT) != count
            or cap.get(cv2.CAP_PROP_FRAME_WIDTH) != meta["width"]
            or cap.get(cv2.CAP_PROP_FRAME_HEIGHT) != meta["height"]
        ):
            raise ValueError(f"video and truth disagree in {directory}")
        for f in range(count):
            if not cap.grab():
                raise ValueError(f"missing frame {f}")
            if f % 3:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"cannot decode frame {f}")
            i = f // 3
            mask = present[:, i]
            tiles[:, i][mask], bearing[:, i][mask] = crops(
                frame,
                camera,
                positions[:, i][mask],
                calibration=panel.get("calibration"),
            )
    finally:
        cap.release()
    return {
        "tiles": tiles,
        "bearing": bearing,
        "positions": positions,
        "heading": heading,
        "visible": visible,
        "teams": np.array(teams),
        "frames": frames,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="hindsight archive with qm*/aligned and solved paths"
    )
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    excluded = set()
    for q in DEV + TEST + STRESS:
        name = f"2026woven{q}_qm{q}"
        folder = args.archive / "corner-holdout-dec20"
        data = extract(folder / f"qm{q}", folder / "solved" / name, stress=q in STRESS)
        excluded.update(data["teams"])
        np.savez(args.out / f"qm{q}.npz", **data)
        print(q, "visible", (data["visible"] >= 0.5).sum(), flush=True)
    images, labels = [], []
    for q in TRAIN:
        parent = "accuracy-*" if q < 100 else "unseen-dec20"
        (directory,) = args.archive.glob(f"{parent}/qm{q}")
        data = extract(directory)
        keep = (data["visible"] >= 0.5) & ~np.isin(data["teams"], list(excluded))
        images.append(data["tiles"][0][keep])
        labels.append((data["heading"] - data["bearing"][0])[keep])
        print(q, "training", keep.sum(), data["teams"][keep.any(axis=0)], flush=True)
    np.savez_compressed(
        args.out / "train.npz",
        tiles=np.concatenate(images),
        angle=np.concatenate(labels).astype(np.float32),
    )


if __name__ == "__main__":
    main()
