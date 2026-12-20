"""Reproduce the Curie Q8 main-view calibration experiment offline.

Fit a pinhole camera from early tag medians and evaluate on later decoded tags.
Hold those tag IDs out of the new fit. Template locations inherit information
from the original calibration, so this is a refinement test.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.xray_layers import locate_undecoded_tags, predicted_tags
from web.field.apriltag_detect import detect_tags
from web.field.calibration import CameraCalibration, pose_plausibility
from web.field.field_model import FieldModel
from web.field.tag_locator import monotonic_ok, solve_model, tag_pairs


def errors(camera, field, observations):
    if not observations:
        raise ValueError("No decoded tags to evaluate")
    residual = np.stack(
        [
            corners
            - np.array(
                [camera.field_to_image(tuple(x)) for x in field.tag_corners_3d(tag)]
            )
            for tag, corners in observations
        ]
    )
    return {
        "observations": len(residual),
        "corner_rms_px": float(np.sqrt((residual**2).sum(-1).mean())),
        "median_centre_px": float(np.median(np.linalg.norm(residual.mean(1), axis=-1))),
    }


def refit(cal, video):
    field = FieldModel.load(cal.field_season)
    predictions = predicted_tags(cal, field)
    pairs = tag_pairs(field)
    early, late, decoded = {}, [], []
    cap = cv2.VideoCapture(str(video))
    try:
        for frame in range(600, 10201, 600):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, img = cap.read()
            if (
                not ok
                or img.shape[:2] != (1080, 1920)
                or tuple(cal.image_size) != (1920, 723)
            ):
                raise ValueError(f"Expected the full Q8 broadcast at frame {frame}")
            img = img[:723]
            dec = detect_tags(img)
            obs = [(t, np.array(v).reshape(4, 2)) for t, v in dec.items()]
            decoded.extend(obs)
            if frame > 4800:
                late.extend(obs)
                continue
            loc = locate_undecoded_tags(img, dec, predictions, pairs)
            for t, v in obs + [(x["id"], x["corners"]) for x in loc]:
                early.setdefault(t, []).append(np.array(v).reshape(4, 2))
    finally:
        cap.release()
    held = {i for i, _ in late}
    corr = {
        t: (np.median(vals, axis=0), field.tag_corners_3d(t))
        for t, vals in early.items()
        if len(vals) >= 4 and t not in held
    }
    if len(corr) < 6 or len(held) < 2:
        raise ValueError("Insufficient fit or evaluation tags")
    candidate = solve_model(
        corr, cal.image_size, cal.field_season, "full", prev=cal, lens=cal
    )
    problem = pose_plausibility(candidate, fm=field, tag_ids=corr.keys())
    if problem or not monotonic_ok(candidate, corr, field, cal.image_size):
        raise ValueError(problem or "Non-monotonic distortion")
    return candidate, {
        "fit_ids": sorted(corr),
        "held_ids": sorted(held),
        "all_original": errors(cal, field, decoded),
        "late_original": errors(cal, field, late),
        "late_candidate": errors(candidate, field, late),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument(
        "--candidate", type=Path, help="New file in a private scratch directory"
    )
    args = p.parse_args()
    data = json.loads(args.calibration.read_bytes())
    candidate, result = refit(
        CameraCalibration.from_json(data["calibration"]), args.video
    )
    print(json.dumps(result, indent=2))
    if args.candidate:
        data["calibration"] = candidate.to_json()
        with args.candidate.open("x") as dest:
            json.dump(data, dest)


if __name__ == "__main__":
    main()
