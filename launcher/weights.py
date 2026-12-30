"""Lightweight Git LFS checks shared with the inference smoke test."""

from pathlib import Path

MAIN = "runs/train/det_v5_yolo26l_1280/weights/best.pt"
BUMPER = "runs/train/frc_bumpers_2026cur_v3/weights/best.pt"


def required_weights(local=False):
    """Files the current scorer loads, including the local judge when requested."""
    return (
        MAIN,
        "runs/train/det_v5_rtdetrl_1024/weights/best.pt",
        BUMPER,
        "data/teacher/models/s1_digits.pt",
        "data/teacher/models/s4_embedder.pt",
        "models/robot_motion/motion.pt",
        "models/robot_motion/refine.pt",
        "data/teacher/models/field_keypoints_2026.pt",
    ) + (("data/teacher/models/frc_judge_e4b_v3.tar",) if local else ())


def missing_weights(root=Path("."), local=False):
    return [
        name
        for name in required_weights(local=local)
        if not (root / name).is_file() or (root / name).stat().st_size < 1024
    ]


def check_weights(root=Path("."), local=False):
    missing = missing_weights(root, local)
    if missing:
        raise RuntimeError(
            f"Missing or Git LFS pointer: {', '.join(missing)}. Run git lfs pull on the host."
        )
