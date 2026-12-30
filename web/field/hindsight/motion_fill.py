"""Apply the motion-only model after naming and before saving or exporting paths."""

import time
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).resolve().parents[3] / "models/robot_motion/motion.pt"


def _predict(snapshot):
    # Import inference only for supported jobs. No video, reader or GPU pass.
    from scripts.robot_motion import bridge, motion

    if not WEIGHTS.is_file() or WEIGHTS.stat().st_size < 1024:
        raise RuntimeError("Missing motion weights. Run git lfs pull.")
    return bridge.review(snapshot, motion.load(WEIGHTS), policy="fill")


def fill_missing(snapshot, enabled=True):
    """A failed optional pass must never discard a successful whole-match solve."""
    info = {"status": "disabled", "added": 0}
    if not enabled:
        return snapshot, info
    start = time.monotonic()
    try:
        frames = snapshot["frames"]
        clock = np.array([f["frame_num"] for f in frames])
        fps = snapshot["summary"]["source_fps"]
        if len(clock) < 5 or abs(fps / np.median(np.diff(clock)) - 10) > 0.05:
            info.update(status="skipped", reason="requires 10 Hz paths")
            return snapshot, info
        if len({r["team_number"] for f in frames for r in f["robots"]}) != 6:
            info.update(status="skipped", reason="requires six solved teams")
            return snapshot, info
        filled = _predict(snapshot)
        added = sum(len(f["robots"]) for f in filled["frames"]) - sum(
            len(f["robots"]) for f in frames
        )
        info.update(status="complete", added=added)
        return filled, info
    except Exception as exc:
        info.update(status="failed", error=str(exc) or type(exc).__name__)
        return snapshot, info
    finally:
        info["seconds"] = round(time.monotonic() - start, 4)
