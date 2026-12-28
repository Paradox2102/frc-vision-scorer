"""Check the actual projected intake edge against the Curie QM8 visual labels."""

import numpy as np

from .curie import PANELS, ROOT, TEAM, cameras
from .curie_track import score, summarize
from .decoder import error
from .refine_refs import DEST
from .wireframe_refine import gaps


def measure(data, poses):
    if not np.array_equal(poses["teams"], TEAM) or poses["start"] != data["frames"][0]:
        raise ValueError("Mismatched clock or team order")
    visible = poses["visible"]
    directed = poses["directed"][::3]
    if len(directed) != len(data["frames"]) - 1:
        raise ValueError("Incomplete wireframes")
    rings = poses["rings"][::3].astype(float) / 8
    cams = cameras()
    yaw = np.full(data["xy"].shape[:2], np.nan)
    # Measure the projected top edge in the first visible panel, main first.
    for i, j in zip(*np.nonzero(directed & visible[::3].any(2))):
        c = np.flatnonzero(visible[3 * i, j])[0]
        px = rings[i, j, c, 0] - PANELS[c][:2]
        field = np.array([cams[c].image_to_field(pt, z=0.21) for pt in px])
        vec = field[:2].mean(0) - field[2:].mean(0)
        yaw[i, j] = np.arctan2(vec[1], vec[0])
    main = np.where(visible[::3, :, 0], yaw[:-1], np.nan)
    changes = np.rad2deg(error(main[1:], main[:-1]))
    rows = score(data, yaw)
    brief = sum(
        k - i <= 6 for j in range(len(TEAM)) for i, k in gaps(visible[:, j].any(1))
    )
    print(summarize(rows), "under 15°", int((rows[:, 2] < 15).sum()))
    print(
        "Per team",
        [
            (team, summarize(rows[rows[:, 1] == j])["correct"])
            for j, team in enumerate(TEAM)
        ],
    )
    print(
        "Main changes >=60° in 100 ms",
        int((changes >= 60).sum()),
        "of",
        int(np.isfinite(changes).sum()),
    )
    print(
        "Brief all-panel gaps",
        brief,
        "panel frames",
        visible.sum(),
        "robot frames",
        visible.any(2).sum(),
    )
    return rows


def main():
    data = np.load(ROOT / "q8.npz")
    results = []
    for folder in [ROOT, DEST]:
        print(folder)
        with np.load(folder / "bumper-poses.npz") as poses:
            results.append(measure(data, poses))
    for (i, j, a), (_, _, b) in zip(*results, strict=True):
        if not (a < 45 and b < 45):
            print(f"{i / 10:5.1f}s {TEAM[int(j)]}: {a:.1f} -> {b:.1f}")


if __name__ == "__main__":
    main()
