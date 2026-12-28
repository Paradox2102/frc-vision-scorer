"""Package the field replay. The optional companion video stays beside it."""

import base64
import json
import os
from pathlib import Path

import cv2
import numpy as np

from .curie import OTHER, ROOT, TEAM
from .curie_refs import annotations


def jpeg(image):
    return (
        "data:image/jpeg;base64,"
        + base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()
    )


def package():
    field = Path("data/field/advantagescope/2026_field2d")
    background = cv2.imread(str(field.with_suffix(".jpg")))
    meta = json.loads(field.with_suffix(".json").read_bytes())
    # Preserve the carpet and a small margin around the alliance stations.
    x1, y1 = meta["field_top_left_px"]
    x2, y2 = meta["field_bottom_right_px"]
    data = np.load(ROOT / "q8.npz")
    xy = data["xy"] * [
        (x2 - x1) / meta["field_length_m"],
        (y1 - y2) / meta["field_width_m"],
    ] + [x1 - 186, y2]
    tracks = []
    for name in (
        "combined",
        "main",
        "cur8/other/combined",
        "cur8/other/main",
        "sim_main",
    ):
        result = np.load(ROOT.parent / (name + ".npz"))
        yaw = np.degrees(result["yaw"]) % 360
        tracks.extend([np.rint(np.nan_to_num(yaw, nan=-1)), result["source"]])
    records = np.dstack([xy, *tracks]).round().astype(int).tolist()
    teams = []
    for i, (team, q, f) in enumerate(
        zip(TEAM, OTHER, (3090, 5604, 6096, 5310, 1956), strict=True)
    ):
        ref = np.load(ROOT / f"q{q}.npz")
        k = np.where(ref["frames"] == f)[0].item()
        assert any(
            qm == q and frame == f and j == i and role == "reference"
            for qm, frame, j, _, _, role in annotations()
        )
        teams.append({"number": team, "q": q, "photo": jpeg(ref["images"][k, 0, 0])})
    # These coarse labels are for inspection only. They never drive an arrow.
    checks = {}
    bearing = data["bearing"]
    for q, f, j, c, a, role in annotations():
        if role == "check":
            i = int(np.searchsorted(data["frames"], f))
            checks[f"{i}-{j}"] = round(np.degrees(a + bearing[i, j, c])) % 360
    packed = json.dumps(
        {
            "teams": teams,
            "frames": records,
            "checks": checks,
            "field": jpeg(background[:, 186:1766]),
        },
        separators=(",", ":"),
    )
    template = Path(__file__).with_name("curie_replay.html").read_text()
    (ROOT / "Curie-QM8-Replay.html").write_text(
        template.replace("/*DATA*/null", packed)
    )


if __name__ == "__main__":
    os.umask(0o077)
    package()
