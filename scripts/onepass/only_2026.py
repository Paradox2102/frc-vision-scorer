"""List the public det_v5 pictures that provably show the 2026 game, for training a detector that never saw 2025.

    python only_2026.py DET OUT      DET holds train/images and val/images. Writes OUT/train.txt and OUT/val.txt

A picture stays only with evidence. Augmented copies count as the picture they were made from. Undated groups were
looked at by eye on 2026-12-30: bumper_equip mixes in 2025 broadcasts, some from the test event, and rf_frc has photos
of every season, so both go unless the name itself carries a 2026 event.
"""

import re
import sys
from pathlib import Path

SEEN = ("ch_corner", "bumper_karthik", "bl_synth")  # undated, checked, all 2026
EVENT = re.compile(r"(?:^|_)2026[a-z]{2,}\d?_")


def allowed(name):
    parent = re.sub(r"^aug_(comb|occ)_\d+_", "", name)
    return parent.startswith(SEEN) or bool(EVENT.search(parent + "_"))


if __name__ == "__main__":
    det, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for part in ("train", "val"):
        files = sorted((det / part / "images").glob("*.jpg"))
        keep = [f for f in files if allowed(f.name)]
        (out / f"{part}.txt").write_text("".join(f"{f}\n" for f in keep))
        print(part, len(files), "->", len(keep))
