"""Fine-tune the 2026-only detector on a few machine-labelled matches of a new game. Runs on the training host.

    python adapt.py ROOT START.pt NAME EXTRA [--limit-matches keys.txt] [--epochs 6]

Each epoch shows about 3,000 old pictures and as many looks at the new ones, so every arm trains for the same time.
"""

import argparse
import random
from pathlib import Path

from ultralytics import YOLO

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path)
p.add_argument("start")
p.add_argument("name")
p.add_argument("extra", type=Path)
p.add_argument("--limit-matches", type=Path)
p.add_argument("--epochs", type=int, default=6)
p.add_argument("--share", type=int, default=3000)
p.add_argument("--control", action="store_true", help="The same training without any new picture")
p.add_argument("--batch", type=int, default=32)
a = p.parse_args()
root, rng = a.root.resolve(), random.Random(2102)
old = rng.sample((root / "lists/all.txt").read_text().split(), a.share)
new = sorted(str(f.resolve()) for f in (a.extra / "images").glob("*.jpg"))
if a.limit_matches:
    keys = set(a.limit_matches.read_text().split())
    new = [f for f in new if "_".join(Path(f).name.split("_")[:2]) in keys]
if a.control:
    new = []
    rows = rng.sample((root / "lists/all.txt").read_text().split(), 2 * a.share)
else:
    rows = old + (new * (a.share // len(new) + 1))[: max(a.share, len(new))]
(root / f"lists/{a.name}.txt").write_text("\n".join(rows) + "\n")
data = root / f"{a.name}.yaml"
data.write_text(f"train: {root / f'lists/{a.name}.txt'}\nval: {root / 'lists/val.txt'}\n"
                "names: {0: fuel_ball, 1: robot, 2: hub_opening, 3: blue_bumper, 4: red_bumper}\n")
print(a.name, len(old), "old", len(new), "new", flush=True)
# Validation is 2026 only, so it cannot pick the best epoch for the new game. Use the last one.
YOLO(a.start).train(data=str(data), imgsz=960, epochs=a.epochs, batch=a.batch, project=str(root / "out"), name=a.name,
                    exist_ok=True, workers=16, seed=2102, optimizer="AdamW", lr0=3e-4, lrf=0.05, cos_lr=True, warmup_epochs=0.5,
                    hsv_h=0.01, hsv_s=0.6, hsv_v=0.4, degrees=2.0, translate=0.1, scale=0.5, fliplr=0.5, mosaic=0.6,
                    close_mosaic=2, mixup=0.0, plots=False, val=False)
(root / "out" / a.name / "DONE").touch()
