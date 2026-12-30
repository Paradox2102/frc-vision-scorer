"""Train a detector on 2026 pictures only, for the 2025 generalisation test. Runs on the training host.

    python train_2026.py ROOT MODEL NAME --size 960 --epochs 40 --batch 32

ROOT holds det/ from TeamParadox/parallax-det-v5, lists/ from only_2026 and extra/{images,labels}. MODEL starts from COCO.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path)
p.add_argument("model")
p.add_argument("name")
p.add_argument("--size", type=int, default=960)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--workers", type=int, default=16)
a = p.parse_args()
root = a.root.resolve()
files = (root / "lists/train.txt").read_text().split() + [str(f) for f in sorted((root / "extra/images").glob("*.jpg"))]
bad = [f for f in files if "2025" in Path(f).name.split(".rf.")[0]]
assert not bad, bad[:5]
(root / "lists/all.txt").write_text("\n".join(files) + "\n")
data = root / f"{a.name}.yaml"
data.write_text(f"train: {root / 'lists/all.txt'}\nval: {root / 'lists/val.txt'}\n"
                "names: {0: fuel_ball, 1: robot, 2: hub_opening, 3: blue_bumper, 4: red_bumper}\n")
print(len(files), "training pictures", flush=True)
YOLO(a.model).train(data=str(data), imgsz=a.size, epochs=a.epochs, batch=a.batch, project=str(root / "out"), name=a.name,
                    exist_ok=True, workers=a.workers, seed=2102, optimizer="AdamW", lr0=1e-3, lrf=0.01, cos_lr=True,
                    warmup_epochs=2, hsv_h=0.01, hsv_s=0.6, hsv_v=0.4, degrees=2.0, translate=0.1, scale=0.5, fliplr=0.5,
                    mosaic=0.8, close_mosaic=8, mixup=0.0, plots=False)
(root / "out" / a.name / "DONE").touch()
