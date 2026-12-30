"""Fine-tune the compact detector on the public set plus our multi-event panels. Runs on the training host.

    python train_round2.py ROOT START.pt NAME [--size 960] [--epochs 25] [--batch 32]

ROOT holds det/{train,val} from TeamParadox/parallax-det-v5 and extra/{images,labels} from label_frames.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path)
p.add_argument("start")
p.add_argument("name")
p.add_argument("--size", type=int, default=960)
p.add_argument("--epochs", type=int, default=25)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--extra", nargs="*", default=["extra"])
a = p.parse_args()
root = a.root.resolve()
# Ultralytics finds labels by swapping the last /images/ for /labels/.
data = root / f"{a.name}.yaml"
data.write_text("train:\n" + "".join(f"  - {d}\n" for d in [root / "det/train/images", *(root / e / "images" for e in a.extra)])
                + f"val: {root / 'det/val/images'}\n"
                + "names: {0: fuel_ball, 1: robot, 2: hub_opening, 3: blue_bumper, 4: red_bumper}\n")
YOLO(a.start).train(data=str(data), imgsz=a.size, epochs=a.epochs, batch=a.batch, project=str(root / "out"), name=a.name,
                    exist_ok=True, workers=24, seed=2102, optimizer="AdamW", lr0=5e-4, lrf=0.01, cos_lr=True, warmup_epochs=1,
                    hsv_h=0.01, hsv_s=0.6, hsv_v=0.4, degrees=2.0, translate=0.1, scale=0.5, fliplr=0.5, mosaic=0.7,
                    close_mosaic=6, mixup=0.0, plots=False)
(root / "out" / a.name / "DONE").touch()
