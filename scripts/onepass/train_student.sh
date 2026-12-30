#!/usr/bin/env bash
# Train the compact one-pass detectors on a rented GPU, from the public det_v5 dataset.
#   bash train_student.sh MODEL IMGSZ EPOCHS BATCH     e.g. yolo26s 960 60 32
# Writes /workspace/out/MODEL-IMGSZ/{weights/best.pt,results.csv,DONE}. No private data needed.
set -euo pipefail
model=$1 size=$2 epochs=$3 batch=$4
root=${ROOT:-/workspace}
mkdir -p "$root/out" && cd "$root"

if [ ! -f det/READY ]; then
  pip install -q "ultralytics==8.4.101" huggingface_hub >/dev/null
  python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("TeamParadox/parallax-det-v5", repo_type="dataset", local_dir="det")
PY
  (cd det && for z in train val; do python -m zipfile -e $z.zip . && rm $z.zip; done)
  sed -i "s|^path:.*|path: $root/det|" det/dataset.yaml
  grep -q '^path:' det/dataset.yaml || echo "path: $root/det" >> det/dataset.yaml
  touch det/READY
fi

name="$model-$size"
python - "$model" "$size" "$epochs" "$batch" "$root" "$name" <<'PY'
import sys
from ultralytics import YOLO
model, size, epochs, batch, root, name = sys.argv[1:]
net = YOLO(model + ".pt")  # COCO weights
net.train(data=f"{root}/det/dataset.yaml", imgsz=int(size), epochs=int(epochs), batch=int(batch),
          project=f"{root}/out", name=name, exist_ok=True, workers=16, cache=False, seed=2102,
          optimizer="AdamW", lr0=0.001, lrf=0.01, cos_lr=True, warmup_epochs=3, patience=20,
          # Alliance colour is a class, so keep the hue almost fixed.
          hsv_h=0.01, hsv_s=0.6, hsv_v=0.4, degrees=2.0, translate=0.1, scale=0.5, fliplr=0.5,
          mosaic=0.8, close_mosaic=10, mixup=0.05, plots=False, verbose=True)
PY
touch "out/$name/DONE"
