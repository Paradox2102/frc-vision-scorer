"""Train the small network that finds climbing cages as tilted boxes in the end-of-match panel of 2025.

    python -m scripts.onepass.train_cages LABELS TEST ROOT NAME [--epochs 60]

LABELS and TEST come from label_cages. The teacher's score says little here, so other things decide: a cage is about as long as cages are
at that place in the picture, and it is no bumper. What fails is painted grey. Classes: 0 red cage, 1 blue cage.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

def shape(corners):
    a, b = np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[1])
    return max(a, b), min(a, b)


def build(source, out, detector):
    """Pictures and tilted boxes as the trainer wants them."""
    for part in ("images", "labels"):
        (out / part).mkdir(parents=True, exist_ok=True)
    files = sorted((source / "cages").glob("*.json"))
    docs = [json.loads(f.read_text())["cages"] for f in files]
    known = np.array([(np.mean([q[0] for q in c["corners"]]), shape(np.array(c["corners"], np.float32))[0]) for d in docs for c in d if c["score"] > 0.45])
    slope, base = np.polyfit(known[:, 0], known[:, 1], 1)
    for _ in range(3):  # cages near the camera are to the right and larger: a line through the sure ones, without the odd ones
        keep = np.abs(np.log(known[:, 1] / np.maximum(base + slope * known[:, 0], 5))) < 0.4
        slope, base = np.polyfit(known[keep, 0], known[keep, 1], 1)
    tally = [0, 0, 0]
    for f, cages in zip(files, docs, strict=True):
        image, lines = cv2.imread(str(source / "images" / f"{f.stem}.jpg")), []
        h, w = image.shape[:2]
        seen = detector.predict(image, imgsz=960, conf=0.3, device=0, verbose=False)[0].boxes.data.cpu().numpy()
        cloth = seen[np.isin(seen[:, 5], (3, 4))]
        for c in sorted(cages, key=lambda c: -c["score"]):
            corners = np.array(c["corners"], np.float32)
            (x0, y0), (x1, y1), (length, width) = corners.min(0), corners.max(0), shape(corners)
            cover = max((max(0, min(x1, q[2]) - max(x0, q[0])) * max(0, min(y1, q[3]) - max(y0, q[1])) / max(1, (x1 - x0) * (y1 - y0) + (q[2] - q[0]) * (q[3] - q[1])
                         - max(0, min(x1, q[2]) - max(x0, q[0])) * max(0, min(y1, q[3]) - max(y0, q[1]))) for q in cloth), default=0)
            fits = 0.55 < length / max(5, base + slope * corners[:, 0].mean()) < 1.45 and 1.9 < length / max(1, width) < 5
            if cover > 0.45 or not fits:
                if length < 220:
                    cv2.fillPoly(image, [corners.astype(int)], (114, 114, 114))
                tally[2] += 1
                continue
            k = 0 if c["side"] == "red" else 1
            lines.append(f"{k} " + " ".join(f"{np.clip(x / w, 0, 1):.5f} {np.clip(y / h, 0, 1):.5f}" for x, y in corners))
            tally[k] += 1
        cv2.imwrite(str(out / "images" / f"{f.stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / "labels" / f"{f.stem}.txt").write_text("\n".join(lines) + "\n")
    print(out.name, len(files), "pictures", dict(zip(("red", "blue", "painted grey"), tally, strict=True)), f"length {base:.0f} + {slope:.2f} x", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("labels", type=Path)
    p.add_argument("test", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--start", type=Path, required=True, help="An ordinary YOLO26n checkpoint: its body starts the tilted-box network")
    p.add_argument("--detector", type=Path, required=True, help="Finds the bumpers that look like cages to the teacher")
    p.add_argument("--epochs", type=int, default=60)
    a = p.parse_args()
    from ultralytics import YOLO

    root = a.root.resolve()
    detector = YOLO(str(a.detector))
    build(a.labels, root / "train", detector)
    build(a.test, root / "test", detector)
    data = root / "cages.yaml"
    data.write_text(f"path: {root}\ntrain: train/images\nval: test/images\nnames: {{0: red_cage, 1: blue_cage}}\n")
    YOLO("yolo26n-obb.yaml").load(str(a.start)).train(data=str(data), imgsz=800, epochs=a.epochs, batch=32, project=str(root), name=a.name, exist_ok=True, workers=8, seed=2102,
                        optimizer="AdamW", lr0=1e-3, lrf=0.02, cos_lr=True, degrees=6.0, translate=0.1, scale=0.3, fliplr=0.0, mosaic=0.4, close_mosaic=12,
                        hsv_h=0.008, hsv_s=0.5, hsv_v=0.4, plots=False)


if __name__ == "__main__":
    main()
