"""Teach the one-pass detector two more things, coral and algae, without forgetting robots, bumpers and fuel.

    python -m scripts.onepass.train_pieces ROOT START.pt NAME --pieces DET25 --also DIR [DIR ...] [--epochs 14]

Each folder holds images/ and labels/. ``--also`` folders keep the old knowledge. Pictures from 2025 in them are left out: they
show coral that nobody labelled, and would teach that it is background.
"""

import argparse
import random
import re
import shutil
from pathlib import Path

import torch

NAMES = ("fuel_ball", "robot", "hub_opening", "blue_bumper", "red_bumper", "coral", "algae")
OLD_SEASON = re.compile(r"2025[a-z]+")


def widen(start, out):
    """The same network with two more classes. What it knew stays, the new outputs begin almost silent."""
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    old = YOLO(str(start))
    if len(old.names) == len(NAMES):
        shutil.copy(start, out)
        return
    source = old.model.float().state_dict()
    config = dict(old.model.yaml)
    config["nc"] = len(NAMES)
    new = DetectionModel(config, ch=3, nc=len(NAMES), verbose=False)
    state, grown = new.state_dict(), 0
    for k, v in state.items():
        have = source[k]
        if have.shape == v.shape:
            state[k] = have.clone()
        else:
            assert have.shape[0] == 5 and v.shape[0] == len(NAMES) and have.shape[1:] == v.shape[1:], (k, have.shape, v.shape)
            state[k] = torch.cat([have, have.mean(0, keepdim=True).expand(len(NAMES) - 5, *have.shape[1:]) + (0 if k.endswith("weight") else -2.0)])
            grown += 1
    new.load_state_dict(state)
    new.names, new.args = dict(enumerate(NAMES)), old.model.args
    torch.save({"model": new.half(), "train_args": {}, "date": None, "version": None}, out)
    print("widened", grown, "tensors", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("start", type=Path)
    p.add_argument("name")
    p.add_argument("--pieces", type=Path, required=True)
    p.add_argument("--filled", type=Path, nargs="*", default=[], help="2025 pictures completed by fill_pieces")
    p.add_argument("--also", type=Path, nargs="+", required=True)
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--most", type=int, default=4500, help="Pictures from each --also folder")
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--size", type=int, default=960)
    a = p.parse_args()
    from ultralytics import YOLO

    root = a.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    rng, rows = random.Random(2102), sorted((a.pieces / "images").resolve().glob("*.jpg")) * 2
    print(len(rows) // 2, "pictures with coral and algae, seen twice an epoch", flush=True)
    for folder in a.filled:
        rows += sorted((folder / "images").resolve().iterdir())
        print(folder, "in full", flush=True)
    for folder in a.also:
        files = [f for f in sorted((folder / "images").resolve().iterdir()) if not OLD_SEASON.search(f.name)]
        rng.shuffle(files)
        rows += files[:a.most]
        print(folder, len(files), "usable, taking", min(a.most, len(files)), flush=True)
    (root / f"{a.name}.txt").write_text("\n".join(map(str, rows)) + "\n")
    val = [f for f in sorted((a.val / "images").resolve().iterdir()) if not OLD_SEASON.search(f.name)]
    (root / f"{a.name}_val.txt").write_text("\n".join(map(str, val)) + "\n")
    data = root / f"{a.name}.yaml"
    data.write_text(f"train: {root / (a.name + '.txt')}\nval: {root / (a.name + '_val.txt')}\nnames: {{{', '.join(f'{i}: {n}' for i, n in enumerate(NAMES))}}}\n")
    widen(a.start, root / f"{a.name}_start.pt")
    YOLO(str(root / f"{a.name}_start.pt")).train(
        data=str(data), imgsz=a.size, epochs=a.epochs, batch=a.batch, project=str(root), name=a.name, exist_ok=True, workers=9, seed=2102, optimizer="AdamW",
        lr0=4e-4, lrf=0.02, cos_lr=True, warmup_epochs=0.5, hsv_h=0.01, hsv_s=0.5, hsv_v=0.4, degrees=2.0, translate=0.1, scale=0.4, fliplr=0.5, mosaic=0.5,
        close_mosaic=4, mixup=0.0, plots=False)


if __name__ == "__main__":
    main()
