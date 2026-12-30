"""Build one season-keyed robot appearance set from our harvest and the public matcher set.

    python -m scripts.onepass.looks_data pack OUT.tar          (scorer host: our labelled robot crops)
    python -m scripts.onepass.looks_data convert MATCHER ROOT  (training host: unpacked public tars)

Both write the harvest layout that scripts.teacher.students.embedder reads.
"""

import csv
import gzip
import json
import re
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

# Hand-labelled matches, and events reserved for simulation validation in D1.
MATCHES = {"2026hop_qm45", "2026casnd_qm14", "2026cur_qm8", "2026cur_qm11", "2025hop_qm2"}
EVENTS = {"2026arc", "2026joh", "2026mil", "2025casd", "2026utwv"}
HARVEST = Path("data/teacher/harvest_v2")


def pack(out):
    n = m = 0
    with tarfile.open(out, "w") as tar:
        for folder in sorted(HARVEST.glob("*/*")):
            # 2025casd stays home: it is sealed. 2026alhu is a test event the trainer never fits.
            if folder.name in MATCHES or folder.parent.name in EVENTS or not (folder / "manifest.jsonl").exists():
                continue
            if not (folder / "summary.json").exists() or not (folder / "labels_robot.jsonl").exists():
                continue
            labels = [json.loads(x) for x in (folder / "labels_robot.jsonl").open() if x.strip()]
            for name in ("manifest.jsonl", "summary.json", "labels_robot.jsonl"):
                tar.add(folder / name, (folder / name).relative_to(HARVEST))
            for r in labels:
                if r.get("team") and not r.get("off_alliance"):
                    tar.add(HARVEST / r["path"], r["path"])
                    n += 1
            m += 1
    print(f"{n} crops, {m} matches, {Path(out).stat().st_size / 1e9:.2f} GB")


def safe(name):
    """A name from a downloaded table, used in paths: letters, digits and underscores only."""
    if not re.fullmatch(r"\w+", name, re.ASCII):
        raise ValueError(f"Unexpected name in the archive: {name!r}")
    return name


def convert(source, root):
    import cv2

    source, root = Path(source), Path(root)
    groups = defaultdict(list)
    with gzip.open(source / "pictures.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["match"] not in MATCHES and r["event"] not in EVENTS:
                if Path(r["file"]).is_absolute() or ".." in Path(r["file"]).parts:
                    raise ValueError(f"Unexpected path in the archive: {r['file']!r}")
                groups[safe(r["event"]), safe(r["match"])].append(r)
    n = 0
    for (event, match), rows in sorted(groups.items()):
        # The trainer would mix these with our own copy of the same match.
        folder = root / event / (match + "x" if (root / event / match).exists() else match)
        (folder / "crops").mkdir(parents=True, exist_ok=True)
        roster = {s: sorted({r["team"] for r in rows if r["alliance"] == s}) for s in ("red", "blue")}
        with (folder / "manifest.jsonl").open("w") as man, (folder / "labels_robot.jsonl").open("w") as lab:
            for r in rows:
                box = [float(r[f"robot_{k}"]) for k in ("x0", "y0", "x1", "y1")]
                w, h = box[2] - box[0], box[3] - box[1]
                for kind in ("plain", "masked"):
                    image = cv2.imread(str(source / kind / r["file"]))
                    if image is None:
                        continue
                    x0, y0 = max(0, int(box[0] - 0.1 * w)), max(0, int(box[1] - 0.1 * h))
                    x1, y1 = min(image.shape[1], int(box[2] + 0.1 * w)), min(image.shape[0], int(box[3] + 0.1 * h))
                    if x1 - x0 < 24 or y1 - y0 < 24:
                        continue
                    path = folder / "crops" / f"{kind[0]}_{Path(r['file']).stem}.jpg"
                    cv2.imwrite(str(path), image[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    rel = str(path.relative_to(root))
                    frame = int(r["video_frame"])
                    man.write(json.dumps({"path": rel, "event": event, "match_key": folder.name, "detector": "robot",
                                          "t_sec": frame / 30, "tracklet_id": f"{r['alliance']}{r['team']}_{frame // 60}",
                                          "roster": roster, "box": None}) + "\n")
                    lab.write(json.dumps({"path": rel, "team": r["team"], "off_alliance": False}) + "\n")
                    n += 1
        (folder / "summary.json").write_text("{}")
    print(f"{n} crops, {len(groups)} matches")


if __name__ == "__main__":
    {"pack": pack, "convert": convert}[sys.argv[1]](*sys.argv[2:])
