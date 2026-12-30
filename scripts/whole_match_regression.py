"""Offline review compiler and regression gate. Never pass labels to the optimizer."""

import argparse
import json
import os
from collections import Counter
from math import dist, isfinite
from pathlib import Path

from scripts import hindsight as h
from scripts import whole_match_batch as batch
from scripts.hindsight_panel_archive import load_camera
from scripts.whole_match_rail import iou, load


def require(ok, why):
    if not ok:
        raise ValueError(why)


def index(obj):
    out = {}
    last = -1
    for frame in obj["frames"]:
        require(frame["frame_num"] > last, "Unordered frame grid")
        last = frame["frame_num"]
        seen = set()
        for r in frame["robots"]:
            key = (frame["frame_num"], r["team_number"])
            require(
                key not in out and (not r["source"] or r["source"] not in seen),
                "Duplicate assignment",
            )
            require(
                r["state"] in ("visible", "estimated")
                and len(r["field_pos"]) == 2
                and all(map(isfinite, r["field_pos"])),
                "Invalid observation",
            )
            seen.add(r["source"])
            out[key] = r
    return out


def bindings(packet, answer):
    require(
        answer["id"] == packet["id"] and len(answer["items"]) == len(packet["items"]),
        "Wrong export",
    )
    require(
        set(answer["labels"]) == set(map(str, range(len(packet["items"])))),
        "Incomplete answers",
    )
    for j, (x, y) in enumerate(zip(packet["items"], answer["items"], strict=True)):
        require(
            all(x[k] == y[k] for k in ("match", "frame", "team")),
            "Mismatched review target",
        )
        marks = x.get("marks") or {}
        if marks:
            require(sorted(map(int, marks)) == y["frames"], "Mismatched marked frames")
        label = answer["labels"][str(j)]
        location = bool(x.get("points"))
        require(
            label
            in (
                ("A", "B", "unsure", "neither")
                if location
                else ("same", "different", "unsure")
            ),
            "Wrong question type",
        )
        if location:
            targets = x.get("seq") or {str(x["frame"]): x["points"]["main"]}
        else:
            targets = marks or {str(x["frame"]): x["box"]}
        for f, target in targets.items():
            require(int(f) in x["frames"], "Frame not shown")
            yield {
                "packet": packet["id"],
                "check": j,
                "team": x["team"],
                "match": x["match"],
                "frame": int(f),
                "label": label,
                "target": target,
            }


def compile_reviews(root, cfg):
    files = {}
    cases = []
    counts = Counter()

    def get(p):
        files[str(p.resolve())] = h.file_hash(p)
        return batch.read(p)

    dirs = {
        p.parent
        for p in root.glob("*/review/imported/*.json")
        if p.name != "evaluation.json"
    }
    dirs.update(root.glob("*/*/answers"))
    for folder in sorted(dirs):
        if folder.name == "answers":
            answers = list(folder.glob("*/*.json"))
            answers = [p for p in answers if p.name != "verification.json"]
        else:
            answers = [p for p in folder.glob("*.json") if p.name != "evaluation.json"]
        if not answers:
            continue
        require(len(answers) == 1, "Conflicting exports")
        packet = get(folder.parent / "site/packet.json")
        answer = get(answers[0])
        require(answers[0].stem == packet["id"], "Stale packet")
        counts.update(answer["labels"].values())
        cases.extend(bindings(packet, answer))
    for p in sorted((root / "three-event-pilot/labels").glob("*-blind.json")):
        ans = get(p)
        m = p.stem.removesuffix("-blind")
        packet = get(root / "three-event-pilot/review" / m / "blind.json")
        require(
            ans["id"] == packet["id"]
            and set(ans["labels"]) == set(map(str, range(len(packet["items"])))),
            "Stale blind labels",
        )
        for value in ans["labels"].values():
            require(
                value is None,
                "New blind coordinates must be scored with whole_match_batch",
            )
            counts["unobservable"] += 1
    require(
        cases and all(x["match"] in cfg["matches"] for x in cases),
        "Missing reviews or unrecognized match",
    )
    return {"cases": cases, "files": files, "counts": dict(counts)}


def compare(case, row, box=None, pixel=None):
    """Brackets identify a detection. A/B selects the preferred projected point."""
    label = case["label"]
    if label == "unsure":
        return None
    if row is None or row["state"] != "visible":
        return (
            None
            if label in ("different", "neither")
            else "missing reviewed measurement"
        )
    if label in ("same", "different"):
        if box is None:
            return "cannot verify reviewed box"
        overlap = iou(case["target"], box)
        if label == "same" and overlap < 0.65:
            return "reviewed body changed"
        if label == "different" and overlap >= 0.65:
            return "rejected identity returned"
    else:
        if pixel is None:
            return "cannot project reviewed location"
        distances = [dist(pixel, q) for q in case["target"]]
        if label == "neither":
            if min(distances) < 8:
                return "rejected position returned"
        else:
            j = "AB".index(label)
            if distances[j] >= distances[1 - j] or distances[j] > 12:
                return "location disagrees with review"
    return None


def gate(root, cfg, suite, candidate):
    require(
        all(h.file_hash(Path(k)) == v for k, v in suite["files"].items()),
        "Review inputs changed",
    )
    require(suite == compile_reviews(root, cfg), "Review archive mismatch")
    failures = []
    checked = set()
    totals = Counter()
    report = {}
    for e in batch.read(Path(cfg["plan"])):
        m = e["match"]
        meta, manifest, _video, u, _files, p, tr, base, _stamp = load(root, cfg, e)
        obj = batch.read(candidate / m / "paths.json")
        require(
            [x["frame_num"] for x in obj["frames"]] == [s["frame"] for s in tr],
            "Changed tracker grid",
        )
        tab = index(obj)
        prior = index(base)
        dets = {s["frame"]: s["fused"] for s in tr}
        cam = load_camera(
            m.split("_")[0],
            "main",
            meta["summary"]["calibration_version"],
            p["views"]["main"],
            uploads=u,
        )
        require(
            [len(prior), sum(r["state"] == "visible" for r in prior.values())]
            == cfg["matches"][m],
            "Wrong baseline counts",
        )
        changed = [
            k
            for k in tab.keys() & prior.keys()
            if any(tab[k][x] != prior[k][x] for x in ("field_pos", "source", "state"))
        ]
        report[m] = {
            "total": len(tab),
            "lost": len(prior.keys() - tab.keys()),
            "added": len(tab.keys() - prior.keys()),
            "changed": len(changed),
        }
        totals.update(r["state"] for r in tab.values())
        if report[m]["lost"] or changed:
            failures.append(
                {
                    "match": m,
                    "reason": "locked positions lost or changed",
                    "counts": report[m],
                }
            )
        for (f, t), r in tab.items():
            require(r["alliance"] == manifest["roster"][t], "Wrong alliance")
            if base["participation"]["teams"][t]["state"] == "unknown":
                failures.append(
                    {
                        "match": m,
                        "team": t,
                        "frame": f,
                        "reason": "unknown participation",
                    }
                )
        for case in suite["cases"]:
            if case["match"] != m or case["label"] == "unsure":
                continue
            t, f = case["team"], case["frame"]
            r = tab.get((f, t))
            box = pixel = None
            if r:
                src = r["source"] or ""
                if src.startswith("fused/"):
                    box = dets[f][int(src.split("/")[1])].get("main_box")
                elif r.get("gap_body") or r.get("rail_body"):
                    box = (r.get("gap_body") or r.get("rail_body"))["main_box"]
                if case["label"] in ("A", "B", "neither"):
                    pixel = cam.field_to_image((*r["field_pos"], 0.10))
            why = compare(case, r, box, pixel)
            if why:
                failures.append(
                    dict(
                        case, reason=why, observed=box if pixel is None else list(pixel)
                    )
                )
            checked.add((m, t, f))
    require(set(report) == set(cfg["matches"]), "Missing pilot match")
    return {
        "counts": suite["counts"],
        "unique_reviewed": len(checked),
        "matches": report,
        "totals": dict(totals),
        "exceptions": failures,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=h.private)
    parser.add_argument("out", type=h.private)
    parser.add_argument("--candidate", type=h.private)
    parser.add_argument("--suite", type=h.private)
    a = parser.parse_args()
    root = a.baseline.parent
    cfg = batch.read(a.baseline)
    require(
        all(h.file_hash(Path(k)) == v for k, v in cfg["artifacts"].items()),
        "Reference changed",
    )
    suite = batch.read(a.suite) if a.suite else compile_reviews(root, cfg)
    result = gate(root, cfg, suite, a.candidate or Path(cfg["reference"]))
    a.out.mkdir()
    h.save(a.out / "suite.json", suite)
    h.save(a.out / "report.json", result)
    print(json.dumps(dict(result, exceptions=len(result["exceptions"]))))
    if result["exceptions"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
