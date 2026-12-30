"""One offline, resumable optimizer for captured matches and frozen-pilot parity."""

import argparse
import os
import re
import time
import uuid
from pathlib import Path

import numpy as np

from scripts import hindsight as h
from scripts import whole_match as wm
from scripts import whole_match_barrier as barrier
from scripts import whole_match_batch as batch
from scripts import whole_match_continuity as continuity
from scripts import whole_match_crops as crops
from scripts import whole_match_digits as digits
from scripts import whole_match_faces as faces
from scripts import (
    whole_match_geometry as geometry,
)
from scripts import whole_match_guided as guided
from scripts import whole_match_local_bumper as local
from scripts import whole_match_perspective as perspective
from scripts import whole_match_projection as projection
from scripts import whole_match_rail as rail
from scripts import whole_match_reconstruct as fusion
from scripts import whole_match_short_gap as gap
from scripts import whole_match_six_step as pairing
from scripts import whole_match_stationary as stationary
from scripts import whole_match_tight as tight
from scripts import whole_match_tokens as tokens
from scripts.hindsight_panel_archive import load_camera
from scripts.whole_match_bumpers import recover
from scripts.whole_match_regression import compile_reviews, gate, index, require
from scripts.whole_match_trajectory import finish
from web.field.hindsight import capture
from web.students.paths import BUMPER_WEIGHTS, MODELS


def inventory(folder):
    return {
        str(p.relative_to(folder)): h.file_hash(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p != folder / "receipt-stage.json"
    }


def stage(root, name, identity, work):
    """Publish only finished artifacts. A stale or incomplete published stage fails closed."""
    folder = root / name
    receipt = folder / "receipt-stage.json"
    if folder.exists():
        state = batch.read(receipt)
        require(
            state["identity"] == identity and state["files"] == inventory(folder),
            f"Stale {name}, use a fresh output",
        )
        return state
    tmp = root / ("." + name + "-" + uuid.uuid4().hex)
    tmp.mkdir()
    start = time.monotonic()
    print("Starting", root.name, name, flush=True)
    work(tmp)
    state = {
        "identity": identity,
        "seconds": time.monotonic() - start,
        "files": inventory(tmp),
    }
    h.save(tmp / "receipt-stage.json", state)
    tmp.rename(folder)
    print("Completed", name, round(state["seconds"], 2), flush=True)
    return state


def original(e, out, device):
    """Decode appearance once, sharing the capture and calibration across all number passes."""
    meta, manifest, v, _, u, files, _ = batch.inputs(e, batch.source_revision())
    m = e["match"]
    fps = manifest["fps"]
    roster = manifest["roster"]
    p = batch.read(files["reads"])
    _, bundle = capture.load_bundle(files["capture"].parent)
    tr = wm.captured_trace(manifest, bundle, batch.read(files["job"]), meta, v)
    grid = [s["frame"] for s in tr]
    wm.validate_native_grid(p, grid)
    require(
        p["video"] == manifest["video_sha256"]
        and p["weights"]
        == [h.file_hash(x) for x in (BUMPER_WEIGHTS, MODELS / "s1_digits.pt")],
        "Changed scan",
    )
    packed = wm.extract(tr, v, by_detection=True, main_crop=p["views"]["main"])
    native = wm.project(m, meta, p, roster, v, u, fps)
    base = wm.solve(meta, tr, roster, fps, packed, native, mode="weighted")
    h.save(out / "weighted.json", base)
    variants = crops.alternatives(v, p, grid, device)
    adapted = crops.adapted(p, variants)
    projected = wm.project(m, meta, adapted, roster, v, u, fps)
    adjusted, _, _ = geometry.adjust(meta, tr, projected, adapted, u, m)
    trial = wm.solve(meta, tr, roster, fps, packed, adjusted, mode="weighted")
    safe = geometry.guarded(base, trial, fps, (), adapted)
    raw = tokens.extract(v, p, device)
    path = out / "tokens.npz"
    np.savez_compressed(
        path, **raw, scan=h.file_hash(files["reads"]), device=device, seconds=0.0
    )
    probs, _ = digits.load_tokens(path, h.file_hash(files["reads"]), p)
    result = digits.recover(safe, meta, tr, roster, fps, adjusted, p, probs)
    result = projection.recover(result, meta, tr, roster, fps, adjusted, p, u, m)
    h.save(out / "projection.json", result)
    result = tight.recover(result, meta, tr, roster, fps, adjusted, p, variants)
    h.save(out / m / "paths.json", result)


def localized(e, root, base, weights, out, device):
    """Use the pinned five-digit reader only as a source of new exact, nonduplicate votes."""
    from web.students.digit_reader import DigitReader

    m = e["match"]
    cache = root / "complementary"
    meta, manifest, v, u, files, p, key = faces.inputs(e, root / "target-bumpers/scans")
    data = batch.read(cache / "ocr3" / (m + ".json"))
    require(key == data["key"], "Stale OCR")
    roster = manifest["roster"]
    fps = manifest["fps"]
    rows = data["rows"]
    tuned = list(rows)
    if any(len(t) == 5 for t in roster):
        reader = DigitReader(weights, device, batch=48)
        alt = faces.scan(v, p, reader)
        for i, (a, b) in enumerate(zip(rows, alt, strict=True)):
            require(
                a["ref"] == b["ref"] and a["rect"] == b["rect"], "Changed localization"
            )
            if any(len(t) == 5 for t in p["roster"][p["reads"][a["ref"]]["color"]]):
                tuned[i] = b
    prior = batch.read(cache / "verified" / m / "localized.json")
    no_repeat = {
        r["ref"]
        for r in rows
        if r["team"] and r["team"] == r["text"] and r["p"] >= 0.95
    }
    extra = [
        r
        for r in faces.accepted(p["reads"], tuned, roster)
        if r["parent"] not in no_repeat and len(r["team"]) == 5
    ]
    p["reads"].extend(prior)
    bound = len(p["reads"])
    p["reads"].extend(extra)
    _, bundle = capture.load_bundle(files["capture"].parent)
    tr = wm.captured_trace(manifest, bundle, batch.read(files["job"]), meta, v)
    projected = wm.project(m, meta, p, roster, v, u, fps)
    cameras = {}

    def camera(r):
        k = r["view"], r["epoch"]
        if k not in cameras:
            cameras[k] = load_camera(m.split("_")[0], *k, p["views"][k[0]], uploads=u)
        return cameras[k]

    def paired(*args):
        for t, path, a, b in faces.supported(*args, cross=True, localized=True):
            if a["new"] or b["new"]:
                yield t, path, a, b

    trial, details = recover(
        base,
        meta,
        tr,
        roster,
        fps,
        projected,
        p["reads"],
        bound,
        camera,
        {s["frame"] for s in tr},
        pairer=paired,
        native_floor=0.95,
    )
    old = index(base)
    result = projection.reconcile(
        base, {k: r for k, r in index(trial).items() if k not in old}, fps
    )
    result["localized_ft"] = dict(
        result["projection"], boundary=bound, reader=h.file_hash(weights)
    )
    result["projection"] = base["projection"]
    h.save(out / m / "paths.json", result)
    h.save(
        out / m / "extra.json",
        [dict(r, source=details.get(bound + i)) for i, r in enumerate(extra)],
    )


def stages(root, e, device, weights, identity):
    """One ordered recipe with a common append-only contract after the projection pass."""
    m = e["match"]
    plan = root / "plan.json"
    if not plan.exists():
        h.save(plan, [e])
    require(batch.read(plan) == [e], "Plan changed")
    refs = {}
    history = []
    previous = None
    old = {}

    def run(name, work, suffix=""):
        nonlocal previous, old, identity
        state = stage(root, name, identity, work)
        ref = root / name / suffix
        obj = batch.read(ref / m / "paths.json")
        tab = index(obj)
        require(old.items() <= tab.items(), f"{name} displaced a locked assignment")
        history.append(
            {"stage": name, "positions": len(tab), "seconds": state["seconds"]}
        )
        cfg = {
            "name": name + "-v1",
            "reference": str(ref),
            "previous": previous,
            "plan": str(plan),
        }
        record = root / (name + ".json")
        if not record.exists():
            h.save(record, cfg)
        require(batch.read(record) == cfg, "Stale stage manifest")
        refs[name] = cfg
        previous = str(record)
        old = tab
        identity = h.digest(state)
        return cfg

    run("initial", lambda d: original(e, d, device))
    scans = root / "target-bumpers/scans"

    def stable(d):
        result = stationary.run(
            e,
            batch.read(root / "initial" / m / "paths.json"),
            scans,
            stationary.MAX_AGE,
        )
        h.save(d / m / "paths.json", result)
        h.save(d / m / "receipt.json", {"scan": None})

    fixed = run("stationary", stable)

    def complement(d):
        faces.extract(fixed, scans, d / "ocr3", device)
        faces.replay(e, fixed, scans, d / "ocr3", d / "verified")
        h.save(d / m / "paths.json", batch.read(d / "verified" / m / "both.json"))

    run("complementary", complement)
    model = run(
        "localized",
        lambda d: localized(
            e,
            root,
            batch.read(root / "complementary" / m / "paths.json"),
            weights,
            d,
            device,
        ),
    )

    def reconstruct(d, module, cfg):
        (d / "chips").mkdir()
        module.extract(cfg, e, root, d / "chips")
        fusion.recognize(d, device)
        module.replay(e, cfg, root, d, "fused")

    short = run(
        "reconstruction", lambda d: reconstruct(d, fusion, model), "fused/final"
    )
    long = run(
        "perspective", lambda d: reconstruct(d, perspective, short), "fused/final"
    )
    pairs = run("pairing", lambda d: pairing.replay(root, long, e, d), "candidate")

    def detect(d):
        for kw in ({}, {"border": True}, {"contrast": True}):
            local.prepare(root, pairs, d / "run", device, **kw)
        local.replay(root, pairs, e, d, d / "run/scans")

    boxes = run("local-bumper", detect, "both")

    def rail_scan(d):
        rail.prepare(root, boxes, d / "scans", device)
        rail.wider(root, boxes, d / "wide", device)
        rail.replay(root, boxes, e, d / "scans", d)

    rails = run("rail", rail_scan, "both")

    def guide(d):
        guided.prepare(root, rails, d / "scans", device)
        guided.replay(root, rails, e, d / "scans", d)

    guides = run("guided", guide, "both")

    def edge(d):
        barrier.extract(root, guides, d / "chips")
        barrier.prepare(root, guides, d / "chips", d / "expanded", device)
        barrier.replay(root, guides, e, d / "expanded", d)

    edge_cfg = run("barrier", edge, "both")

    def trajectories(d):
        continuity.extract(root, edge_cfg, d / "patches")
        gap.extract(root, edge_cfg, d / "images")
        finish(root, edge_cfg, e, d, d)

    run("trajectories", trajectories)
    return history


def exceptions(obj, anchors, fps):
    """Only repeated contradictory exact votes on the assigned body warrant inspection."""
    tab = index(obj)
    by_body = {
        (f, r["source"]): t
        for (f, t), r in tab.items()
        if r["state"] == "visible" and r["source"]
    }
    groups = {}
    for other, points in anchors.items():
        for vote in points.values():
            f = vote["frame"]
            t = by_body.get((f, "fused/" + str(vote["origin"])))
            if t and t != other and vote["p"] >= 0.95:
                groups.setdefault((t, other), set()).add(f)
    alerts = []
    for (t, other), frames in sorted(groups.items()):
        cluster = []
        for f in sorted(frames):
            if cluster and f - cluster[-1] > 1.2 * fps:
                cluster = []
            cluster.append(f)
            if len(cluster) == 2:
                alerts.append(
                    {
                        "team": t,
                        "read": other,
                        "frames": cluster,
                        "reason": "repeated contradictory reads",
                    }
                )
    return alerts


def summarize(obj, weighted, anchors, manifest, history):
    tab = index(obj)
    prior = index(weighted)
    roster = manifest["roster"]
    unknown = {
        t for t in roster if obj["participation"]["teams"][t]["state"] == "unknown"
    }
    for (_, t), row in tab.items():
        require(
            t not in unknown and row["alliance"] == roster[t],
            "Unsupported participation or alliance",
        )
    common = prior.keys() & tab.keys()
    return {
        "positions": len(tab),
        "measured": sum(r["state"] == "visible" for r in tab.values()),
        "estimated": sum(r["state"] == "estimated" for r in tab.values()),
        "possible": len(roster) * len(obj["frames"]),
        "weighted": len(prior),
        "added": len(tab.keys() - prior.keys()),
        "lost": len(prior.keys() - tab.keys()),
        "changed": sum(
            any(
                tab[k][field] != prior[k][field]
                for field in ("source", "state", "field_pos")
            )
            for k in common
        ),
        "unknown": sorted(unknown),
        "teams": {t: sum(key[1] == t for key in tab) for t in roster},
        "exceptions": exceptions(obj, anchors, manifest["fps"]),
        "stages": history,
    }


def check_pilot(home, cfg, out, suite):
    """Replay the shared temporal graph on archived pixels, with no model inference."""
    edge = batch.read(home / "barrier-v1.json")
    for e in batch.read(Path(cfg["plan"])):
        m = e["match"]

        def replay(d, e=e):
            finish(home, edge, e, home / "continuity", d, archived=True)

        stage(out, "replay-" + m, h.digest([cfg, revision()]), replay)
        for name, ref in [
            ("continuity", "continuity-v1"),
            ("short_gap", "short-gap-v1"),
            ("paths", "experimental-baseline"),
        ]:
            expected = (
                Path(batch.read(home / (ref + ".json"))["reference"]) / m / "paths.json"
            )
            actual = out / ("replay-" + m) / m / (name + ".json")
            require(
                batch.read(expected) == batch.read(actual), f"Pilot mismatch {m} {name}"
            )
        if not (out / m).exists():
            (out / m).symlink_to(out / ("replay-" + m) / m, target_is_directory=True)
        require(
            (out / m).resolve() == out / ("replay-" + m) / m, "Wrong replay directory"
        )
    result = gate(home, cfg, suite, out)
    batch.write(out / "regression.json", result)
    require(not result["exceptions"], "Failed pilot regression")
    return result


def revision():
    return {
        p.name: h.file_hash(p)
        for p in sorted(Path(__file__).parent.glob("whole_match*.py"))
    }


def validated_inputs(current, recorded):
    """Keep the producing commit for the stage chain. Source hashes remain mandatory."""
    from copy import deepcopy

    expected = deepcopy(current)
    revision_info = expected["inputs"]["provenance"]["revision"]
    revision_info["commit"] = recorded["inputs"]["provenance"]["revision"]["commit"]
    require(expected == recorded, "Stale input, code or model")
    return recorded["inputs"]


def optimize(e, pin, weights, folder):
    m = e["match"]
    meta, manifest, _, _, _, _, prov = batch.inputs(e, batch.source_revision())
    summary = meta["summary"]
    labels = summary["window_labels"]
    require(
        summary["tracking_backend_used"] == "sam3"
        and not any(
            summary.get(k) for k in ("tracker_error", "sam3_error", "reader_error")
        )
        and not any(labels.get(k) for k in ("aborted", "request_errors", "error"))
        and not labels.get("student", {}).get("error"),
        "Tracker or reader failed",
    )
    require(
        e["participation"] == "weighted" and not e.get("extra"),
        "Expected weighted native capture",
    )
    root = folder / m
    root.mkdir(parents=True, exist_ok=True)
    require(not (root / "target-bumpers").exists(), "Pilot-only scans prohibited")
    inputs = {"provenance": prov, "pin": h.file_hash(pin), "entry": e, "recipe": 1}
    stamp = {
        "inputs": inputs,
        "code": revision(),
        "models": {
            str(k): h.file_hash(k)
            for k in (weights, rail.WEIGHTS, BUMPER_WEIGHTS, MODELS / "s1_digits.pt")
        },
    }
    if not (root / "inputs.json").exists():
        require(not (root / "initial").exists(), "Missing recipe provenance")
        h.save(root / "inputs.json", stamp)
    inputs = validated_inputs(stamp, batch.read(root / "inputs.json"))
    hist = stages(root, e, e["device"], weights, h.digest(inputs))
    obj = batch.read(root / "trajectories" / m / "paths.json")
    require(
        [r["frame_num"] for r in obj["frames"]]
        == [r["frame_num"] for r in meta["frames"]],
        "Shifted output",
    )
    result = summarize(
        obj,
        batch.read(root / "initial/weighted.json"),
        batch.read(root / "trajectories" / m / "anchors.json"),
        manifest,
        hist,
    )
    batch.write(root / "summary.json", result)
    return result


def validate(entries, cfg):
    events = {m.split("_")[0] for m in cfg["matches"]}
    require(entries, "Empty holdout")
    for e in entries:
        event = e["match"].split("_")[0]
        require(
            re.fullmatch(r"[0-9]{4}[a-z0-9]+_qm[0-9]+", e["match"])
            and event not in events
            and e["split"] == "holdout",
            "Expected distinct new holdout events",
        )
        events.add(event)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=h.private)
    parser.add_argument("--plan", type=h.private)
    parser.add_argument("--match")
    args = parser.parse_args()
    home = h.HOME
    pin = home / "experimental-baseline.json"
    cfg = batch.read(pin)
    require(
        cfg["name"] == "subsequences-v1"
        and all(h.file_hash(Path(k)) == v for k, v in cfg["artifacts"].items()),
        "Changed pilot pin",
    )
    weights = home / "localized-ft/candidate.pt"
    require(h.file_hash(weights) == cfg["artifacts"][str(weights)], "Unpinned reader")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    suite = batch.read(home / "subsequences/regression.json")
    require(
        suite == compile_reviews(home, cfg),
        "Review archive changed, check before rebuilding",
    )
    pilot = out / "pilot"
    pilot.mkdir(exist_ok=True)
    result = check_pilot(home, cfg, pilot, suite)
    print("Pilot passed", result["unique_reviewed"], result["totals"], flush=True)
    if not args.plan:
        require(not args.match, "Missing plan")
        return
    entries = batch.read(args.plan)
    validate(entries, cfg)
    if args.match:
        entries = [e for e in entries if e["match"] == args.match]
        require(entries, "Unrecognized match")
    results = {}
    for e in entries:
        results[e["match"]] = optimize(e, pin, weights, out / "runs")
        print(e["match"], results[e["match"]]["positions"], flush=True)
    if not args.match:
        batch.write(out / "holdout-report.json", results)
    if any(r["exceptions"] for r in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
