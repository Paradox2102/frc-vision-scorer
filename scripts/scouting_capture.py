"""Prepare a single exported, finalized cloud capture for local CPU shadow evaluation."""

import argparse
import json
import os
import tempfile
from pathlib import Path


def validate_export(entry, manifest, job, roster, frames, delivered):
    if (
        job.get("status") != "done"
        or job.get("wall_final_s") is None
        or entry["match"] != manifest["match"]
    ):
        raise ValueError("expected finalized capture")
    expected = {
        side: sorted(t for t, c in manifest["roster"].items() if c == side)
        for side in ("red", "blue")
    }
    if any(
        len(ts) != 3 or ts != sorted(map(str, roster.get(c, [])))
        for c, ts in expected.items()
    ):
        raise ValueError("export roster mismatch")
    grid = [f["frame_num"] for f in frames]
    if not grid or grid != [r["frame_num"] for r in delivered]:
        raise ValueError("export frame mismatch")
    return expected, grid


def import_sidecar(archive, video, out):
    from deploy.runpod.capture_export import unpack, verify_epochs
    from scripts import whole_match_batch as batch
    from web.field.hindsight import capture

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise ValueError("choose a fresh private export directory")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "capture"
        unpack(archive, root)
        run = root / "run"
        job = batch.read(run / "job.json")
        match = job["match_key"]
        from deploy.runpod.jarvis import MATCH

        if not MATCH.fullmatch(match):
            raise ValueError("invalid match key")
        entry = {"match": match, "video": str(video.resolve()), "device": "cpu"}

        def local(folder):
            return dict(
                entry,
                run=str(folder / "run"),
                bundle=str(folder / "run/bundle"),
                uploads=str(folder / "uploads"),
            )

        meta, m, _, _, u, _, _ = batch.inputs(local(root), batch.source_revision())
        _, bundle = capture.load_bundle(run / "bundle")
        verify_epochs(match.split("_")[0], meta["summary"], bundle["update"], u)
        roster = {}
        for side in ("red", "blue"):
            row = job["replay"][side + "_teams"]
            roster[side] = [
                int(t) for t in (json.loads(row) if isinstance(row, str) else row)
            ]
        validate_export(entry, m, job, roster, meta["frames"], bundle["delivered"][0])
        (root / (match + "-roster.json")).write_text(json.dumps(roster))
        (root / "entry.json").write_text(json.dumps(local(out)))
        root.rename(out)


def main():
    from scripts import hindsight as h
    from scripts import whole_match_batch as batch
    from web.field.hindsight import capture

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("out", type=h.private)
    parser.add_argument(
        "--video",
        type=Path,
        help="Import a private capture.tar using its exact local recording, without running models",
    )
    args = parser.parse_args()
    if args.video:
        import_sidecar(args.entry, args.video, args.out)
        return
    entry = batch.read(args.entry)
    if (
        set(entry) - {"match", "run", "video", "bundle", "uploads", "device"}
        or not {"match", "run", "video", "bundle", "uploads"} <= entry.keys()
    ):
        raise ValueError("expected one raw export with explicit paths")
    entry.update(device="cpu", split="holdout", participation="weighted")
    meta, m, v, _, u, files, _ = batch.inputs(entry, batch.source_revision())
    _, bundle = capture.load_bundle(files["capture"].parent)
    from deploy.runpod.capture_export import verify_epochs

    verify_epochs(m["match"].split("_")[0], meta["summary"], bundle["update"], u)
    if meta["summary"].get("calibration_segments"):
        raise ValueError("optimizer requires a single stable main calibration")
    roster_path = Path(entry["run"]).parent / (m["match"] + "-roster.json")
    roster, grid = validate_export(
        entry,
        m,
        batch.read(files["job"]),
        batch.read(roster_path),
        meta["frames"],
        bundle["delivered"][0],
    )
    args.out.mkdir(parents=True, exist_ok=False)
    reads = args.out / "reads.json"
    batch.wm.read_panels(
        v,
        roster,
        batch.wm.layout(u, m["match"]),
        reads,
        step=m["skip"],
        device="cpu",
        source_frames=grid,
    )
    h.save(args.out / "holdout.json", [{**entry, "reads": str(reads)}])


if __name__ == "__main__":
    main()
