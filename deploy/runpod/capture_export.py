"""Private evaluation sidecar. Sent to the worker as source, independent of replay import."""

import hashlib
import io
import json
import re
import sys
import tarfile
from pathlib import Path

LIMIT = 2**31


def epochs(summary):
    """Resolve physical and segmented views in the same order as the scorer."""
    from web.field.view_names import slice_name

    views = {
        "main": {
            "version_id": summary["calibration_version"],
            "segments": summary.get("calibration_segments"),
        },
        **summary.get("corner_calibration", {}),
    }
    refs = {}
    for view, row in views.items():
        if view not in ("main", "corner_left", "corner_right"):
            raise ValueError("unexpected view")
        for i, seg in enumerate(row.get("segments") or [row]):
            version = seg.get("version_id")
            if version is None and seg.get("status") in (
                "dropped",
                "rejected",
                "failed",
            ):
                continue
            if not isinstance(version, str) or not re.fullmatch(
                r"[a-zA-Z0-9_-]+", version
            ):
                raise ValueError(f"missing or invalid {view} calibration version")
            refs[slice_name(view, i)] = (view, version)
    return refs


def verify_epochs(event, summary, updates, uploads):
    from web.field.calibration import CameraCalibration
    from web.field.hindsight import capture

    paths = set()
    expected = {}
    for key, (view, version) in epochs(summary).items():
        path = uploads / f"calibration_{event}_{view}__{version}.json"
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"missing {view} calibration {version}")
        record = json.loads(path.read_bytes())
        if record.get("version_id") != version:
            raise ValueError("wrong calibration version")
        cal = CameraCalibration.from_json(record["calibration"])
        expected[key] = capture.sha(capture.encode(cal.to_json()))
        paths.add(path)
    if not expected or not updates:
        raise ValueError("missing calibration evidence")
    if not any(not row.get("early") for row in updates):
        raise ValueError("missing measured camera epochs")
    for update in updates:
        if update.get("early") and not update.get("epochs"):
            continue
        if update.get("epochs") != expected:
            raise ValueError("camera epoch hash mismatch")
    return sorted(paths)


def export(run, rid, match, stream):
    from web.field.hindsight import capture

    job = run / "job.json"
    meta = Path("web/replays") / rid / "meta.json"
    bundle = Path(".parallax-dev/hindsight/captures") / rid
    uploads = Path("web/uploads")
    doc = json.loads(job.read_bytes())
    manifest, records = capture.load_bundle(bundle)
    if (
        doc["job_id"] != rid
        or doc["match_key"] != match
        or doc["status"] != "done"
        or doc.get("wall_final_s") is None
        or manifest["match"] != match
        or manifest["id"] != rid
    ):
        raise ValueError("capture identity mismatch")
    summary = json.loads(meta.read_bytes())["summary"]
    event = match.split("_")[0]
    refs = verify_epochs(event, summary, records["update"], uploads)
    files = {
        "run/job.json": job,
        "run/meta.json": meta,
        "run/bundle/manifest.json": bundle / "manifest.json",
    }
    for row in manifest["chunks"]:
        files["run/bundle/" + row["name"]] = bundle / row["name"]
    for path in [*refs, uploads / f"composite_layout_{event}.json"]:
        files["uploads/" + path.name] = path
    hashes = {}
    total = 0
    with tarfile.open(fileobj=stream, mode="w|") as tar:

        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o600
            tar.addfile(info, io.BytesIO(data))

        for name, path in files.items():
            total += path.stat().st_size
            if path.is_symlink() or not path.is_file() or total > LIMIT:
                raise ValueError("unexpected capture size or file")
            data = path.read_bytes()
            hashes[name] = hashlib.sha256(data).hexdigest()
            add(name, data)
        add("sha256.json", json.dumps(hashes).encode())


def unpack(archive, dest):
    """Read only the fixed evaluation schema into a new private scratch directory."""
    paths = {}
    total = 0
    with tarfile.open(archive, "r:") as tar:
        for item in tar:
            name = item.name
            total += item.size
            if (
                not item.isfile()
                or item.size < 0
                or total > LIMIT + 2**20
                or name in paths
                or not re.fullmatch(
                    r"run/(?:job|meta)\.json|run/bundle/(?:manifest\.json|\d{5}\.jsonl\.gz)|uploads/(?:calibration_[A-Za-z0-9_-]+|composite_layout_[a-zA-Z0-9]+)\.json|sha256\.json",
                    name,
                )
            ):
                raise ValueError("invalid capture member")
            path = dest / name
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with tar.extractfile(item) as src, path.open("xb") as out:
                while block := src.read(1024 * 1024):
                    digest.update(block)
                    out.write(block)
            paths[name] = digest.hexdigest()
    if (
        not {"run/meta.json", "run/job.json", "run/bundle/manifest.json"}
        <= paths.keys()
    ):
        raise ValueError("missing capture metadata")
    if not paths.pop("sha256.json", None) or paths != json.loads(
        (dest / "sha256.json").read_bytes()
    ):
        raise ValueError("capture sidecar checksum mismatch")


if __name__ == "__main__":
    export(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.stdout.buffer)
