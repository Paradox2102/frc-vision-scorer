"""Apply detached panel reads to unedited, finalized archive rows on the source clock."""

import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from scripts import hindsight as h
from scripts.hindsight_panels import extract, layout
from web.field.calibration import CameraCalibration
from web.field.hindsight import capture, panels
from web.field.season import season_for_event

UPLOADS = h.gt.REPO / "web/uploads"


def extract_archive(manifest, dest):
    dest.mkdir(parents=True)
    seen = set()
    for e in h.load(manifest)["entries"]:
        match = e["match"]
        if match in seen:
            continue
        h.check_original(e)
        video = h.gt._resolve(h.gt.replay_row(e["id"])["source_video_path"])
        packet = archive_packet(manifest, e)
        roster = {
            c: sorted(t for t, v in packet["roster"].items() if v == c)
            for c in ("red", "blue")
        }
        step = round(packet["fps"] / packet["meta"]["summary"]["fps"])
        extract(
            video, roster, layout(UPLOADS, match), dest / f"{match}.json", step=step
        )
        h.check_original(e)
        seen.add(match)


def archive_packet(manifest, entry):
    packet = h.load(
        manifest.with_suffix(".inputs") / (entry["content"] + ".json"), entry["packet"]
    )
    if (
        h.digest({k: v for k, v in packet.items() if k != "evaluation"})
        != entry["content"]
    ):
        raise ValueError("changed archive")
    return packet


def endgame_frame(event, summary):
    """The season's teleop panel crops cease to exist at this source frame."""
    frame = (summary.get("endgame_cutoff") or {}).get("cutoff_frame")
    if frame is None and not season_for_event(event).endgame_layout_switch:
        return None
    if type(frame) is not int or frame < 0:
        raise ValueError("missing or invalid endgame cutoff")
    return frame


def camera_version(corner, frame, *, cutoff=None, include_refits=True):
    """Resolve the recorded pose. The top-level outcome describes the last segment."""
    if corner.get("status") == "rejected":
        return None
    if cutoff is not None and frame >= cutoff:
        return None
    if any(lo <= frame <= hi for lo, hi in corner.get("gaps", [])):
        return None
    if corner.get("segments"):
        segments = [
            s
            for s in corner["segments"]
            if s["from_frame"] <= frame <= s["until_frame"]
        ]
        if len(segments) != 1:
            return None
        corner = segments[0]
    status = corner.get("status")
    if status == "kept" or (include_refits and status == "adopted"):
        return corner.get("version_id")
    return None


def load_camera(event, view, version, crop, *, uploads=UPLOADS):
    path = uploads / f"calibration_{event}_{view}__{version}.json"
    cam = CameraCalibration.from_json(json.loads(path.read_bytes())["calibration"])
    # Historical epochs use panel-local origins. Reject any resize or other offset.
    if tuple(cam.image_size) != tuple(crop[2:]) or cam.crop_region not in (
        None,
        (0, 0, *crop[2:]),
        tuple(crop),
    ):
        raise ValueError("different calibration crop")
    cam.crop_region = tuple(crop)
    return cam


def isolate(frames):
    """Historical reseeds sometimes emit the same slot twice. Protect the
    entire frame and restore it verbatim after solving, including duplicates.
    """
    result, frozen = [], {}
    for i, f in enumerate(frames):
        rows = f["robots"]
        if len({r["slot"] for r in rows}) < len(rows) or len(rows) > 6:
            frozen[i] = f
            f = dict(
                f,
                robots=[
                    dict(r, manual_unknown=True, slot=f"freeze/{j}")
                    for j, r in enumerate(rows)
                ],
            )
        result.append(f)
    return result, frozen


def archived(manifest: Path, entry, reads):
    h.check_original(entry)
    packet = archive_packet(manifest, entry)
    raw = json.loads((h.gt.REPLAYS_DIR / entry["id"] / "meta.json").read_bytes())
    summary = raw["summary"]
    with closing(sqlite3.connect(h.gt.DB_PATH.as_uri() + "?mode=ro", uri=True)) as con:
        con.row_factory = sqlite3.Row
        row = con.execute("SELECT * FROM replays WHERE id=?", (entry["id"],)).fetchone()
        h.health(row, summary, packet["roster"])
    if any(panels.protected(r) for f in raw["frames"] for r in f["robots"]):
        raise ValueError("expected unreviewed machine rows")
    match = entry["match"]
    if reads["views"] != layout(UPLOADS, match):
        raise ValueError("changed layout")
    meta = {
        "match": match,
        "summary": packet["meta"]["summary"],
        "roster": packet["roster"],
        "fps": packet["fps"],
        "skip": round(packet["fps"] / summary["fps"]),
        "fingerprint": packet["fingerprint"],
        "video_sha256": entry["hashes"]["video"],
    }
    frames, frozen = isolate(packet["meta"]["frames"])
    cutoff = endgame_frame(match.split("_")[0], summary)
    versions = {"main": summary["calibration_version"]}
    off, usable = Counter(), {}
    updates = []
    for f in frames:
        t = f["frame_num"]
        active = {"main"}
        for view, corner in summary["corner_calibration"].items():
            # Reproduce the original kept-only archive experiment.
            version = camera_version(corner, t, cutoff=cutoff, include_refits=False)
            if version:
                if versions.setdefault(view, version) != version:
                    raise ValueError("multiple distinct poses for one panel")
                active.add(view)
            else:
                off[view] += 1
        usable[t] = active
        updates.append(
            {
                "frame": t,
                "early": False,
                "epochs": {v: versions[v] for v in sorted(active)},
            }
        )
    cams = {
        v: load_camera(match.split("_")[0], v, version, reads["views"][v])
        for v, version in versions.items()
    }
    # The archive stores version IDs, not a raw tracker capture. Project only
    # active panels, retaining the original packet indices in the decision log.
    refs = [
        i
        for i, r in enumerate(reads["reads"])
        if r["view"] in usable.get(r["frame"], ())
    ]
    subset = dict(
        reads,
        views={v: reads["views"][v] for v in cams},
        reads=[reads["reads"][i] for i in refs],
    )
    epochs = {v: capture.sha(capture.encode(c.to_json())) for v, c in cams.items()}
    projected = panels.project_frames(meta, frames, subset, cams)
    for rows in projected.values():
        for row in rows:
            row["ref"] = refs[row["ref"]]
    bundle = {"delivered": [frames], "update": updates}
    audit = {
        "archive": entry["packet"],
        "warnings": entry["warnings"],
        "versions": versions,
        "camera_hashes": epochs,
        "disabled_frames": off,
        "endgame_cutoff": cutoff,
        "frozen_frames": [f["frame_num"] for f in frozen.values()],
    }
    return meta, bundle, cams, projected, frozen, audit
