"""Private, prediction-free review packets for sparse whole-match checks."""

import base64
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2

from scripts import hindsight as h
from scripts.hindsight_panel_archive import camera_version, endgame_frame, load_camera
from scripts.hindsight_panel_study import cameras
from scripts.hindsight_panels import layout
from web.field import ground_truth as gt
from web.field.field_model import FieldModel
from web.field.season import layout_for_event


def sample(arms, roster, video_hash, seed, blind, targeted):
    """Draw unique frames first, one uniform roster team per frame, even on empty frames."""
    baseline = arms["delivered"]["frames"]
    rng = random.Random(h.digest([video_hash, seed]))
    teams = sorted(roster)
    indices = rng.sample(range(len(baseline)), min(blind, len(baseline)))
    checks = [(baseline[i]["frame_num"], rng.choice(teams)) for i in indices]
    excluded = set(indices)
    disagreements = []
    for i, frame in enumerate(baseline):
        if i in excluded or not targeted:
            continue
        positions = [
            {
                str(r.get("team_number")): r["field_pos"]
                for r in arm["frames"][i]["robots"]
                if r.get("field_pos")
            }
            for arm in arms.values()
        ]
        changes = []
        for team in teams:
            points = [p[team] for p in positions if team in p]
            if points and (
                len(points) != len(positions)
                or any(math.dist(points[0], p) > 1 for p in points)
            ):
                changes.append(team)
        if changes:
            disagreements.append((frame["frame_num"], rng.choice(changes)))
    return {
        "blind": checks,
        "diagnostic": rng.sample(disagreements, min(targeted, len(disagreements))),
    }


def packet(match, kind, sha, tasks, roster):
    items = [{"frame": f, "team": t, "alliance": roster[t]} for f, t in tasks]
    data = {"version": 1, "match": match, "kind": kind, "video": sha, "items": items}
    return dict(data, id=h.digest(data))


def export(path, video, data):
    # Sequential grab avoids imprecise random seeks on long-GOP broadcasts.
    cap = cv2.VideoCapture(str(video))
    images = {}
    try:
        last = -1
        for frame in sorted(item["frame"] for item in data["items"]):
            while last < frame:
                if not cap.grab():
                    raise ValueError(f"cannot read frame {frame}")
                last += 1
            ok, img = cap.retrieve()
            if not ok:
                raise ValueError(f"cannot decode frame {frame}")
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 96])
            if not ok:
                raise ValueError("JPEG encoding failed")
            images[frame] = base64.b64encode(jpg).decode("ascii")
    finally:
        cap.release()
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(dict(data, images=images)).replace("<", r"\u003c")
    path.write_text(template.replace("/*PACKET*/", payload))


def projector(match, summary, uploads):
    event = match.split("_")[0]
    crops = layout(uploads, match)
    field = FieldModel.load(layout_for_event(event))
    corners = summary.get("corner_calibration")
    fixed = None if corners else cameras(uploads, match)
    cutoff = endgame_frame(event, summary)
    loaded = {}

    def project(frame, uv):
        views = []
        for name, crop in crops.items():
            if fixed:
                cam = fixed[name]
            else:
                version = (
                    summary["calibration_version"]
                    if name == "main"
                    else camera_version(corners[name], frame, cutoff=cutoff)
                )
                if not version:
                    continue
                key = (name, version)
                if key not in loaded:
                    loaded[key] = load_camera(
                        event, name, version, crop, uploads=uploads
                    )
                cam = loaded[key]
            views.append(SimpleNamespace(name=name, crop=crop, calibration=cam))
        hit = gt.project_uv(
            views, uv, (field.length_m, field.width_m), gt.DEFAULT_CLICK_HEIGHT_M
        )
        if not hit["on_field"]:
            raise ValueError(
                f"frame {frame}: click outside calibrated field, revise or mark unobservable"
            )
        return hit

    return project


def import_labels(data, answers, project, video):
    if answers.get("id") != data["id"]:
        raise ValueError("wrong review packet")
    labels = answers["labels"]
    if not isinstance(labels, dict) or not labels.keys() <= {
        str(i) for i in range(len(data["items"]))
    }:
        raise ValueError("invalid review index")
    groups = defaultdict(list)
    unknown = 0
    for i, row in enumerate(data["items"]):
        if str(i) not in labels:
            continue
        uv = labels[str(i)]
        if uv is None:
            unknown += 1
            continue
        if (
            not isinstance(uv, list)
            or len(uv) != 2
            or not all(
                type(x) in (int, float) and math.isfinite(x) and 0 <= x < limit
                for x, limit in zip(uv, [video["width"], video["height"]])
            )
        ):
            raise ValueError("invalid pixel coordinates")
        frame = row["frame"]
        groups[row["team"], row["alliance"]].append(
            dict(frame=frame, uv=uv, state="visible", **project(frame, uv))
        )
    match = data["match"]
    docs = []
    for (team, alliance), rows in groups.items():
        doc = gt.new_gt(match, match.split("_")[0], team, alliance, None, video)
        doc["keyframes"] = sorted(rows, key=lambda r: r["frame"])
        docs.append(doc)
    return docs, {
        "requested": len(data["items"]),
        "answered": len(labels),
        "unobservable": unknown,
    }
