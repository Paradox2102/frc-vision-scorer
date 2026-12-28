"""Reassociate short anonymous tracklets and query other cameras during coverage gaps."""

import gzip
import json
import os
import re
import sys
from itertools import permutations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from web.field.field_model import FieldModel
from web.field.occlusion import hub_prisms, occluded_by_hub

from .bumper_track import expand
from .curie import PANELS, geometry
from .holdout_data import OUT, TEST, VIEWS, job, read_samples, recording
from .wireframe_refine import gaps

DEST = OUT / "recovery"


def associate(points, labels, seen):
    """Minimum cost across three same-color slots, constrained by confirmed names.

    A missing slot has no motion cost. Require a margin over every path that
    assigns a different team to a particular observation, using both directions.
    """
    states = np.array(list(permutations(range(3))))
    names = labels[:, None, :]
    cost = 30.0 * ((names >= 0) & (names != states)).sum(-1)
    inverse = states.argsort(axis=1)
    track = points[:, inverse]
    distance = np.linalg.norm(track[1:, None] - track[:-1, :, None], axis=-1)
    switch = inverse[:, None] != inverse[None, :]
    # A continuing slot is weak evidence. An impossible jump breaks continuity.
    link = np.where(
        np.isfinite(distance),
        np.minimum((distance / 0.38) ** 2, 6.0) + switch * 0.85,
        1.15 + switch * 0.08,
    ).sum(-1)
    forward = cost.copy()
    for i in range(1, len(cost)):
        forward[i] += (forward[i - 1, :, None] + link[i - 1]).min(0)
    backward = np.zeros_like(cost)
    for i in range(len(cost) - 2, -1, -1):
        backward[i] = (link[i] + (cost[i + 1] + backward[i + 1])[None]).min(1)
    full = forward + backward
    best = states[full.argmin(1)]
    result = labels.copy()
    for s in range(3):
        alternate = np.where(states[:, s] != best[:, s, None], full, np.inf).min(1)
        confident = (alternate - full.min(1) > 1.35) & seen[:, s] & (labels[:, s] < 0)
        result[confident, s] = best[confident, s]
    return result


def identify(rows, frames, roster):
    xy = np.full((len(frames), 6, 2), np.nan)
    source = np.zeros(xy.shape[:2], np.uint8)
    for offset, color in [(0, "blue"), (3, "red")]:
        points = np.full((len(frames), 3, 2), np.nan)
        labels = np.full(points.shape[:2], -1, int)
        seen = np.zeros_like(labels, bool)
        for i, f in enumerate(frames):
            for r in rows.get(f, {}).get("robots", []):
                if r["alliance"] != color or not r.get("field_pos"):
                    continue
                s = int(r["slot"][1:]) - 1
                t = int(r["team_number"] or -1)
                if not 0 <= s < 3:
                    continue
                points[i, s] = r["field_pos"]
                seen[i, s] = r["state"] == "visible"
                if seen[i, s] and t in roster[offset : offset + 3]:
                    labels[i, s] = roster.index(t) - offset
        assignment = associate(points, labels, seen)
        for i, s in zip(*np.nonzero(seen & (assignment >= 0))):
            j = assignment[i, s] + offset
            if source[i, j] == 1:
                continue
            xy[i, j] = points[i, s]
            source[i, j] = 1 if labels[i, s] >= 0 else 2
    return xy, source


def corners(draw, frames, cams, roster):
    for i, f in enumerate(frames):
        for c in [1, 2]:
            for item in draw.get(f, {}).get("corners", {}).get(VIEWS[c], []):
                number = re.match(r"^(\d+)(\??)", item.get("live_text", ""))
                if not number or int(number[1]) not in roster:
                    continue
                j = roster.index(int(number[1]))
                if item["alliance"] != ("red" if j >= 3 else "blue"):
                    continue
                x, y, u, v = item["box"]
                if x < 4 or u > 956 or v > 361 or u - x < 27 or v - y < 25:
                    continue
                floor = cams[c].image_to_field([(x + u) * 0.5, v], z=0.04)
                if floor is None:
                    continue
                ray = np.array(floor) - cams[c].camera_center[:2]
                distance = np.linalg.norm(ray)
                if not 1.25 < distance < 9:
                    continue
                center = floor + ray / distance * 0.54
                if not (0.15 < center[0] < 16.4 and 0.1 < center[1] < 8.05):
                    continue
                yield (
                    i,
                    j,
                    c,
                    center,
                    number[2] == "",
                    np.array([(x + u) / 2, v]) + PANELS[c][:2],
                )


def interpolate(xy, source):
    result = xy.copy()
    for j in range(xy.shape[1]):
        ids = np.flatnonzero(source[:, j])
        for c in range(2):
            result[:, j, c] = np.interp(np.arange(len(xy)), ids, xy[ids, j, c])
    return gaussian_filter1d(result, 0.65, axis=0)


def positions(m, d, cams, baseline):
    frames = baseline["frames"]
    rows = {r["frame_num"]: r for r in d["frames"]}
    with gzip.open(job(m) / "replay/draw.jsonl.gz") as f:
        draw = {r["frame_num"]: r for r in map(json.loads, f)}
    xy, source = identify(rows, frames, TEST[m])
    # A read near a main-view outage supplies an independent position.
    observations = list(corners(draw, frames, cams, TEST[m]))
    guide = interpolate(xy, source)
    boxes = np.zeros((*source.shape, 3, 2))
    for i, j, c, center, strong, foot in observations:
        gap = np.linalg.norm(center - guide[i, j])
        if gap < 1.45 or (strong and not source[i, j]):
            boxes[i, j, c] = foot
        if source[i, j] or not strong or gap > 2.25:
            continue
        if (
            np.min(np.linalg.norm(xy[i, source[i] > 0] - center, axis=-1), initial=10.0)
            < 0.68
        ):
            continue
        xy[i, j] = center
        source[i, j] = 3
    track = interpolate(xy, source)
    # Interpolation proposes a search window only. Never accept it by itself.
    for j in range(6):
        for a, b in gaps(source[:, j] > 0):
            if b - a <= 10 and np.linalg.norm(
                track[b, j] - track[a - 1, j]
            ) < 0.35 + 0.58 * (b - a + 1):
                source[a:b, j] = 4
    fixed = baseline["valid"].any(-1)
    track[fixed] = baseline["xy"][fixed]
    source[fixed] = 1
    return track, source, boxes


def collect(m):
    folder = DEST / m
    folder.mkdir(parents=True, exist_ok=True)
    d, cams = recording(m)
    original = np.load(OUT / m / "coarse.npz")
    old = np.load(OUT / m / "bumper-poses.npz")
    xy, src, feet = positions(m, d, cams, original)
    points = expand(xy)
    sources = np.repeat(src[:-1], 3, axis=0)
    frames = np.arange(360, 10410, 2)
    tr, bearing, ok, uv, scale = (
        np.stack(col, 1).reshape(len(frames), 6, 3, *col[0].shape[1:])
        for col in zip(
            *(geometry(cam, points.reshape(-1, 2), c) for c, cam in enumerate(cams)),
            strict=True,
        )
    )
    # Never project a new square across a hub or put it on a measured neighbour.
    eligible = ok & (sources[..., None] != 0) & ~old["visible"]
    delta = np.linalg.norm(points[:, :, None, :] - points[:, None, :, :], axis=-1)
    competing = (
        (sources[:, None, :] > 0) & (sources[:, None, :] != 4) & ~np.eye(6, dtype=bool)
    )
    clash = ((delta < 0.68) & competing).any(-1)
    speed = np.linalg.norm(np.gradient(points, axis=0), axis=-1)
    eligible &= (~clash & (speed < 0.26))[..., None]
    hubs = hub_prisms(FieldModel.load(cams[0].field_season))
    for c, cam in enumerate(cams):
        u, v = uv[:, :, c].transpose(2, 0, 1)
        if c:
            eligible[:, :, c] &= (
                (v > 782)
                & (v < 1030)
                & (u % 960 > 58)
                & (u % 960 < 902)
                & ((v < 953) | (u < 455) | (u > 1465))
                & (scale[:, :, c] < 300)
            )
        else:
            eligible[:, :, c] &= (v > 194) & (v < 677) & (u > 35) & (u < 1885)
        for i, j in zip(*np.nonzero(eligible[:, :, c])):
            if any(
                occluded_by_hub(cam.camera_center, h, points[i, j], margin=0.08)
                for h in hubs
            ):
                eligible[i, j, c] = False
    # Preserve only measured or visually supported candidates for the new pass.
    print(
        m,
        "sources",
        np.bincount(src.ravel()),
        "search",
        eligible.sum((0, 1)),
        flush=True,
    )
    data = {"frames": frames, "transforms": tr}
    images = read_samples(m, data, eligible)
    np.save(folder / "queries.npy", images)
    np.savez(
        folder / "search.npz",
        xy=points,
        src=sources,
        feet=np.repeat(feet[:-1], 3, axis=0),
        eligible=eligible,
        uv=uv,
        scale=scale,
        bearing=bearing,
        frames=frames,
        teams=TEST[m],
    )


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    for name in sys.argv[1:] or TEST:
        collect(name)
