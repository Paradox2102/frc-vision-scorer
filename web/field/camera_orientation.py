"""Detect horizontal reflections independently in each broadcast panel.

AprilTags are chiral. Read them both ways, without assuming an alliance order,
a particular sideline, or agreement between cameras. A vote changes only the
decoded pixels, never the field coordinate system or the stored recording.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


def _unit_rows(rows):
    rows = rows.astype(np.float32)
    rows -= rows.mean(axis=-1, keepdims=True)
    return rows / np.maximum(1e-6, np.linalg.norm(rows, axis=-1, keepdims=True))


# The two faces visible from each sideline in REBUILT, in image order,
# each with a pair of upright tags. Numbers are from the WPILib layout.
_HUB_FACES = ((27, 18), (5, 8), (11, 2), (21, 24))


@lru_cache(maxsize=1)
def _hub_patterns():
    """Blurred 8x8 cell responses for both orientations of each hub face."""
    family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    patterns = []
    for pair in _HUB_FACES:
        for tid in pair:
            # WPILib's first corner is bottom left, OpenCV prints it top right.
            tag = cv2.aruco.generateImageMarker(family, tid, 80)[::-1, ::-1]
            patterns.append(cv2.GaussianBlur(tag, (31, 31), 7)[5::10, 5::10])
    native = np.array(patterns).reshape(4, 2, 8, 8)
    return _unit_rows(np.stack([native, native[:, ::-1, :, ::-1]]).reshape(2, 4, 2, 64))


def _square_pairs(gray):
    """Find adjacent white-rimmed squares, even when their bits won't decode."""
    ring = np.zeros((24, 24), np.uint8)
    ring[1:23, 1:23] = 255
    ring[4:20, 4:20] = 75
    peaks = []
    for size in range(10, min(34, min(gray.shape) // 2), 2):
        template = cv2.resize(ring, (round(1.5 * size),) * 2, interpolation=cv2.INTER_AREA)
        r = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where((r == cv2.dilate(r, np.ones((9, 9), np.uint8))) & (r > 0.33))
        center = (len(template) - 1) / 2
        peaks.extend((r[y, x], x + center, y + center, size) for y, x in zip(ys, xs))
    found = []
    for _, x, y, size in sorted(peaks, reverse=True)[:300]:
        if not any(abs(x - u) + abs(y - v) < size * 0.65 for u, v, _ in found):
            found.append((x, y, size))
    for x, y, size in found:
        for u, v, other in found:
            if (
                1.8 < (u - x) / ((size + other) / 2) < 2.65
                and abs(y - v) < 0.4 * size
                and abs(size - other) < 0.35 * size
            ):
                yield (x, y), (u, v)


@lru_cache(maxsize=1)
def _sampling_grids():
    """Try small center, shear and foreshortening changes on the cell grid."""
    dx, dy = np.meshgrid((np.arange(8) - 3.5) / 8, (np.arange(8) - 3.5) / 8)
    grids = [
        np.stack((dx * k + dy * shear, h * dy), axis=-1)
        for k in (0.95, 1.05)
        for shear in (-0.15, 0, 0.15)
        for h in (0.85, 1)
    ]
    offsets = [(i, j) for i in (-0.75, 0, 0.75) for j in (-0.75, 0, 0.75)]
    return np.float32(grids)[:, None], np.float32(offsets)[:, None, None, :]


def _cells(gray, center, size):
    grids, offsets = _sampling_grids()
    points = np.float32(center) + offsets + grids * np.float32(size)
    values = cv2.remap(gray, points.reshape(-1, 8, 2), None, cv2.INTER_LINEAR)
    return _unit_rows(values.reshape(-1, 64))


def _hub_hits(gray):
    """For blurry 2026 main feeds only. Require both hubs, correct pair order
    and a margin over the opposite reflection. Never manufacture tag corners
    from these approximate matches for a pose solve.
    """
    patterns = _hub_patterns()
    hits = {}
    for left, right in _square_pairs(gray):
        # Physical pitch of a pair is 14 inches, black square is 6.5 inches.
        size = (right[0] - left[0]) * 6.5 / 14
        cells = np.stack([_cells(gray, p, size) for p in (left, right)])
        scores = np.einsum("ofpc,ptc->ofpt", patterns, cells).max(axis=-1)
        mean = scores.mean(axis=-1)
        flip, face = np.unravel_index(mean.argmax(), mean.shape)
        if (
            mean[flip, face] >= 0.70
            and scores[flip, face].min() >= 0.64
            and mean[flip, face] - mean[1 - flip].max() >= 0.08
        ):
            hits[int(flip), int(face)] = left[0]
    return hits


def _hub_votes(samples):
    # One hub can be occluded when the other is clear. Count distinct frames
    # only after seeing the complementary pair on the same sideline.
    hits = [_hub_hits(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)) for crop in samples]
    positions = {key: x for frame in hits for key, x in frame.items()}
    votes = [set(), set()]
    for (flip, face), x in positions.items():
        partner = (flip, face ^ 1)
        if (
            face % 2 == flip
            and partner in positions
            and positions[partner] - x > samples[0].shape[1] * 0.15
        ):
            votes[flip].update(
                i for i, frame in enumerate(hits) if (flip, face) in frame or partner in frame
            )
    return [len(v) for v in votes]


_HIGHLIGHTS = np.uint8(255 * (np.arange(256) / 255) ** 3)


def _read_sample(crop, name, fm, detect):
    """Read one sample both ways. A retry can recover a vote, never add a second."""
    tags = [fm.tags.keys() & detect(img).keys() for img in (crop, cv2.flip(crop, 1))]
    if any(tags) or fm.tag_family != "tag36h11":
        return tags, False

    # Low-resolution mains lose the edges between cells. On close corner
    # cameras the light areas can be nearly white even inside black cells.
    # Retry every unreadable sample so a switch can contradict earlier votes.
    from web.field.tag_locator import make_roi_detect_fn

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if name == "main":
        gray = cv2.addWeighted(gray, 1.8, cv2.GaussianBlur(gray, (7, 7), 1.8), -0.8, 0)
    else:
        gray = cv2.LUT(gray, _HIGHLIGHTS)
    retry = make_roi_detect_fn(families=fm.tag_family)
    tags = [fm.tags.keys() & retry(img).keys() for img in (gray, cv2.flip(gray, 1))]
    return tags, any(tags)


def inspect_frames(frames, layout, fm):
    """Return JSON-ready evidence and decisions keyed by broadcast panel."""
    from web.field.auto_calibrate import make_detect_fn

    detect = make_detect_fn(families=fm.tag_family)
    report = {}
    for name, cl in layout.items():
        x, y, w, h = cl.crop
        samples = []
        votes = [0, 0]
        ids = [set(), set()]
        enhanced = 0
        for frame in frames:
            crop = frame[y : y + h, x : x + w]
            if crop.shape[:2] != (h, w):
                continue
            if cl.masks:
                crop = crop.copy()
                for mx, my, mw, mh in cl.masks:
                    crop[my : my + mh, mx : mx + mw] = 0
            samples.append(crop)
            reads, recovered = _read_sample(crop, name, fm, detect)
            enhanced += int(recovered)
            for side, tags in enumerate(reads):
                if tags:
                    votes[side] += 1
                    ids[side].update(tags)
        method = "apriltag"
        if (
            max(votes) < 2
            and name == "main"
            and fm.season.startswith("2026-")
            and hasattr(getattr(cv2, "aruco", None), "generateImageMarker")
        ):
            soft = _hub_votes(samples)
            if any(soft):
                method = "hub_patterns"
                votes = [max(a, b) for a, b in zip(votes, soft)]
        # A lone read, a graphic or a camera switch should never flip a match.
        status = "unknown"
        if min(votes) > 0:
            status = "conflict"
        elif max(votes) >= 2:
            status = "mirrored" if votes[1] else "normal"
        report[name] = {
            "status": status,
            "method": method,
            "crop": list(cl.crop),
            "masks": [list(rect) for rect in cl.masks],
            "normal_votes": votes[0],
            "mirrored_votes": votes[1],
            "enhanced_frames": enhanced,
            "tag_ids": sorted(ids[0] | ids[1]),
        }
    return report


def video_samples(path):
    """Use the same recording positions for inference and fault injection."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        # Avoid the opening slate and late-game panel changes.
        for f in sorted({int(n * r) for r in (0.18, 0.30, 0.42, 0.54, 0.66)}):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
    finally:
        cap.release()
    return frames


@lru_cache(maxsize=32)
def _inspect(path, stamp, layout, season):
    from web.field.field_model import FieldModel

    return inspect_frames(
        video_samples(path), {cl.name: cl for cl in layout}, FieldModel.load(season)
    )


def inspect_video(path, layout, season):
    """Cache by recording and layout, never by event or match order."""
    if not season or not path or not Path(path).is_file():
        return {}
    path = Path(path).resolve()
    st = path.stat()
    return _inspect(
        str(path), (st.st_ino, st.st_size, st.st_mtime_ns), tuple(layout.values()), season
    )


@dataclass(frozen=True)
class OrientedVideo:
    path: str
    flips: tuple

    def __str__(self):
        return self.path

    def apply(self, frame):
        """Correct a newly decoded, private composite in place."""
        for (x, y, w, h), masks in self.flips:
            crop = frame[y : y + h, x : x + w]
            if crop.shape[:2] != (h, w):
                continue
            # Graphics are composited *after* the feed is mirrored. Keep them
            # readable at the declared mask coordinates. The pixels hidden
            # beneath them are unavailable in the corrected image.
            saved = [(region, crop[region].copy()) for region in masks]
            for region, _ in saved:
                crop[region] = 0
            cv2.flip(crop, 1, dst=crop)
            for region, graphic in saved:
                crop[region] = graphic
        return frame


def oriented(path, report):
    if not path or not report:
        return path
    flips = []
    for name, decision in report.items():
        if decision["status"] != "mirrored":
            continue
        x, y, w, h = decision["crop"]
        protected = list(decision.get("masks", ()))
        # Some legacy crops share a strip of pixels at the divider. Never
        # exchange content between neighboring panels or flip a strip twice.
        for other, panel in report.items():
            if other != name:
                u, v, a, b = panel["crop"]
                protected.append((u - x, v - y, a, b))
        masks = tuple(
            np.s_[max(0, v) : min(h, v + b), max(0, u) : min(w, u + a)]
            for u, v, a, b in protected
            if u < w and v < h and u + a > 0 and v + b > 0
        )
        flips.append(((x, y, w, h), masks))
    return OrientedVideo(str(path), tuple(flips)) if flips else path


class _Capture:
    """Keep the same pixels for read(), sparse grab/retrieve and later seeks."""

    def __init__(self, cap, video):
        self.cap = cap
        self.video = video

    def __getattr__(self, key):
        return getattr(self.cap, key)

    def read(self):
        ok, img = self.cap.read()
        return ok, self.video.apply(img) if ok else img

    def retrieve(self):
        ok, img = self.cap.retrieve()
        return ok, self.video.apply(img) if ok else img


def open_capture(video):
    cap = cv2.VideoCapture(str(video))
    return _Capture(cap, video) if isinstance(video, OrientedVideo) else cap
