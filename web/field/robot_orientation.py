"""Replay-only bumper tracking. Field angles are CCW from +X, in radians internally."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from scripts.heading import appearance, turn_flow
from scripts.heading.bumper_style import project
from scripts.heading.curie import geometry
from scripts.heading.recover_overlay import confidence
from scripts.heading.turn_track import path
from web import hud_labels
from web.field.calibration import CameraCalibration
from web.field.occlusion import hub_prisms, occluded_by_hub

# A square repeats every quarter turn. Fit only that interval, with a small
# screen-space translation to account for errors in the tracked ground point.
ANGLES = np.deg2rad(np.arange(0, 90, 5))
SHIFTS = np.mgrid[-12:13:4, -8:9:4].reshape(2, -1).T.astype(np.float32)
COST = 0.13 * ((SHIFTS / [12, 8]) ** 2).sum(-1)
SAMPLES = np.linspace(0.06, 0.94, 9, dtype=np.float32)


def fit_square(tile, red, cal, xy, transform):
    """Register projected near faces against a narrow strip of bumper fabric."""
    b, g, r = cv2.split(tile.astype(np.float32))
    if red:
        ink = (r - np.maximum(g, b) - 10) / 34 * np.clip((b - 0.38 * g - 3) / 14, 0, 1)
    else:
        ink = (b - np.maximum(r, g) - 9) / 32
    mass = (ink[43:77, 18:78] > 0.32).mean()
    if not 0.022 < mass < 0.36:
        return None
    band = cv2.GaussianBlur(np.clip(ink, 0, 1), (7, 7), 1.45)
    # Discount broad patches of field color, as in recover_evidence.fabric.
    response = band - 0.55 * np.roll(band, -9, 0) - 0.17 * np.roll(band, 10, 0)
    try:
        rings = project(cal, xy, ANGLES)
    except ValueError:
        return None  # projection crosses the lens fold
    basis = transform[:, :2]
    mid = np.float32((rings[:, 1] - transform[:, 2]) @ np.linalg.inv(basis).T)
    vec = np.roll(mid, -1, axis=1) - mid
    weights = np.maximum(0, -vec[:, :, 0])
    weights /= np.maximum(1, weights.sum(1, keepdims=True))
    lines = mid[:, :, None] + vec[:, :, None] * SAMPLES[:, None]
    points = lines.reshape(len(ANGLES), 1, -1, 2) + SHIFTS[None, :, None, :]
    values = cv2.remap(
        response, points.reshape(-1, 4 * len(SAMPLES), 2), None, cv2.INTER_LINEAR
    )
    faces = values.reshape(len(ANGLES), len(SHIFTS), 4, -1).mean(-1)
    scores = (faces * weights[:, None]).sum(-1) - COST
    peak = scores.max(1)
    best = peak.argmax()
    if peak[best] < 0.11:
        return None
    likelihood = np.exp((peak - peak[best]) / 0.04)
    moment = np.average(np.exp(4j * ANGLES), weights=likelihood)
    return peak[best], moment, basis @ SHIFTS[scores[best].argmax()]


@dataclass
class View:
    name: str
    cal: CameraCalibration
    score: float
    axis: complex
    shift: np.ndarray
    bearing: float
    appearance: np.ndarray = field(default_factory=lambda: np.zeros(3, complex))


@dataclass
class Sample:
    index: int
    frame: int
    slot: str
    team: str | None
    red: bool
    xy: np.ndarray
    views: list = field(default_factory=list)
    rate: float = 0
    trust: float = 0


def robots(frame, index, corrections, roster):
    """Follow the same effective identity as the HUD, including reviewed labels."""
    rows = {r["slot"]: r for r in frame.get("robots", []) if r.get("slot")}
    labels = {
        s: hud_labels.final_label(
            r.get("team_number"), r.get("confirmed"), corrections.get(s)
        )[0]
        for s, r in rows.items()
    }
    counts = Counter(labels.values())
    result = []
    for slot, row in rows.items():
        xy = np.asarray(row.get("field_pos"), dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            continue
        alliance = hud_labels.resolved_alliance(row, rows, corrections, roster)
        if alliance not in ("red", "blue"):
            continue
        team = labels[slot]
        if counts[team] != 1 or (roster and team not in roster):
            team = None
        result.append(
            Sample(index, frame["frame_num"], slot, team, alliance == "red", xy)
        )
    return result


def decode(samples, fps):
    """Run the turn decoder on its 30 Hz clock, using actual source-frame gaps."""
    ticks = np.rint([(s.frame - samples[0].frame) * 30 / fps for s in samples]).astype(
        int
    )
    length = ticks[-1] + 1
    evidence = np.zeros((length, 1, 3), complex)
    rate = np.zeros((length, 1))
    trust = np.zeros_like(rate)
    visible = np.zeros((len(samples), 1, 2), bool)
    for i, (t, sample) in enumerate(zip(ticks, samples, strict=True)):
        views = sample.views
        if not views:
            continue
        weights = [v.score * (1 if v.name == "main" else 0.66) for v in views]
        net = np.average([v.appearance for v in views], axis=0, weights=weights)
        axis = np.average([v.axis for v in views], weights=weights)
        net[2] += axis * (0.55 if abs(net[0]) > 0.2 else 1.5)
        evidence[t, 0] = net
        for v in views:
            visible[i, 0, int(v.name != "main")] = True
        if i:
            dt = max(1, t - ticks[i - 1])
            rate[t - dt + 1 : t + 1] = sample.rate / dt
            trust[t - dt + 1 : t + 1] = sample.trust
    yaw = path(evidence, rate, trust)[ticks]
    directed = confidence(evidence[ticks, :, 0], yaw, visible)
    return yaw[:, 0], directed[:, 0]


class Tracker:
    """Consume unannotated source frames as the normal HUD renderer decodes them."""

    def __init__(self, static, ctx, match, fps, warnings):
        self.cameras = []
        for spec in static["orientation_cameras"]:
            cal = CameraCalibration.from_json(spec["calibration"])
            if cal.camera_center is not None:
                self.cameras.append((spec, cal))
        self.ctx = ctx
        self.prisms = hub_prisms(ctx.field_model)
        self.crops = {v["name"]: v for v in ctx.views}
        self.fps = fps
        self.match = match
        self.tracks = defaultdict(list)
        self.previous = {}
        self.pending = []
        self.pack = appearance.select_pack(match)
        if (
            self.pack
            and static.get("event_key")
            and match.split("_", 1)[0] != static["event_key"]
        ):
            self.pack = None
        self.models = None
        self.warnings = warnings
        self.sources = []

    def _predict(self):
        if not self.pending:
            return
        try:
            directory, teams, sources = self.pack
            if self.models is None:
                import torch

                # This runs in the HUD subprocess, which can overlap the next
                # scoring job. Keep its models and batches off the scoring GPU.
                torch.set_num_threads(min(4, torch.get_num_threads()))
                self.models = appearance.load_models(directory, len(teams), "cpu")
            views, tiles, heads = zip(*self.pending, strict=True)
            moments, quality = appearance.predict_tiles(
                self.models,
                np.stack(tiles),
                list(heads),
                np.array([v.bearing for v in views]),
            )
            for view, m, q in zip(views, moments, quality, strict=True):
                view.appearance = m * q
            self.sources = sources
        except (ImportError, OSError, KeyError, ValueError, RuntimeError) as exc:
            self.warnings.append(
                f"Team orientation model unavailable ({type(exc).__name__})"
            )
            self.pack = None
        self.pending.clear()

    def _motion(self, sample, tile, view):
        """Measure signed rotation with optical flow on consecutive main crops."""
        key = sample.slot, sample.team, sample.red
        gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
        mask, quality, body = turn_flow.regions(tile, sample.red)
        before = self.previous.get(key)
        self.previous[key] = sample, view, gray, mask, quality, body
        if not before:
            return
        prev, old, img, ink, q, region = before
        if (
            prev.index + 1 != sample.index
            or view.cal is not old.cal
            or sample.frame - prev.frame > self.fps * 0.22
        ):
            return
        center = view.cal.camera_center
        h = center[2] - np.array([0.13, 0.39])
        sine = h / np.sqrt(np.sum((prev.xy - center[:2]) ** 2) + h**2)
        if min(sine) < 0.09:
            return
        delta, w = (0, 0)
        if min(q, quality) >= 0.05:
            delta, w = turn_flow.track(img, gray, ink, sine[0], mask)
        if w < 0.15:
            delta, w = turn_flow.track(img, gray, region, sine[1])
            w *= 0.65
        sample.rate = delta + np.angle(np.exp(1j * (view.bearing - old.bearing)))
        sample.trust = w

    def observe(self, img, frame, index, line, corrections):
        samples = robots(frame, index, corrections, self.ctx.roster_alliance)
        if not samples or not line:
            return
        fn = frame["frame_num"]
        xy = np.stack([s.xy for s in samples])
        for spec, cal in self.cameras:
            name = spec["name"]
            if (
                (spec.get("start") is not None and fn < spec["start"])
                or (spec.get("end") is not None and fn >= spec["end"])
                or any(a <= fn <= b for a, b in self.ctx.camera_gaps.get(name, []))
            ):
                continue
            if name == "main":
                x, y, w, h = self.ctx.main_crop or (
                    0,
                    0,
                    img.shape[1],
                    self.ctx.overhead_height,
                )
                entries = line.get("main") or []
                masks = cal.masks
            else:
                info = self.crops[name]
                x, y, w, h = info["crop"]
                entries = (line.get("corners") or {}).get(name) or []
                masks = info.get("masks") or []
            tr, bearing, valid, uv, scale = geometry(cal, xy, 0, panel=(0, 0, w, h))
            panel = img[y : y + h, x : x + w]
            for j in np.flatnonzero(valid):
                s = samples[j]
                u, v = uv[j]
                size = scale[j]
                if any(
                    occluded_by_hub(cal.camera_center, p, s.xy) for p in self.prisms
                ):
                    continue
                if any(
                    mx - 0.4 * size < u < mx + mw + 0.4 * size
                    and my - 0.42 * size < v < my + mh
                    for mx, my, mw, mh in masks
                ):
                    continue
                # A foreground robot can carry the same color. Reject its shadow
                # even if the tracker is still coasting on a plausible position.
                delta = np.abs(uv - uv[j])
                if np.any(
                    valid
                    & (scale > 1.05 * size)
                    & (delta[:, 0] < 0.58 * scale)
                    & (delta[:, 1] < 0.42 * scale)
                ):
                    continue
                seen = any(
                    e.get("slot") == s.slot and not e.get("ghost") for e in entries
                )
                close = valid & (np.linalg.norm(delta, axis=1) < 0.52 * (scale + size))
                if not seen and close.sum() > 1:
                    continue
                tile = cv2.warpAffine(
                    panel,
                    tr[j],
                    (96, 96),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                )
                fit = fit_square(tile, s.red, cal, s.xy, tr[j])
                if fit is None:
                    continue
                score, axis, shift = fit
                if not seen and (score < 0.24 or abs(axis) < 0.2):
                    continue
                view = View(name, cal, score, axis, shift, bearing[j])
                s.views.append(view)
                if name == "main":
                    self._motion(s, tile, view)
                if self.pack and s.team in self.pack[1]:
                    self.pending.append(
                        (
                            view,
                            cv2.resize(tile, (64, 64), interpolation=cv2.INTER_AREA),
                            self.pack[1].index(s.team),
                        )
                    )
                    if len(self.pending) >= 128:
                        self._predict()
        for s in samples:
            self.tracks[s.slot, s.team, s.red].append(s)

    def finish(self, frames):
        self._predict()
        data = [{"frame_num": f["frame_num"], "robots": []} for f in frames]
        overlays = [[] for _ in frames]
        for track in self.tracks.values():
            start = last_seen = None
            for i, sample in enumerate(track):
                if not sample.views:
                    continue
                if start is not None:
                    a = track[last_seen]
                    dt = (sample.frame - a.frame) / self.fps
                    # Cross a brief loss of fabric only on the same continuous
                    # slot and label. Do not paint any unsupported frames.
                    if (
                        dt > 0.35
                        or sample.index - a.index != i - last_seen
                        or np.linalg.norm(sample.xy - a.xy) > 0.4 + 7 * dt
                    ):
                        self._segment(track[start : last_seen + 1], data, overlays)
                        start = None
                if start is None:
                    start = i
                last_seen = i
            if start is not None:
                self._segment(track[start : last_seen + 1], data, overlays)
        return data, overlays

    def _segment(self, samples, data, overlays):
        if len(samples) < 2:
            return
        yaw, directed = decode(samples, self.fps)
        # Smooth translations separately in each steady camera segment.
        groups = defaultdict(list)
        for i, sample in enumerate(samples):
            for view in sample.views:
                groups[id(view.cal)].append((i, view))
        reported = defaultdict(list)
        for pairs in groups.values():
            shifts = gaussian_filter1d(
                np.stack([v.shift for _, v in pairs]), 0.65, axis=0
            )
            for (i, view), shift in zip(pairs, shifts, strict=True):
                s = samples[i]
                if (
                    not directed[i]
                    and max(max(abs(v.axis), abs(v.appearance[2])) for v in s.views)
                    < 0.16
                ):
                    continue
                try:
                    ring = project(view.cal, s.xy, yaw[i])[0] + shift
                except ValueError:
                    continue
                overlays[s.index].append((view.name, ring, s.red, bool(directed[i])))
                reported[i].append(view.name)
        for i, cameras in reported.items():
            s = samples[i]
            deg = float(np.rad2deg(yaw[i]))
            data[s.index]["robots"].append(
                {
                    "slot": s.slot,
                    "team_number": s.team,
                    "views": cameras,
                    "axis_deg": round(deg % 90, 2) % 90,
                    "heading_deg": round(deg % 360, 2) % 360 if directed[i] else None,
                }
            )
