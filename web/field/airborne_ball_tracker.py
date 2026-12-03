"""Adaptive high-Hz (60 Hz) ballistic airborne ball tracker & shot counter.

Only wakes up when ``FuelLaunchDetector`` flags an active or candidate shooter /
passer (staying at 0 ms/frame when no robot is launching). Once triggered, it
tracks individual airborne FUEL balls across consecutive 1/60 s frames (or
de-interlaced half-fields on 30i-in-60p broadcasts) inside a lightweight union
ROI covering active launch corridors + the 3-D projected HUB top hopper entrance:

  1. Extracts moving yellow airborne blobs in the ROI (handling both 30i
     interlaced half-fields with near-duplicate frame skipping, and true
     progressive 60p frames).
  2. Links detections frame-to-frame with a 2-D ballistic predictor
     (``u' = u + vu*dt``, ``v' = v + vv*dt + 0.5*g_px*dt^2``, with ``g_px``
     derived directly from the calibrated camera's vertical pixel/metre scale).
  3. Traces each ball's initial trajectory backward to the launching robot's
     top edge to identify **who shot it** — and explicitly flags
     ``ambiguous=True`` when two same-alliance shooters overlap along the
     launch ray so downstream attribution knows visual separation isn't
     feasible.
  4. Projects the 3-D HUB top hopper opening into each view with a generous
     acceptance margin: any ball arcing relatively near the top hopper entrance
     is assumed to go in (``hub_bound=True``) and counted toward per-robot shot
     counts, fire rates (balls/s), and total balls in the air.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Mapping, Optional, Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from web.field.floor_fuel import FloorFuelConfig, ViewSpec, score_yellow_fuel
from web.field.fuel_launch import (
    FuelLaunchConfig,
    _absdiff_max,
    _hub_targets_2026,
    is_interlaced_frame,
    project_robot_fallback_box,
)


@dataclass
class AirborneTrackerConfig:
    # Airborne yellow chroma (slightly softer than carpet fuel to catch motion blur)
    hue_lo_0: float = 15.0
    hue_lo_1: float = 19.0
    hue_hi_1: float = 37.0
    hue_hi_0: float = 43.0
    sat_lo: float = 50.0
    sat_hi: float = 110.0
    val_lo: float = 60.0
    val_hi: float = 115.0
    lab_b_lo: float = 136.0
    lab_b_hi: float = 154.0
    lab_a_hi_1: float = 148.0
    lab_a_hi_0: float = 165.0

    # High-Hz motion & blob geometry
    motion_diff_min: float = 19.0
    yellow_on_thresh: float = 0.28
    yellow_off_max: float = 0.22
    yellow_delta_min: float = 0.14    # allows tight streams where ball #2 enters behind ball #1
    blob_area_min_px: float = 6.0
    blob_area_max_px: float = 1400.0
    blob_max_aspect: float = 4.5
    ball_diam_m: float = 0.15

    # Adaptive high-Hz gating & interlaced duplicate handling
    target_hz: float = 60.0           # max tracking rate (capped at video_fps when lower, e.g. 24/30 fps)
    trigger_shoot_thresh: float = 0.24
    trigger_pass_thresh: float = 0.22
    hold_after_s: float = 0.80        # keep tracking at high Hz after last trigger so balls reach hub
    lookback_s: float = 0.22          # ring buffer replayed on burst start
    duplicate_frame_diff_max: float = 1.20

    # Ballistic multi-ball tracker (image space, px & px/s)
    gravity_mps2: float = 9.81
    default_px_per_m: float = 72.0
    base_gate_px: float = 24.0
    speed_gate_frac: float = 0.48
    max_speed_px_s: float = 2800.0
    min_track_hits: int = 4           # >=4 consecutive 60 Hz hits (~67 ms) kills noise fragments
    min_displacement_px: float = 34.0
    max_missed_steps: int = 4         # ~67 ms coasting across crossings / trusses (prevents track splits)
    pos_alpha: float = 0.65
    vel_alpha: float = 0.45
    main_only_high_hz: bool = True    # track at 60 Hz on main view (4x faster & eliminates multi-cam double counts)

    # 3-D HUB top hopper entrance & shooter ownership
    hub_rim_z_m: float = 1.85
    hub_rim_radius_m: float = 0.62
    hopper_tol_mult: float = 1.65     # generous acceptance around top hopper entrance
    hopper_min_radius_px: float = 38.0
    hopper_extrap_s: float = 0.72     # forward ballistic lookahead into hopper entrance (covers high arcs)
    corridor_up_m: float = 3.60
    origin_max_d_norm: float = 1.85
    origin_ambig_margin: float = 0.45  # 2nd same-alliance shooter within 0.45*bw along backward ray => ambiguous
    min_launch_rise_px: float = 12.0   # ball must genuinely arc upward (kills hub-exit falling balls!)
    min_launch_rise_px_s: float = 85.0
    dedup_window_s: float = 0.055     # dedup cross-view duplicates (same-view requires spatial overlap)

    def to_dict(self) -> dict:
        return asdict(self)


def _air_cfg(cfg: AirborneTrackerConfig) -> FloorFuelConfig:
    return FloorFuelConfig(
        hue_lo_0=cfg.hue_lo_0, hue_lo_1=cfg.hue_lo_1,
        hue_hi_1=cfg.hue_hi_1, hue_hi_0=cfg.hue_hi_0,
        sat_lo=cfg.sat_lo, sat_hi=cfg.sat_hi,
        val_lo=cfg.val_lo, val_hi=cfg.val_hi,
        lab_b_lo=cfg.lab_b_lo, lab_b_hi=cfg.lab_b_hi,
        lab_a_hi_1=cfg.lab_a_hi_1, lab_a_hi_0=cfg.lab_a_hi_0,
    )


@dataclass
class CountedBallEvent:
    """One confirmed airborne ball counted at high Hz."""
    event_id: int
    t_launch: float
    t_end: float
    view: str
    kind: str                          # "shooting" | "passing" | "airborne"
    alliance: Optional[str]
    robot: Optional[str]
    ambiguous: bool
    hub_bound: bool
    min_hopper_norm_dist: float
    multiplicity: int = 1
    hits: int = 0
    origin_cost: float = 9.99
    points_uv: list[list[int]] = field(default_factory=list)
    robot_pos: Optional[list[float]] = None
    robot_pos_alliance: Optional[list[float]] = None

    def to_dict(self) -> dict:
        d = {
            "id": int(self.event_id),
            "t_launch": round(float(self.t_launch), 3),
            "t_end": round(float(self.t_end), 3),
            "view": self.view,
            "kind": self.kind,
            "alliance": self.alliance,
            "robot": self.robot,
            "ambiguous": bool(self.ambiguous),
            "hub_bound": bool(self.hub_bound),
            "hopper_dist": round(float(self.min_hopper_norm_dist), 3),
            "mult": int(self.multiplicity),
            "hits": int(self.hits),
        }
        if self.robot_pos is not None:
            d["robot_pos"] = self.robot_pos
        if self.robot_pos_alliance is not None:
            d["robot_pos_alliance"] = self.robot_pos_alliance
        if self.points_uv:
            d["pts"] = self.points_uv
        return d


@dataclass
class _BallTrack:
    track_id: int
    view: str
    u: float
    v: float
    vu: float = 0.0
    vv: float = 0.0
    g_px: float = 700.0
    area_px: float = 40.0
    hits: int = 1
    missed: int = 0
    t_first: float = 0.0
    t_last: float = 0.0
    points: list[tuple[float, float, float]] = field(default_factory=list)
    origin_robot: Optional[str] = None
    origin_alliance: Optional[str] = None
    origin_kind: str = "airborne"
    origin_cost: float = 9.99
    origin_ambiguous: bool = False
    origin_xy: Optional[tuple[float, float]] = None
    hub_bound: bool = False
    hub_alliance: Optional[str] = None
    min_hopper_dist: float = 99.0
    emitted: bool = False


class AirborneBallTracker:
    """Adaptive high-Hz multi-ball ballistic tracker for shooting & passing."""

    def __init__(
        self,
        field_dims: tuple[float, float],
        views: Sequence[ViewSpec],
        cfg: Optional[AirborneTrackerConfig] = None,
        prisms: Sequence = (),
        alliance_zone_x: Optional[float] = None,
        video_fps: Optional[float] = None,
    ):
        self.L, self.W = float(field_dims[0]), float(field_dims[1])
        self.cfg = cfg or AirborneTrackerConfig()
        self.video_fps: float = float(self.cfg.target_hz)
        self.effective_hz: float = float(self.cfg.target_hz)
        self.set_video_fps(video_fps)
        self.views: dict[str, ViewSpec] = {v.name: v for v in views}
        self.alliance_zone_x = float(alliance_zone_x) if alliance_zone_x is not None else 4.03
        self.hub_targets = _hub_targets_2026((self.L, self.W), prisms, self.cfg.hub_rim_z_m)

        # Precompute projected 3-D hopper top opening ellipses & vertical pixel/m scale per view
        self._hopper_regions: dict[str, dict[str, tuple[float, float, float, float]]] = {}
        self._view_px_per_m: dict[str, float] = {}
        for vname, vspec in self.views.items():
            self._hopper_regions[vname] = self._compute_hopper_regions(vspec)
            self._view_px_per_m[vname] = self._estimate_px_per_m(vspec)

        self._tracks: dict[str, dict[int, _BallTrack]] = {vname: {} for vname in self.views}
        self._next_track_id: int = 1
        self._next_event_id: int = 1

        # High-Hz activation state & cached robot context
        self._active_until_t: float = -1e9
        self._active_alliances: set[str] = set()
        self._last_launch_states: dict[str, dict] = {}
        self._last_robots_by_view: dict[str, list[dict]] = {}
        self._last_all_robot_boxes: dict[str, list] = {}
        self._last_person_boxes: dict[str, list] = {}

        # Per-view previous slice for frame differencing / duplicate detection
        self._prev_raw: dict[str, tuple[float, np.ndarray]] = {}
        self._prev_field: dict[str, tuple[float, np.ndarray]] = {}
        self._view_interlaced: dict[str, bool] = {}

        # Recorded outputs
        self.events: list[CountedBallEvent] = []
        self.air_samples: list[tuple[float, dict[str, int]]] = []
        self.high_hz_steps: int = 0
        self._recent_emitted: list[tuple[float, Optional[str], Optional[str], str]] = []

    def reset(self) -> None:
        for d in self._tracks.values():
            d.clear()
        self._next_track_id = 1
        self._next_event_id = 1
        self._active_until_t = -1e9
        self._active_alliances.clear()
        self._last_launch_states.clear()
        self._last_robots_by_view.clear()
        self._last_all_robot_boxes.clear()
        self._last_person_boxes.clear()
        self._prev_raw.clear()
        self._prev_field.clear()
        self._view_interlaced.clear()
        self.events.clear()
        self.air_samples.clear()
        self.high_hz_steps = 0
        self._recent_emitted.clear()

    def set_video_fps(self, video_fps: Optional[float]) -> float:
        """Configure the source video frame rate and cap ``effective_hz`` to it.

        Returns the resulting ``effective_hz = min(cfg.target_hz, video_fps)``.
        """
        target = max(1.0, float(self.cfg.target_hz))
        if video_fps is not None and math.isfinite(float(video_fps)) and float(video_fps) > 0.0:
            self.video_fps = float(video_fps)
        else:
            self.video_fps = target
        self.effective_hz = max(1.0, min(target, self.video_fps))
        return self.effective_hz

    @property
    def lookback_frames(self) -> int:
        """Number of raw frames to retain in the pre-burst lookback ring buffer."""
        return max(3, int(round(self.cfg.lookback_s * self.effective_hz)))

    @property
    def effective_min_track_hits(self) -> int:
        """Minimum hits scaled to ``effective_hz`` so 24/30 fps preserves ~50–80 ms span."""
        base = int(self.cfg.min_track_hits)
        if base <= 2 or self.effective_hz >= 55.0:
            return base
        target_span_s = (base - 1) / 60.0
        scaled = 1 + int(math.ceil(target_span_s * self.effective_hz - 1e-6))
        return max(2, min(base, scaled))

    @property
    def effective_max_missed_steps(self) -> int:
        """Maximum coasting steps scaled to ``effective_hz`` (~67–83 ms across trusses)."""
        base = int(self.cfg.max_missed_steps)
        if base <= 1 or self.effective_hz >= 55.0:
            return base
        scaled = int(math.ceil(base * (self.effective_hz / 60.0) - 1e-6))
        return max(2, min(base, scaled))

    def _compute_hopper_regions(self, vspec: ViewSpec) -> dict[str, tuple[float, float, float, float]]:
        """Project each alliance's 3-D HUB top hopper opening into ``(hu, hv, rx, ry)``."""
        cal = vspec.cal
        w, h = cal.image_size
        out: dict[str, tuple[float, float, float, float]] = {}
        r_m = self.cfg.hub_rim_radius_m
        for alliance, (hx, hy, hz) in self.hub_targets.items():
            c_uv = cal.field_to_image_visible((hx, hy, hz), margin_px=250.0, image_size=(w, h))
            if c_uv is None:
                continue
            cu, cv_ = float(c_uv[0]), float(c_uv[1])
            us, vs = [cu], [cv_]
            for ang in np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False):
                px = hx + r_m * math.cos(float(ang))
                py = hy + r_m * math.sin(float(ang))
                for dz in (-0.18, 0.25):
                    uv = cal.field_to_image_visible((px, py, hz + dz), margin_px=300.0, image_size=(w, h))
                    if uv is not None:
                        us.append(float(uv[0]))
                        vs.append(float(uv[1]))
            rx = max(self.cfg.hopper_min_radius_px, 0.5 * (max(us) - min(us)) * self.cfg.hopper_tol_mult)
            ry = max(self.cfg.hopper_min_radius_px, 0.5 * (max(vs) - min(vs)) * self.cfg.hopper_tol_mult)
            out[alliance] = (cu, cv_, rx, ry)
        return out

    def _estimate_px_per_m(self, vspec: ViewSpec) -> float:
        cal = vspec.cal
        w, h = cal.image_size
        vals = []
        for hx, hy, hz in self.hub_targets.values():
            p0 = cal.field_to_image_visible((hx, hy, 0.5), margin_px=300.0, image_size=(w, h))
            p1 = cal.field_to_image_visible((hx, hy, 1.5), margin_px=300.0, image_size=(w, h))
            if p0 is not None and p1 is not None:
                d = abs(float(p0[1]) - float(p1[1]))
                if 15.0 <= d <= 300.0:
                    vals.append(d)
        return float(np.median(vals)) if vals else self.cfg.default_px_per_m

    def _local_px_per_m(self, vspec: ViewSpec, x: float, y: float) -> float:
        w, h = vspec.cal.image_size
        p0 = vspec.cal.field_to_image_visible((x, y, 0.5), margin_px=200.0, image_size=(w, h))
        p1 = vspec.cal.field_to_image_visible((x, y, 1.5), margin_px=200.0, image_size=(w, h))
        if p0 is not None and p1 is not None:
            d = abs(float(p0[1]) - float(p1[1]))
            if 15.0 <= d <= 300.0:
                return d
        return self._view_px_per_m.get(vspec.name, self.cfg.default_px_per_m)

    def update_launch_state(
        self,
        t_s: float,
        launch_states: Mapping[str, dict],
        robots_by_view: Mapping[str, Sequence[dict]],
        person_boxes: Optional[Mapping[str, Sequence]] = None,
        all_robot_boxes: Optional[Mapping[str, Sequence]] = None,
    ) -> bool:
        """Refresh active shooter/passer context from the ~10 Hz launch detector.

        Returns ``True`` if high-Hz ball tracking should be active right now.
        """
        self._last_launch_states = dict(launch_states or {})
        self._last_robots_by_view = {k: list(v) for k, v in (robots_by_view or {}).items()}
        if person_boxes is not None:
            self._last_person_boxes = {k: list(v) for k, v in person_boxes.items()}
        if all_robot_boxes is not None:
            self._last_all_robot_boxes = {k: list(v) for k, v in all_robot_boxes.items()}

        triggered = False
        trig_alliances: set[str] = set()
        for st in self._last_launch_states.values():
            act = st.get("action")
            s_sc = float(st.get("shoot_score") or 0.0)
            p_sc = float(st.get("pass_score") or 0.0)
            if (
                act in ("shooting", "passing")
                or s_sc >= self.cfg.trigger_shoot_thresh
                or p_sc >= self.cfg.trigger_pass_thresh
            ):
                triggered = True
                if st.get("alliance") in ("blue", "red"):
                    trig_alliances.add(str(st["alliance"]))

        if triggered:
            self._active_until_t = max(self._active_until_t, float(t_s) + self.cfg.hold_after_s)
            self._active_alliances.update(trig_alliances)
        elif float(t_s) > self._active_until_t:
            # Burst ended: finalize any lingering tracks cleanly
            self.flush()
            self._active_alliances.clear()
            self._prev_raw.clear()
            self._prev_field.clear()

        return self.is_high_hz_active(t_s)

    def is_high_hz_active(self, t_s: float) -> bool:
        return float(t_s) <= self._active_until_t

    def _compute_view_roi(
        self,
        vspec: ViewSpec,
        robots: Sequence[dict],
    ) -> Optional[tuple[int, int, int, int]]:
        """Union ROI ``(x0, y0, x1, y1)`` covering active launch corridors + hub hopper."""
        w, h = vspec.cal.image_size
        xs0, ys0, xs1, ys1 = [], [], [], []
        active_alliances = set(self._active_alliances)

        for r in robots:
            rk = r["key"]
            st = self._last_launch_states.get(rk) or {}
            s_sc = float(st.get("shoot_score") or 0.0)
            p_sc = float(st.get("pass_score") or 0.0)
            act = st.get("action", "idle")
            if not (
                act in ("shooting", "passing")
                or s_sc >= self.cfg.trigger_shoot_thresh * 0.75
                or p_sc >= self.cfg.trigger_pass_thresh * 0.75
            ):
                continue
            box = r.get("box")
            if box is None:
                box = project_robot_fallback_box(vspec.cal, float(r["x"]), float(r["y"]), (w, h))
            if box is None:
                continue
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw, bh = max(16.0, x2 - x1), max(16.0, y2 - y1)
            xs0.append(x1 - 2.2 * bw)
            xs1.append(x2 + 2.2 * bw)
            ceil_uv = vspec.cal.field_to_image_visible(
                (float(r["x"]), float(r["y"]), self.cfg.corridor_up_m),
                margin_px=200.0, image_size=(w, h),
            )
            cy0 = min(y1 - 2.6 * bh, float(ceil_uv[1]) - 30.0) if ceil_uv is not None else (y1 - 2.8 * bh)
            ys0.append(cy0)
            ys1.append(y1 + 0.35 * bh)
            al = str(r.get("alliance") or st.get("alliance") or "")
            if al in ("blue", "red"):
                active_alliances.add(al)

        hoppers = self._hopper_regions.get(vspec.name) or {}
        for al in active_alliances:
            reg = hoppers.get(al)
            if reg is not None:
                hu, hv, rx, ry = reg
                xs0.append(hu - rx * 1.35)
                xs1.append(hu + rx * 1.35)
                ys0.append(hv - ry * 1.65)
                ys1.append(hv + ry * 1.15)

        if not xs0:
            return None
        rx0 = max(0, int(math.floor(min(xs0))))
        ry0 = max(0, int(math.floor(min(ys0))))
        rx1 = min(w, int(math.ceil(max(xs1))))
        ry1 = min(h, int(math.ceil(max(ys1))))
        # Even vertical alignment preserves interlaced scanline parity
        if ry0 % 2 != 0:
            ry0 = max(0, ry0 - 1)
        if (ry1 - ry0) % 2 != 0:
            ry1 = min(h, ry1 + 1)
        if (rx1 - rx0) < 24 or (ry1 - ry0) < 24:
            return None
        return rx0, ry0, rx1, ry1

    def _extract_roi_blobs(
        self,
        a_roi: np.ndarray,
        b_roi: np.ndarray,
        roi: tuple[int, int, int, int],
        y_scale: float,
        y_offset: float,
        static_masks: Sequence,
        exclude_boxes: Sequence,
    ) -> list[tuple[float, float, float]]:
        """Extract moving yellow airborne blobs arriving in ``b_roi`` -> ``[(u, v, area_full), ...]``."""
        cfg = self.cfg
        rx0, ry0, rx1, ry1 = roi
        mh, mw = b_roi.shape[:2]
        if a_roi.shape != b_roi.shape:
            a_roi = cv2.resize(a_roi, (mw, mh), interpolation=cv2.INTER_AREA)

        diff = _absdiff_max(a_roi, b_roi)
        allow = np.ones((mh, mw), np.uint8)
        inv_ys = 1.0 / y_scale
        for m in static_masks or ():
            mx0 = max(0, int(m[0]) - rx0)
            mx1 = min(mw, int(m[0] + m[2]) - rx0)
            my0 = max(0, int((float(m[1]) - ry0 - y_offset) * inv_ys))
            my1 = min(mh, int((float(m[1] + m[3]) - ry0) * inv_ys) + 1)
            if mx1 > mx0 and my1 > my0:
                allow[my0:my1, mx0:mx1] = 0
        for box in exclude_boxes or ():
            if box is None or len(box) < 4:
                continue
            bx0 = max(0, int(box[0]) - rx0)
            bx1 = min(mw, int(box[2]) - rx0)
            # Keep the top 15% lip of robot boxes unmasked so balls leaving the shooter are caught early,
            # while masking balls bouncing inside the robot's hopper/chassis (prevents internal blob explosion)
            bh = max(1.0, float(box[3]) - float(box[1]))
            by0_px = float(box[1]) + 0.15 * bh
            by0 = max(0, int((by0_px - ry0 - y_offset) * inv_ys))
            by1 = min(mh, int((float(box[3]) - ry0) * inv_ys) + 1)
            if bx1 > bx0 and by1 > by0:
                allow[by0:by1, bx0:bx1] = 0

        # Fast uint8 BGR yellow superset pre-filter before full HSV+Lab scoring
        b_ch = b_roi[:, :, 0]
        g_ch = b_roi[:, :, 1]
        r_ch = b_roi[:, :, 2]
        yellow_cand = (
            (r_ch >= 55) & (g_ch >= 50)
            & (cv2.subtract(r_ch, b_ch) >= 10)
            & (cv2.subtract(g_ch, b_ch) >= 8)
        )
        moving = (diff >= cfg.motion_diff_min) & (allow > 0) & yellow_cand
        my_i, mx_i = np.nonzero(moving)
        if len(mx_i) == 0:
            return []

        air_cfg = _air_cfg(cfg)
        n = len(mx_i)
        pa = score_yellow_fuel(a_roi[my_i, mx_i].reshape(1, n, 3), air_cfg).reshape(n)
        pb = score_yellow_fuel(b_roi[my_i, mx_i].reshape(1, n, 3), air_cfg).reshape(n)

        # Newly present yellow ball in b_roi (either cleanly empty in a_roi or strong rise for tight streams)
        on_b = (
            ((pb >= cfg.yellow_on_thresh) & (pa <= cfg.yellow_off_max))
            | ((pb >= cfg.yellow_on_thresh + 0.04) & ((pb - pa) >= cfg.yellow_delta_min))
        )
        if not np.any(on_b):
            return []

        mask = np.zeros((mh, mw), np.uint8)
        mask[my_i[on_b], mx_i[on_b]] = 255
        n_cc, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        min_a = cfg.blob_area_min_px / y_scale
        max_a = cfg.blob_area_max_px / y_scale
        out: list[tuple[float, float, float]] = []
        for i in range(1, n_cc):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < min_a or area > max_a:
                continue
            bw = float(stats[i, cv2.CC_STAT_WIDTH])
            bh = float(stats[i, cv2.CC_STAT_HEIGHT]) * y_scale
            if min(bw, bh) < 1.0:
                continue
            if max(bw, bh) / min(bw, bh) > cfg.blob_max_aspect:
                continue
            u_full = float(centroids[i, 0]) + rx0
            v_full = float(centroids[i, 1]) * y_scale + y_offset + ry0
            out.append((u_full, v_full, area * y_scale))
        return out

    def _attribute_track_origin(
        self,
        tr: _BallTrack,
        vspec: ViewSpec,
        robots: Sequence[dict],
    ) -> None:
        """Backward ballistic trace from ``tr``'s start to identify launching robot & ambiguity."""
        if len(tr.points) < 2 or not robots:
            return
        t0, u0, v0 = tr.points[0]
        t1, u1, v1 = tr.points[min(2, len(tr.points) - 1)]
        dt0 = max(1e-3, t1 - t0)
        vu0 = (u1 - u0) / dt0
        vv0 = (v1 - v0) / dt0 - 0.5 * tr.g_px * dt0

        w, h = vspec.cal.image_size
        hoppers = self._hopper_regions.get(vspec.name) or {}
        cands: list[tuple[float, str, str, str, float, float]] = []  # (cost, robot_key, alliance, kind, rx, ry)
        for r in robots:
            box = r.get("box")
            if box is None:
                box = project_robot_fallback_box(vspec.cal, float(r["x"]), float(r["y"]), (w, h))
            if box is None:
                continue
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw, bh = max(16.0, x2 - x1), max(16.0, y2 - y1)
            rcx, rtop = 0.5 * (x1 + x2), y1
            al = str(r.get("alliance") or "blue")
            rx, ry = float(r["x"]), float(r["y"])
            ax = rx if al == "blue" else (self.L - rx)
            kind = "shooting" if ax <= (self.alliance_zone_x + 0.85) else "passing"

            # Reject high-overhead / Hub-rim arrivals from falsely snapping to a robot
            # parked directly in front of the Hub (e.g. balls shot from behind the Hub prism
            # or an unboxed corner that only become visible high up near the hopper entrance).
            if kind == "shooting" and al in hoppers and v0 < (rtop - 0.90 * bh):
                hu, hv, hrx, hry = hoppers[al]
                if math.hypot((u0 - hu) / hrx, (v0 - hv) / hry) <= 1.35:
                    continue

            # Horizontal target alignment check
            if kind == "shooting":
                tgt3 = self.hub_targets.get(al, (4.62, self.W * 0.5, self.cfg.hub_rim_z_m))
            else:
                tx = self.alliance_zone_x * 0.55 if al == "blue" else (self.L - self.alliance_zone_x * 0.55)
                tgt3 = (tx, ry, 1.10)
            tgt_uv = vspec.cal.field_to_image_visible(tgt3, margin_px=600.0, image_size=(w, h))
            dx_tgt = (float(tgt_uv[0]) - rcx) if tgt_uv is not None else (-100.0 if al == "blue" else 100.0)
            if abs(dx_tgt) >= 35.0:
                sgn = 1.0 if dx_tgt > 0 else -1.0
                if vu0 * sgn < -120.0:
                    continue

            # Ballistic backward trace over tau in [0, 0.42 s] to find closest pass to robot top
            # (long enough to trace back past a background robot to a foreground launcher!)
            best_tau_d = 1e9
            for tau in (0.0, 0.03, 0.06, 0.10, 0.14, 0.18, 0.24, 0.32, 0.42):
                ub = u0 - vu0 * tau
                vb = v0 - vv0 * tau + 0.5 * tr.g_px * (tau ** 2)
                du_n = abs(ub - rcx) / bw
                dv_n = abs(vb - rtop) / bh
                # Ball must be near or above robot top (not way below floor)
                if vb > y2 + 0.25 * bh:
                    continue
                d = math.hypot(du_n, 0.65 * dv_n)
                if d < best_tau_d:
                    best_tau_d = d
            if best_tau_d > self.cfg.origin_max_d_norm:
                continue

            # Bonus if LaunchNet / FuelLaunchDetector also thinks this robot is actively launching
            st = self._last_launch_states.get(r["key"]) or {}
            sc = float(st.get("shoot_score") or 0.0) if kind == "shooting" else float(st.get("pass_score") or 0.0)
            active_bonus = -0.35 * min(1.0, sc / 0.45)
            cost = best_tau_d + active_bonus
            cands.append((cost, str(r["key"]), al, kind, rx, ry))

        if not cands:
            return
        cands.sort(key=lambda x: x[0])
        best_cost, best_rk, best_al, best_kind, best_rx, best_ry = cands[0]
        # Check if a SECOND shooter on the SAME alliance has a nearly indistinguishable ray
        same_al_runner_up = next((c for c in cands[1:] if c[2] == best_al), None)
        ambig = bool(
            same_al_runner_up is not None
            and (same_al_runner_up[0] - best_cost) < self.cfg.origin_ambig_margin
        )
        tr.origin_robot = best_rk
        tr.origin_alliance = best_al
        tr.origin_kind = best_kind
        tr.origin_cost = float(best_cost)
        tr.origin_ambiguous = ambig
        tr.origin_xy = (float(best_rx), float(best_ry))

    def _check_hopper_bound(self, tr: _BallTrack, vspec: ViewSpec) -> None:
        """Check if ``tr`` passes near (or ballistically extrapolates into) the top hopper entrance."""
        hoppers = self._hopper_regions.get(vspec.name) or {}
        if not hoppers or len(tr.points) < 2:
            return

        # Candidate alliances: if origin is known, check its own hub first; else check both
        alliances = (
            [tr.origin_alliance]
            if tr.origin_alliance in hoppers
            else list(hoppers.keys())
        )
        best_d = tr.min_hopper_dist
        best_al = tr.hub_alliance

        for al in alliances:
            hu, hv, rx, ry = hoppers[al]
            # 1) Observed points
            for _t, pu, pv in tr.points:
                d = math.hypot((pu - hu) / rx, (pv - hv) / ry)
                if d < best_d:
                    best_d = d
                    best_al = al
            # 2) Forward ballistic extrapolation from latest point (only if moving toward hub horizontally)
            dx_to_hub = hu - tr.u
            moving_toward = (abs(dx_to_hub) < rx * 1.1) or (tr.vu * dx_to_hub > -40.0 * abs(dx_to_hub))
            if moving_toward:
                for dt_f in (0.04, 0.08, 0.14, 0.20, 0.28, 0.36, 0.46, 0.58, self.cfg.hopper_extrap_s):
                    pu = tr.u + tr.vu * dt_f
                    pv = tr.v + tr.vv * dt_f + 0.5 * tr.g_px * (dt_f ** 2)
                    d = math.hypot((pu - hu) / rx, (pv - hv) / ry)
                    if d < best_d:
                        best_d = d
                        best_al = al

        tr.min_hopper_dist = float(best_d)
        if best_d <= 1.0:
            tr.hub_bound = True
            tr.hub_alliance = best_al
            if tr.origin_alliance is None and best_al is not None:
                tr.origin_alliance = best_al
            if tr.origin_kind == "airborne":
                tr.origin_kind = "shooting"
            elif tr.origin_kind == "passing" and tr.origin_xy is not None and tr.origin_alliance in ("blue", "red"):
                # Balls genuinely arcing into the HUB from near the alliance/hub line are shots, not passes!
                ox = tr.origin_xy[0]
                ax = ox if tr.origin_alliance == "blue" else (self.L - ox)
                if ax <= (self.alliance_zone_x + 1.65):
                    tr.origin_kind = "shooting"

    def _finalize_track(self, tr: _BallTrack, vspec: ViewSpec) -> Optional[CountedBallEvent]:
        if tr.emitted:
            return None
        tr.emitted = True
        if tr.hits < self.effective_min_track_hits or len(tr.points) < 2:
            return None
        t0, u0, v0 = tr.points[0]
        t1, u1, v1 = tr.points[-1]
        disp = math.hypot(u1 - u0, v1 - v0)
        if disp < self.cfg.min_displacement_px:
            return None

        # Require genuine upward airborne launch for EVERY counted shot/pass
        # (eliminates scored balls falling OUT of the bottom of the HUB or bouncing on carpet!)
        min_v = min(p[2] for p in tr.points)
        initial_rise_px = v0 - min_v
        t_i, u_i, v_i = tr.points[min(2, len(tr.points) - 1)]
        dt_i = max(1e-3, t_i - t0)
        vv0 = (v_i - v0) / dt_i - 0.5 * tr.g_px * dt_i
        if initial_rise_px < self.cfg.min_launch_rise_px and vv0 > -self.cfg.min_launch_rise_px_s:
            return None
        if tr.origin_robot is None and not tr.hub_bound:
            return None

        # Reject tracks that started directly inside/below the hub chute exit (not launched by a robot)
        hoppers = self._hopper_regions.get(tr.view) or {}
        if tr.hub_alliance in hoppers and tr.origin_robot is None:
            hu, hv, rx, ry = hoppers[tr.hub_alliance]
            if abs(u0 - hu) < rx * 0.75 and v0 > hv + ry * 0.35:
                return None

        # Deduplicate cross-view duplicates (dedup_window_s) and same-view rapid track-fragment
        # splits (0.035s => still allows up to ~28.5 balls/s per robot for dual-barrel shooters!)
        for rt, ru, rv, rrob, ral, rview in self._recent_emitted[-32:]:
            dt_d = abs(t0 - rt)
            if rview != tr.view and dt_d <= self.cfg.dedup_window_s:
                if tr.origin_robot is not None and rrob == tr.origin_robot:
                    return None
                if tr.origin_robot is None and tr.origin_alliance == ral:
                    return None
            elif rview == tr.view and dt_d <= 0.035:
                if tr.origin_robot is not None and rrob == tr.origin_robot:
                    return None

        # Estimate ball multiplicity for merged double-ball blobs in dense streams
        px_m = self._view_px_per_m.get(vspec.name, self.cfg.default_px_per_m)
        single_ball_area = max(18.0, math.pi * ((0.5 * self.cfg.ball_diam_m * px_m) ** 2))
        mult = 1
        if tr.area_px >= single_ball_area * 2.4:
            mult = min(3, max(1, int(round(tr.area_px / single_ball_area))))

        # Sample up to 10 evenly-spaced [u, v] points along the 60 Hz trajectory for HUD rendering
        n_pts = len(tr.points)
        if n_pts <= 10:
            pts_uv = [[int(round(p[1])), int(round(p[2]))] for p in tr.points]
        else:
            idxs = np.linspace(0, n_pts - 1, 10).round().astype(int).tolist()
            pts_uv = [[int(round(tr.points[i][1])), int(round(tr.points[i][2]))] for i in idxs]

        r_pos = None
        r_pos_al = None
        if tr.origin_xy is not None:
            ox, oy = tr.origin_xy
            r_pos = [round(ox, 2), round(oy, 2)]
            if tr.origin_alliance == "red":
                r_pos_al = [round(self.L - ox, 2), round(self.W - oy, 2)]
            else:
                r_pos_al = [round(ox, 2), round(oy, 2)]

        ev = CountedBallEvent(
            event_id=self._next_event_id,
            t_launch=float(t0),
            t_end=float(t1),
            view=tr.view,
            kind=tr.origin_kind,
            alliance=tr.origin_alliance,
            robot=tr.origin_robot,
            ambiguous=bool(tr.origin_ambiguous or tr.origin_robot is None),
            hub_bound=bool(tr.hub_bound),
            min_hopper_norm_dist=float(tr.min_hopper_dist),
            multiplicity=mult,
            hits=int(tr.hits),
            origin_cost=float(tr.origin_cost),
            points_uv=pts_uv,
            robot_pos=r_pos,
            robot_pos_alliance=r_pos_al,
        )
        self._next_event_id += 1
        self.events.append(ev)
        self._recent_emitted.append((float(t0), float(u0), float(v0), ev.robot, ev.alliance, ev.view))
        if len(self._recent_emitted) > 64:
            self._recent_emitted = self._recent_emitted[-64:]
        return ev

    def _step_view_slice(
        self,
        vspec: ViewSpec,
        t_s: float,
        dt_s: float,
        a_roi: np.ndarray,
        b_roi: np.ndarray,
        roi: tuple[int, int, int, int],
        y_scale: float,
        y_offset: float,
        robots: Sequence[dict],
        static_masks: Sequence,
        exclude_boxes: Sequence,
    ) -> list[CountedBallEvent]:
        """Advance ballistic multi-ball tracks for one 1/60 s image pair."""
        cfg = self.cfg
        blobs = self._extract_roi_blobs(
            a_roi, b_roi, roi, y_scale, y_offset, static_masks, exclude_boxes,
        )
        vtracks = self._tracks[vspec.name]
        tids = list(vtracks.keys())
        new_events: list[CountedBallEvent] = []

        # 1) Predict active tracks forward with gravity
        preds = np.zeros((len(tids), 2), np.float64)
        gates = np.zeros(len(tids), np.float64)
        for i, tid in enumerate(tids):
            tr = vtracks[tid]
            pu = tr.u + tr.vu * dt_s
            pv = tr.v + tr.vv * dt_s + 0.5 * tr.g_px * (dt_s ** 2)
            preds[i, 0] = pu
            preds[i, 1] = pv
            if tr.hits == 1:
                # Velocity is still unknown on hit 1: scale the link gate with dt_s so
                # 24/30 fps shots (moving 25–45 px per frame) link cleanly on hit 2.
                gates[i] = min(
                    cfg.max_speed_px_s * dt_s,
                    max(cfg.base_gate_px, cfg.base_gate_px * (dt_s * 60.0)),
                )
            else:
                spd = math.hypot(tr.vu, tr.vv)
                gates[i] = max(cfg.base_gate_px, cfg.speed_gate_frac * spd * dt_s + 16.0)

        matched_t: set[int] = set()
        matched_b: set[int] = set()

        # 2) Hungarian assignment
        if tids and blobs:
            b_xy = np.array([[b[0], b[1]] for b in blobs], np.float64)
            dist = np.hypot(preds[:, 0:1] - b_xy[None, :, 0], preds[:, 1:2] - b_xy[None, :, 1])
            big = 1e6
            cost = np.where(dist <= gates[:, None], dist, big)
            rows, cols = linear_sum_assignment(cost)
            for r_i, c_i in zip(rows.tolist(), cols.tolist()):
                if dist[r_i, c_i] > gates[r_i]:
                    continue
                tid = tids[r_i]
                tr = vtracks[tid]
                bu, bv, barea = blobs[c_i]
                step_dt = max(1e-3, float(t_s) - tr.t_last)
                inst_vu = (bu - tr.u) / step_dt
                inst_vv = (bv - tr.v) / step_dt
                spd = math.hypot(inst_vu, inst_vv)
                if spd > cfg.max_speed_px_s:
                    continue
                if tr.hits == 1:
                    tr.vu = inst_vu
                    tr.vv = inst_vv
                else:
                    pred_vv = tr.vv + tr.g_px * step_dt
                    tr.vu = (1.0 - cfg.vel_alpha) * tr.vu + cfg.vel_alpha * inst_vu
                    tr.vv = (1.0 - cfg.vel_alpha) * pred_vv + cfg.vel_alpha * inst_vv
                tr.u = (1.0 - cfg.pos_alpha) * preds[r_i, 0] + cfg.pos_alpha * bu
                tr.v = (1.0 - cfg.pos_alpha) * preds[r_i, 1] + cfg.pos_alpha * bv
                tr.area_px = 0.6 * tr.area_px + 0.4 * barea
                tr.hits += 1
                tr.missed = 0
                tr.t_last = float(t_s)
                tr.points.append((float(t_s), tr.u, tr.v))
                if tr.hits == 2 or (tr.origin_robot is None and tr.hits <= 4):
                    self._attribute_track_origin(tr, vspec, robots)
                self._check_hopper_bound(tr, vspec)
                matched_t.add(tid)
                matched_b.add(c_i)

        # 3) Coast unmatched tracks & retire finished ones
        to_drop = []
        for i, tid in enumerate(tids):
            if tid in matched_t:
                continue
            tr = vtracks[tid]
            tr.missed += 1
            tr.u = float(preds[i, 0])
            tr.v = float(preds[i, 1])
            tr.vv += tr.g_px * dt_s
            if tr.missed > self.effective_max_missed_steps:
                ev = self._finalize_track(tr, vspec)
                if ev is not None:
                    new_events.append(ev)
                to_drop.append(tid)
        for tid in to_drop:
            del vtracks[tid]

        # 4) Spawn new tracks for unmatched blobs
        px_m = self._view_px_per_m.get(vspec.name, cfg.default_px_per_m)
        g_px = cfg.gravity_mps2 * px_m
        for j, (bu, bv, barea) in enumerate(blobs):
            if j in matched_b:
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            vtracks[tid] = _BallTrack(
                track_id=tid,
                view=vspec.name,
                u=bu, v=bv,
                g_px=g_px,
                area_px=barea,
                hits=1, missed=0,
                t_first=float(t_s), t_last=float(t_s),
                points=[(float(t_s), bu, bv)],
            )

        return new_events

    def step_raw_frame(
        self,
        t_s: float,
        view_frames: Mapping[str, np.ndarray],
        robots_by_view: Optional[Mapping[str, Sequence[dict]]] = None,
        person_boxes: Optional[Mapping[str, Sequence]] = None,
        all_robot_boxes: Optional[Mapping[str, Sequence]] = None,
    ) -> list[CountedBallEvent]:
        """Process one raw video frame at up to ``effective_hz`` while active.

        Automatically caps tracking rate at ``min(cfg.target_hz, video_fps)`` and handles:
          * **Interlaced 30i-in-60p** (``effective_hz >= 45``): skips near-duplicate
            container frames and extracts two field steps ``(even_mid, odd)`` at
            ``1 / effective_hz`` per unique frame.
          * **Progressive 24p/30p/60p/120p**: diffs consecutive frames directly at
            native ``effective_hz`` (never exceeding the video's native frame rate).
        """
        if not self.is_high_hz_active(t_s):
            return []

        r_by_v = robots_by_view if robots_by_view is not None else self._last_robots_by_view
        p_boxes = person_boxes if person_boxes is not None else self._last_person_boxes
        all_rb = all_robot_boxes if all_robot_boxes is not None else self._last_all_robot_boxes

        new_events: list[CountedBallEvent] = []
        any_stepped = False
        eff_hz = max(1.0, float(self.effective_hz))
        min_step_dt = 0.85 / eff_hz
        max_step_dt = max(0.12, 3.2 / max(eff_hz, 10.0))

        # Track on main view at effective_hz (optionally also corner views if main_only_high_hz=False)
        for vname, bgr in view_frames.items():
            vspec = self.views.get(vname)
            if vspec is None or bgr is None:
                continue
            if self.cfg.main_only_high_hz and vname != "main" and "main" in self.views:
                continue
            rlist = list(r_by_v.get(vname) or ())
            if vname != "main" and not rlist:
                continue
            w, h = vspec.cal.image_size
            if bgr.shape[1] != w or bgr.shape[0] != h:
                bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)

            roi = self._compute_view_roi(vspec, rlist)
            if roi is None:
                continue
            rx0, ry0, rx1, ry1 = roi
            crop = bgr[ry0:ry1, rx0:rx1]

            # Detect interlaced vs progressive once per view; only split fields when
            # effective_hz >= 45 so 24/30 fps videos strictly max out at native frame rate.
            if vname not in self._view_interlaced:
                self._view_interlaced[vname] = is_interlaced_frame(bgr)
            is_inter = bool(self._view_interlaced[vname]) and eff_hz >= 45.0

            prev_raw = self._prev_raw.get(vname)
            if prev_raw is not None:
                pt, pimg = prev_raw
                dt_raw = float(t_s) - pt
                # Throttle high-fps inputs (e.g. 120 fps -> target_hz=60) to effective_hz
                if 0.0 <= dt_raw < min_step_dt:
                    continue
                if self.video_fps >= 45.0 and pimg.shape == bgr.shape and dt_raw < 0.03:
                    # Full-frame coarse strided diff skips H.264 duplicate frames in BOTH
                    # 30i-in-60p and 30p-in-60p YouTube broadcasts (mean<0.9 & max<90 vs real >2.0 & max~240).
                    sub_d = cv2.absdiff(pimg[::8, ::8], bgr[::8, ::8])
                    if float(sub_d.mean()) < self.cfg.duplicate_frame_diff_max and int(sub_d.max()) < 90:
                        continue
            self._prev_raw[vname] = (float(t_s), bgr)

            static_masks = list(getattr(vspec.cal, "masks", ()) or ()) + list(vspec.masks or ())
            excl = list(p_boxes.get(vname) or ())
            if vname in all_rb:
                excl.extend(all_rb[vname])
            else:
                excl.extend(r["box"] for r in rlist if r.get("box") is not None)

            if is_inter:
                even = crop[0::2]
                odd = crop[1::2]
                nh = min(len(even) - 1, len(odd))
                if nh < 4:
                    continue
                f0 = cv2.addWeighted(even[:nh], 0.5, even[1:nh + 1], 0.5, 0.0)
                f1 = odd[:nh]
                field_dt = 1.0 / eff_hz
                # Step 1: previous odd field -> current even field (if close in time)
                pf = self._prev_field.get(vname)
                if pf is not None and pf[1].shape == f0.shape and 0.005 <= (float(t_s) - pf[0]) <= max(0.06, 3.2 * field_dt):
                    dt1 = float(t_s) - pf[0]
                    new_events.extend(self._step_view_slice(
                        vspec, float(t_s), dt1, pf[1], f0, roi, 2.0, 0.0,
                        rlist, static_masks, excl,
                    ))
                    any_stepped = True
                # Step 2: current even field -> current odd field (exact 1/effective_hz apart)
                t_odd = float(t_s) + field_dt
                new_events.extend(self._step_view_slice(
                    vspec, t_odd, field_dt, f0, f1, roi, 2.0, 1.0,
                    rlist, static_masks, excl,
                ))
                self._prev_field[vname] = (t_odd, f1)
                any_stepped = True
            else:
                if prev_raw is None:
                    continue
                pt, pimg = prev_raw
                dt = float(t_s) - pt
                if dt < 0.004 or dt > max_step_dt:
                    continue
                prev_crop = pimg[ry0:ry1, rx0:rx1]
                new_events.extend(self._step_view_slice(
                    vspec, float(t_s), dt, prev_crop, crop, roi, 1.0, 0.0,
                    rlist, static_masks, excl,
                ))
                any_stepped = True

        if any_stepped:
            self.high_hz_steps += 1
            in_air = {"blue": 0, "red": 0}
            for vtracks in self._tracks.values():
                for tr in vtracks.values():
                    if tr.hits >= 2 and tr.missed == 0 and tr.hub_bound and tr.origin_alliance in in_air:
                        in_air[tr.origin_alliance] += 1
            self.air_samples.append((float(t_s), in_air))

        return new_events

    def flush(self) -> list[CountedBallEvent]:
        """Finalize all remaining open ball tracks."""
        out: list[CountedBallEvent] = []
        for vname, vtracks in self._tracks.items():
            vspec = self.views.get(vname)
            if vspec is None:
                vtracks.clear()
                continue
            for tr in list(vtracks.values()):
                ev = self._finalize_track(tr, vspec)
                if ev is not None:
                    out.append(ev)
            vtracks.clear()
        return out

    def summarize_window(self, t_start: float, t_end: float, alliance: str) -> dict:
        """Summarize high-Hz hub-bound ball counts and airborne density in ``[t_start, t_end]``."""
        per_robot_clean: dict[str, float] = {}
        per_robot_all: dict[str, float] = {}
        ambig_balls = 0.0
        unattr_balls = 0.0
        total_hub_balls = 0.0

        for ev in self.events:
            if not ev.hub_bound:
                continue
            if ev.alliance != alliance:
                continue
            if not (t_start <= ev.t_launch <= t_end):
                continue
            m = float(ev.multiplicity)
            total_hub_balls += m
            if ev.robot is not None:
                per_robot_all[ev.robot] = per_robot_all.get(ev.robot, 0.0) + m
                if ev.ambiguous:
                    ambig_balls += m
                else:
                    per_robot_clean[ev.robot] = per_robot_clean.get(ev.robot, 0.0) + m
            else:
                unattr_balls += m

        air_vals = [
            int(cnts.get(alliance, 0))
            for ts, cnts in self.air_samples
            if t_start <= ts <= t_end
        ]
        ambig_frac = (ambig_balls + unattr_balls) / total_hub_balls if total_hub_balls > 0 else 1.0
        return {
            "per_robot_clean": per_robot_clean,
            "per_robot_all": per_robot_all,
            "ambiguous_balls": ambig_balls,
            "unattributed_balls": unattr_balls,
            "total_hub_balls": total_hub_balls,
            "ambiguity_frac": round(float(ambig_frac), 3),
            "mean_balls_in_air": round(float(np.mean(air_vals)), 2) if air_vals else 0.0,
            "peak_balls_in_air": max(air_vals) if air_vals else 0,
        }

    def summary(self) -> dict:
        """Match-wide counted ball summary."""
        shots_by_robot: dict[str, int] = {}
        clean_shots_by_robot: dict[str, int] = {}
        passes_by_robot: dict[str, int] = {}
        hub_balls_by_alliance = {"blue": 0, "red": 0}
        ambig_by_alliance = {"blue": 0, "red": 0}

        for ev in self.events:
            m = int(ev.multiplicity)
            if ev.hub_bound and ev.alliance in hub_balls_by_alliance:
                hub_balls_by_alliance[ev.alliance] += m
                if ev.ambiguous:
                    ambig_by_alliance[ev.alliance] += m
            if ev.robot is not None:
                if ev.kind == "shooting" and ev.hub_bound:
                    shots_by_robot[ev.robot] = shots_by_robot.get(ev.robot, 0) + m
                    if not ev.ambiguous:
                        clean_shots_by_robot[ev.robot] = clean_shots_by_robot.get(ev.robot, 0) + m
                elif ev.kind == "passing":
                    passes_by_robot[ev.robot] = passes_by_robot.get(ev.robot, 0) + m

        # Subsample air_samples to ~5 Hz for compact HUD display
        air_compact = []
        last_air_t = -1e9
        for ts, cnts in self.air_samples:
            if (ts - last_air_t) >= 0.18:
                air_compact.append([round(float(ts), 2), int(cnts.get("blue", 0)), int(cnts.get("red", 0))])
                last_air_t = ts

        main_hoppers = self._hopper_regions.get("main") or {}
        return {
            "video_fps": round(float(self.video_fps), 2),
            "effective_hz": round(float(self.effective_hz), 2),
            "high_hz_steps": int(self.high_hz_steps),
            "total_events": len(self.events),
            "hub_balls_by_alliance": hub_balls_by_alliance,
            "ambiguous_hub_balls_by_alliance": ambig_by_alliance,
            "shots_by_robot": shots_by_robot,
            "clean_shots_by_robot": clean_shots_by_robot,
            "passes_by_robot": passes_by_robot,
            "hopper_regions": {
                al: [round(float(v), 1) for v in reg]
                for al, reg in main_hoppers.items()
            },
            "air_samples": air_compact,
            "events": [ev.to_dict() for ev in self.events],
        }
