"""Shared motion cleaning for the 2026 ranking metrics (movement, cycles,
defense): raw labelled samples -> per-sample smoothed position,
smoothed speed and a validity flag.

Why every ranking metric goes through this instead of reading ``Sample.ax``:

* HELD POSITIONS. When tracking stalls, the pipeline repeats the exact same
  position for many frames (2026hop_qm84: every robot frozen at identical
  coords from t=0.51 to 1.31 s). Real observations jitter 0.3–0.5 m frame to
  frame, so a run of bit-identical (ax, ay) is never a measurement. A run that
  lasts longer than ``held_s`` keeps its first sample (the last real
  observation). What the repeats mean depends on how the run ENDS: on
  2026cur the next real sample is a median 0.05 m from the held position, i.e.
  the robot sat still while tracking stalled (stalls happen mostly on slow /
  parked robots). So a run whose next real sample arrives within ``gap_s``
  and within ``held_settle_m`` of the held position is KEPT as stationary
  observations (a beached robot whose track froze on the bump still counts);
  a run that ends in a jump, a gap or the end of the track is INVALID: those
  seconds are unknown and count toward neither moving, stationary, bump nor
  zone dwell.
* JITTER. Frame-to-frame speed is useless (a parked robot reads ~2 m/s).
  Positions are median-smoothed over ``smooth_s`` (centred; 1.0 s = 5 samples
  at 0.2 s frames — 0.5 s / 3 samples let ~10% of an i.i.d. 0.2 m-sigma
  parked robot read >= 0.5 m/s, 5 samples ~1.5%), and speed is the smoothed
  displacement across a centred ``speed_window_s`` window divided by the
  actual time between its two end samples. Speed is only defined where both
  window ends exist inside one SEGMENT.
* SEGMENTS. A segment is a run of valid samples with no gap > ``gap_s``
  between neighbours and no tracker-slot change (a label moving to another
  slot may be another robot: never difference positions across it).

Speeds above ``max_speed_mps`` (no FRC robot sustains them; they come from a
label jumping between robots) are set to unknown and counted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from web.scouting.compute import batch
from web.scouting.geometry import MIRROR, field_dims, field_symmetry

DEFAULTS = {"held_s": 0.5, "gap_s": 0.6, "smooth_s": 1.0, "speed_window_s": 1.0,
            "max_speed_mps": 6.0, "held_settle_m": 0.3}
# Bounds shared by every metric that exposes the motion params.
BOUNDS = {"held_s": (0.1, 5.0), "gap_s": (0.25, 5.0), "smooth_s": (0.0, 3.0),
          "speed_window_s": (0.4, 5.0), "max_speed_mps": (2.0, 20.0),
          "held_settle_m": (0.0, 2.0)}
# A speed window's two end samples must span at least this share of it (with
# 0.2 s frames a 1.0 s window spans 0.8 s: ends at t-0.4 and t+0.4).
_MIN_SPAN = 0.7


@dataclass
class Track:
    """One team in one match, cleaned. All arrays are per labelled sample, time-sorted."""
    t: np.ndarray            # t_match (s)
    dt: np.ndarray           # seconds each sample stands for
    teleop: np.ndarray       # bool: period == "teleop"
    valid: np.ndarray        # bool: a real observation (not a held repeat)
    seg: np.ndarray          # int segment id (-1 = invalid sample)
    ax: np.ndarray           # smoothed alliance-perspective x (nan when invalid)
    ay: np.ndarray
    x: np.ndarray            # smoothed absolute x / y (nan when invalid)
    y: np.ndarray
    speed: np.ndarray        # smoothed speed m/s (nan = unknown)
    held_s: float            # seconds of held (excluded) samples
    n_held_runs: int
    held_kept_s: float       # seconds of held samples kept as stationary (settled)
    n_implausible: int       # samples whose speed exceeded max_speed_mps (set unknown)

    def __len__(self) -> int:
        return len(self.t)


def motion_params(params: Optional[dict]) -> dict:
    return {k: float((params or {}).get(k, v)) for k, v in DEFAULTS.items()}


def _to_absolute(ax: np.ndarray, ay: np.ndarray, alliance: str, year: int) -> tuple:
    """Alliance perspective -> absolute (the transform is its own inverse)."""
    if alliance != "red":
        return ax.copy(), ay.copy()
    L, W = field_dims(year)
    if field_symmetry(year) == MIRROR:
        return L - ax, ay.copy()
    return L - ax, W - ay


def clean_track(samples: list, alliance: str, year: int,
                params: Optional[dict] = None) -> Track:
    """Clean one TeamMatch's samples (see the module docstring)."""
    p = motion_params(params)
    ss = sorted(samples, key=lambda s: s.t_match)
    n = len(ss)
    t = np.fromiter((s.t_match for s in ss), float, n)
    dt = np.fromiter((s.dt for s in ss), float, n)
    rax = np.fromiter((s.ax for s in ss), float, n)
    ray = np.fromiter((s.ay for s in ss), float, n)
    teleop = np.fromiter((s.period == "teleop" for s in ss), bool, n)
    slot_ids = {}
    slots = [slot_ids.setdefault(s.slot, len(slot_ids)) for s in ss]
    info = batch("samples", (p["held_s"], p["gap_s"], p["held_settle_m"]),
                 (t, dt, rax, ray, slots), n + 3)
    held_secs, held_runs, held_kept = float(info[0]), int(info[1]), float(info[2])
    seg = info[3:].astype(int)
    valid = seg >= 0
    vi = np.flatnonzero(valid)
    med_dt = float(np.median(dt[vi])) if vi.size else 0.2
    k = max(1, int(round(p["smooth_s"] / med_dt)) if med_dt > 0 else 1)
    result = batch("motion", (k // 2, p["speed_window_s"], _MIN_SPAN,
                              p["max_speed_mps"], np.nan),
                   (t[vi], seg[vi], rax[vi], ray[vi]), 1 + 3 * len(vi))
    n_implausible = int(result[0])
    sax, say, speed = np.full((3, n), np.nan)
    sax[vi], say[vi], speed[vi] = result[1:].reshape(-1, 3).T
    sx, sy = _to_absolute(sax, say, alliance, year)
    return Track(t=t, dt=dt, teleop=teleop, valid=valid, seg=seg, ax=sax, ay=say,
                 x=sx, y=sy, speed=speed, held_s=held_secs, n_held_runs=held_runs, held_kept_s=held_kept,
                 n_implausible=n_implausible)


def runs(mask: np.ndarray) -> list:
    """[(start, end_inclusive)] of consecutive True runs."""
    if not len(mask):
        return []
    m = np.concatenate(([False], mask.astype(bool), [False]))
    d = np.diff(m.astype(int))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def sustained_max(track: Track, sustain_s: float, mask: Optional[np.ndarray] = None) -> Optional[float]:
    """Highest speed the robot stayed at or above for ``sustain_s`` straight:
    max over windows of consecutive samples (one segment, every speed known,
    window spanning >= sustain_s) of the window's minimum speed. A label jump
    spikes the speed for about one speed window only, so a sustain longer than
    ``speed_window_s`` keeps such spikes out. ``mask`` restricts the samples."""
    selected = ~np.isnan(track.speed)
    if mask is not None:
        selected &= mask
    segments = np.where(selected, track.seg, -1)
    best = batch("sustained", (sustain_s,), (track.t, segments, track.speed), 1)[0]
    return float(best) if best >= 0 else None
