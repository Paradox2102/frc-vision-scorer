"""Physical field rules for auto paths (2026 REBUILT): start line + obstacles.

Vision auto paths break two rules no real robot can:

1. START LINE. Every robot starts with part of itself touching its ROBOT
   STARTING LINE: in alliance perspective the full-width tape at x ≈ 4.00 m
   (tape centre, 1" on the own-wall side of the hub cabinet's near face).
2. OBSTACLES. Robots cannot drive through the hub cabinet base or the trench
   support blocks between each bump's outer end and the trench opening (the
   trench lane itself is drivable: robots pass UNDER the arm; the bumps are
   drivable too). The field is rotationally symmetric, so the same six
   absolute rectangles apply in alliance perspective for both alliances.

Measured on 2026hop (39 paths): 24 started > 0.8 m from the line, 8 had points
inside an obstacle, 15 had a straight segment through one. Causes: straight
lines drawn across coverage gaps (qm84 1287 "cuts" through the hub after going
over the bump unseen), 0.3–0.5 m position noise inside the thin trench blocks,
first samples at t ≈ 0.5 s after the robot already moved, paths that are
another robot entirely (qm115 4143 starts at the red wall) and paths first
seen late (qm45 401 at 13 s — that first point is not a start).

``constrain_auto_path`` therefore (1) clamps points out of the obstacles
inflated by half a robot width, (2) checks the start against the line and,
when the first point is reachable from the line in the time elapsed, prepends
an inferred start on it, and (3) routes every segment that crosses an inflated
obstacle around it (shortest path over a visibility graph of the inflated
corners). Every point carries a kind: seen / clamped / detour / start.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

from web.domain_api import call

TAPE_OFFSET_M = 0.0254         # start-line tape centre: 1" own-wall side of the hub face
START_V_MAX = 4.5              # m/s, fastest plausible auto robot
START_A_MAX = 10.0             # m/s^2
_CORNER_EPS = 1e-3             # detour corners pushed this far off the inflated rect
_SHRINK_EPS = 1e-6             # rect shrink for the segment-entry test

DEFAULTS = {"obstacle_margin_m": 0.25, "start_tol_m": 0.8, "start_window_s": 1.5,
            "start_noise_m": 0.5, "start_v_max": START_V_MAX, "start_a_max": START_A_MAX}

SEEN, CLAMPED, DETOUR, START = "seen", "clamped", "detour", "start"
KIND_CODE = {SEEN: "s", CLAMPED: "c", DETOUR: "d", START: "i"}


@dataclass(frozen=True)
class AutoRules:
    start_line_x: float               # alliance-perspective x of the starting line
    obstacles: tuple                  # ((x0, y0, x1, y1), ...) absolute field metres
    field_m: tuple                    # (L, W)
    # ALLIANCE ZONE depth: own wall to the hub cabinet's near face (the
    # starting line's far edge); the opponent zone mirrors it, NEUTRAL ZONE
    # = everything between (bumps / trenches / hubs included)
    alliance_zone_x: float = 0.0
    # Alliance-perspective x of the own barrier's far face (hub cabinet back):
    # the NEUTRAL ZONE proper (between the two barriers) is
    # barrier_far_x <= ax <= L - barrier_far_x
    barrier_far_x: float = 0.0
    # The four BUMPS as absolute rects (x0, y0, x1, y1), drivable ramps
    # either side of each hub
    bumps: tuple = ()


@lru_cache(maxsize=None)
def auto_rules(year: int) -> Optional[AutoRules]:
    """The season's auto rules, or None (no rules modelled: callers skip all
    constraint logic). Derived from the field geometry, not hard-coded."""
    from web.field.field_model import FieldModel
    from web.field.occlusion import hub_prisms
    from web.field.overlay_geometry import TRENCH_SPAN_M, structure_footprints
    from web.field.season import season_for_year

    if int(year) != 2026:
        return None
    season = season_for_year(int(year))
    if not season.tag_layout:
        return None
    fm = FieldModel.load(season.tag_layout)
    fp = structure_footprints(fm, hub_prisms(fm))
    hubs, bumps = fp.get("hubs") or [], fp.get("bumps") or []
    if not hubs:
        return None
    L, W = float(fm.length_m), float(fm.width_m)

    def bbox(poly):
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        return min(xs), min(ys), max(xs), max(ys)

    obstacles = []
    for hub in sorted((bbox(h) for h in hubs), key=lambda r: r[0]):
        hx0, hy0, hx1, hy1 = hub
        obstacles.append(hub)
        mine = [bbox(b) for b in bumps if hx0 <= (bbox(b)[0] + bbox(b)[2]) / 2 <= hx1]
        low = [b for b in mine if b[3] <= hy0 + 1e-6]
        high = [b for b in mine if b[1] >= hy1 - 1e-6]
        if low:   # block between the low bump's outer edge and the trench opening
            obstacles.append((hx0, TRENCH_SPAN_M, hx1, min(b[1] for b in low)))
        if high:
            obstacles.append((hx0, max(b[3] for b in high), hx1, W - TRENCH_SPAN_M))
    own_hub = min((bbox(h) for h in hubs), key=lambda r: r[0])
    near_face, far_face = own_hub[0], own_hub[2]     # own-side hub's near / far face
    return AutoRules(start_line_x=round(near_face - TAPE_OFFSET_M, 4),
                     obstacles=tuple(tuple(round(v, 4) for v in r) for r in obstacles),
                     field_m=(L, W), alliance_zone_x=round(near_face, 4),
                     barrier_far_x=round(far_face, 4),
                     bumps=tuple(sorted(tuple(round(v, 4) for v in bbox(b)) for b in bumps)))


# ----------------------------------------------------------------- geometry
def segment_enters(ax, ay, bx, by, r, shrink: float = _SHRINK_EPS) -> bool:
    """Test for positive-length overlap, excluding touches at a corner."""
    return call("segment_enters", [float(v) for v in (ax, ay, bx, by, *r, shrink)])


def constrain_auto_path_indexed(points: list, rules: AutoRules, params: Optional[dict] = None):
    """Return waypoints, source indices (None for inferred points) and start diagnostics."""
    p = {**DEFAULTS, **(params or {})}
    result = call("auto_path", {
        "length": rules.field_m[0], "width": rules.field_m[1], "line": rules.start_line_x,
        "margin": float(p["obstacle_margin_m"]), "tolerance": float(p["start_tol_m"]),
        "noise": float(p["start_noise_m"]), "window": float(p["start_window_s"]),
        "speed": float(p["start_v_max"]), "accel": float(p["start_a_max"]),
        "epsilon": _CORNER_EPS, "shrink": _SHRINK_EPS, "obstacles": rules.obstacles,
        "samples": [tuple(map(float, row)) for row in points],
    })
    path = result.pop("points")
    if result["start_offset_m"] is not None:
        result["start_offset_m"] = round(result["start_offset_m"], 2)
    return ([(v["t"], v["x"], v["y"], v["kind"]) for v in path],
            [v["source"] for v in path], result)


def constrain_auto_path(points: list, rules: AutoRules, params: Optional[dict] = None):
    """Apply the field rules to one auto path.

    ``points``: time-sorted ``(t, x, y)`` in alliance perspective. Returns
    ``(points_out, report)``: ``points_out`` = ``(t, x, y, kind)`` with kind
    seen / clamped / detour / start, ``report`` = {start_check: ok | inferred |
    unseen | violation | None (empty path), start_offset_m, n_clamped, n_detour}.
    """
    out, _, report = constrain_auto_path_indexed(points, rules, params)
    return out, report
