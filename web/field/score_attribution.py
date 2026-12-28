"""Actual-match-score point attribution for shooting & passing (2026 REBUILT).

Combines:
  1. Per-robot shooting/passing intervals from ``FuelLaunchDetector``.
  2. High-Hz (60 Hz) hub-bound ball counts, fire rates, ambiguity flags, and
     total airborne ball counts from ``AirborneBallTracker``.
  3. Actual match score deltas from live scoreboard OCR (``ScoreOcrFilter`` /
     ``meta.json`` ``scores``) AND optional official TBA ``hubScore`` shift
     breakdowns (which strip tower climbs & fouls cleanly).
  4. Match13 per-team teleop/auto Expected Points (xP) ratios from
     ``web.match13``.

Tiered attribution cascade for every actual-score increment:
  * **Tier 1 (``solo``)**: Only 1 robot on the alliance is shooting in the
    flight+scoreboard latency window -> 100% of actual points go to it, and its
    empirical solo fire rate (balls/s) is calibrated.
  * **Tier 2A (``fire_rate_direct``)**: 2+ teammates shooting simultaneously
    with clean high-Hz visual ball separation -> split actual points in
    proportion to each robot's measured high-Hz hub-bound ball count / fire rate.
  * **Tier 2B (``fire_rate_solo_cal``)**: 2+ teammates shooting simultaneously
    where direct visual separation is ambiguous, but each active shooter's
    mechanical fire rate was calibrated from solo volleys in the same match ->
    split by ``solo_fire_rate_bps * active_s``.
  * **Tier 3 (``match13_xp``)**: When fire-rate separation isn't feasible,
    verify/count total balls in the air and split actual points by each active
    shooter's **Match13 teleop xP ratio** (or auto xP in auto), weighted by
    overlap duration. Falls back cleanly to duration ratio if Match13 data is
    unavailable.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from web import domain_api, match13, native
from web.scouting.games import rebuilt2026


@dataclass
class AttributionConfig:
    # Flight (~0.5 s) + hub sensor (~0.4 s) + scoreboard OCR lag (~0.5-1.5 s)
    latency_min_s: float = 0.25
    latency_max_s: float = 3.20
    latency_expand_max_s: float = 4.50

    # Active shooter inclusion inside lookback window
    shoot_active_thresh: float = 0.36
    shoot_soft_thresh: float = 0.16

    # Fire-rate separation feasibility thresholds (for multi-robot overlap)
    min_direct_balls: float = 2.0
    max_ambiguity_frac: float = 0.45
    solo_cal_min_s: float = 1.5
    solo_cal_min_pts: float = 4.0
    min_fire_rate_bps: float = 0.8
    max_fire_rate_bps: float = 22.0

    # Non-fuel jump guard (e.g. +10/+20/+30 endgame climb or +15 foul when idle)
    non_fuel_jump_min: int = 10

    # Match13 xP ratio floor
    match13_min_xp: float = 5.0

    def to_dict(self) -> dict:
        return asdict(self)


def _ev_get(ev: Any, key: str, default: Any = None) -> Any:
    if isinstance(ev, Mapping):
        return ev.get(key, default)
    return getattr(ev, key, default)


def _normalize_events(ball_events: Sequence[Any]) -> list[dict]:
    out = []
    for ev in ball_events or ():
        out.append({
            "t_launch": float(_ev_get(ev, "t_launch", 0.0)),
            "t_end": float(_ev_get(ev, "t_end", 0.0)),
            "kind": str(_ev_get(ev, "kind", "airborne")),
            "alliance": _ev_get(ev, "alliance"),
            "robot": _ev_get(ev, "robot"),
            "ambiguous": bool(_ev_get(ev, "ambiguous", False)),
            "hub_bound": bool(_ev_get(ev, "hub_bound", False)),
            "mult": float(_ev_get(ev, "mult", _ev_get(ev, "multiplicity", 1)) or 1.0),
        })
    out.sort(key=lambda e: e["t_launch"])
    return out


def _summarize_ball_window(
    events: Sequence[dict],
    air_samples: Sequence[tuple[float, Mapping[str, int]]],
    t0: float,
    t1: float,
    alliance: str,
) -> dict:
    return _ball_windows(events, air_samples, alliance, [(t0, t1)])[t0, t1]


def _ball_windows(events, air_samples, alliance, windows):
    if not windows:
        return {}
    robots = {}
    values = [len(windows), *(v for row in windows for v in row), len(events)]
    for ev in events:
        robot = ev["robot"]
        rid = robots.setdefault(str(robot), len(robots)) if robot is not None else -1
        values.extend([ev["t_launch"], ev["hub_bound"] and ev["alliance"] == alliance,
                       rid, ev["ambiguous"], ev["mult"]])
    for ts, samples in air_samples or ():
        values.extend([ts, int(samples.get(alliance, 0))])
    width = 5 + len(robots) * 2
    data = native.call("count_windows", values, width * len(windows))
    return {window: _ball_summary(robots, data[i * width:(i + 1) * width])
            for i, window in enumerate(windows)}


def _ball_summary(robots, row):
    total, unattr, frac, mean, peak, *counts = row
    return {
        "clean_by_r": {r: counts[i*2+1] for r, i in robots.items() if counts[i*2+1]},
        "all_by_r": {r: counts[i*2] for r, i in robots.items() if counts[i*2]},
        "total_hub_balls": total, "unattr_hub_balls": unattr, "ambiguity_frac": frac,
        "mean_balls_in_air": mean, "peak_balls_in_air": int(peak),
    }


def _de_lag_samples(
    launch_timeline: Sequence[tuple[float, Mapping[str, dict]]],
) -> tuple[list[tuple[float, str, str, str, float, float, bool, float, float]], bool]:
    """Flatten launch timeline into lag-compensated tuples plus whether ``has_box`` telemetry exists.

    Each tuple is ``(t_eff, robot, alliance, action, shoot_score, dt, has_box, dist_hub_m, ax_m)``.
    """
    L_m, W_m = 16.541, 8.069
    by_r: dict[str, list[tuple[float, str, str, float, bool, float, float]]] = defaultdict(list)
    has_box_telemetry = False
    for t_s, st_map in launch_timeline or ():
        for rk, st in (st_map or {}).items():
            lag = float(st.get("t_lag_s") or 0.0)
            t_eff = max(0.0, float(t_s) - lag)
            al = str(st.get("alliance") or "blue")
            act = str(st.get("action") or "idle")
            sc = float(st.get("shoot_score") or 0.0)
            if "has_box" in st:
                has_box_telemetry = True
                hb = bool(st.get("has_box"))
            else:
                hb = True
            dist_hub = st.get("dist_hub_m")
            ax_m = -1.0
            if st.get("x") is not None and st.get("y") is not None:
                rx, ry = float(st["x"]), float(st["y"])
                ax_m = (L_m - rx) if al == "red" else rx
                if dist_hub is None:
                    hx = (L_m - 4.625) if al == "red" else 4.625
                    dist_hub = float(np.hypot(rx - hx, ry - W_m * 0.5))
            dh = float(dist_hub) if dist_hub is not None else 99.0
            by_r[str(rk)].append((t_eff, al, act, sc, hb, dh, ax_m))

    flat: list[tuple[float, str, str, str, float, float, bool, float, float]] = []
    for rk, rows in by_r.items():
        rows.sort(key=lambda x: x[0])
        dts = [rows[i + 1][0] - rows[i][0] for i in range(len(rows) - 1) if rows[i + 1][0] > rows[i][0]]
        med_dt = float(np.median(dts)) if dts else 0.1
        med_dt = max(0.02, min(0.5, med_dt))
        for i, (t_eff, al, act, sc, hb, dh, ax_m) in enumerate(rows):
            if i + 1 < len(rows):
                dt = max(0.02, min(0.5, rows[i + 1][0] - t_eff))
            else:
                dt = med_dt
            flat.append((t_eff, rk, al, act, sc, dt, hb, dh, ax_m))
    flat.sort(key=lambda x: x[0])
    return flat, has_box_telemetry


def _shift_bucket_name(period: Optional[str], remaining: Optional[float]) -> str:
    p = str(period or "").lower()
    if p in ("auto", "auto_pause"):
        return "auto"
    if p == "teleop":
        if remaining is not None:
            return rebuilt2026.teleop_shift(float(remaining))
        return "teleop"
    return "unknown"


def _choose_multi_robot_weights(
    active_robots: list[str],
    active_s: Mapping[str, float],
    win_balls: Mapping[str, Any],
    solo_rates: Mapping[str, float],
    match13_xp: Optional[Mapping[str, Mapping[str, Any]]],
    period: str,
    cfg: AttributionConfig,
) -> tuple[dict[str, float], str]:
    """Compute normalized attribution weights across 2+ simultaneous shooters."""
    xp, available = match13.xp_ratios(active_robots, match13_xp,
        period="auto" if period == "auto" else "teleop", min_xp=cfg.match13_min_xp)
    values = [cfg.min_direct_balls, win_balls["ambiguity_frac"], cfg.max_ambiguity_frac,
              period == "auto", available]
    for r in active_robots:
        values.extend([win_balls["clean_by_r"].get(r, 0), active_s.get(r, 0.1),
                       solo_rates.get(r, -1), xp.get(r, 0)])
    tier, *weights = native.call("credit", values, len(active_robots) + 1)
    names = ("fire_rate_direct", "fire_rate_solo_cal", "match13_xp", "duration_fallback")
    return dict(zip(active_robots, weights)), names[int(tier)]


def _claim(samples, alliance, wb, cfg, *, roster=(), explicit=False, telemetry=False,
           shooting=None, inc=None):
    """Marshal one latency window. Blood chooses both the evidence and candidates."""
    robots = {}
    def robot(key):
        if key not in robots:
            robots[key] = {
                "id": key, "roster": key in roster, "clean": float(wb["clean_by_r"].get(key, 0)),
                "shooting": (shooting or {}).get(key, 0), "samples": [],
            }
        return robots[key]

    for key in roster:
        robot(key)
    for _, rk, al, action, score, dt, boxed, dist, ax in samples:
        if al == alliance:
            robot(rk)["samples"].append([int(action == "shooting"), score, dt, int(boxed), dist, ax])
    for key in wb["clean_by_r"]:
        robot(key)
    return domain_api.call("claim", {
        "robots": list(robots.values()), "explicit": explicit, "telemetry": telemetry,
        "live": inc is None, "active": cfg.shoot_active_thresh, "soft": cfg.shoot_soft_thresh,
        "delta": (inc or {}).get("delta", 0), "auto": (inc or {}).get("period") == "auto",
        "late": (inc or {}).get("shift") in ("endgame", "auto", "unknown"),
        "jump": cfg.non_fuel_jump_min, "balls": wb["total_hub_balls"],
        "unassigned": wb.get("unattr_hub_balls", 0), "peak": wb["peak_balls_in_air"],
    })


def _weights(plan, wb, rates, xp, period, cfg):
    kind, teams, dt = plan["method"], plan["teams"], plan["durations"]
    if not teams:
        return {}, kind
    prefix = "soft_" if kind.startswith("soft_") else ""
    if kind.endswith("solo"):
        return {teams[0]: 1.0}, kind
    if kind.endswith("multi"):
        weights, method = _choose_multi_robot_weights(
            sorted(teams), dict(zip(teams, dt)), wb, rates, xp, period, cfg,
        )
        return weights, prefix + method
    if kind == "balls_only":
        total = sum(dt)
        return {r: count / total for r, count in zip(teams, dt)}, kind
    prior, used = match13.xp_ratios(teams, xp, period=period, min_xp=cfg.match13_min_xp)
    if kind.endswith("split"):
        weights = native.call("missing_split", [*dt, *prior.values()], len(teams))
        return dict(zip(teams, weights)), prefix + ("match13_xp" if used else "duration_fallback")
    return prior, kind + ("_match13_xp" if used else "_uniform")


def attribute_match_points(
    launch_timeline: Sequence[tuple[float, Mapping[str, dict]]],
    score_timeline: Sequence[tuple[float, Mapping[str, int], Optional[str], Optional[float]]],
    *,
    ball_events: Sequence[Any] = (),
    air_samples: Sequence[tuple[float, Mapping[str, int]]] = (),
    tba_hub_scores: Optional[Mapping[str, Mapping[str, Any]]] = None,
    match13_xp: Optional[Mapping[str, Mapping[str, Any]]] = None,
    alliances: Optional[Mapping[str, Sequence[Any]]] = None,
    cfg: Optional[AttributionConfig] = None,
) -> dict[str, Any]:
    """Attribute actual match points to individual shooting robots across a full match.

    Parameters
    ----------
    launch_timeline:
        ``[(t_s, {robot_key: state_dict}), ...]`` on the SAME clock as ``score_timeline``
        and ``ball_events`` (typically match time ``t_match`` or source video ``t_s``).
    score_timeline:
        ``[(t_s, {"blue": int, "red": int}, period, remaining), ...]`` sorted by ``t_s``.
    ball_events:
        High-Hz ``CountedBallEvent``s (or dicts) from ``AirborneBallTracker``.
    air_samples:
        High-Hz ``[(t_s, {"blue": n_in_air, "red": n_in_air}), ...]`` from ``AirborneBallTracker``.
    tba_hub_scores:
        Optional official TBA ``hubScore`` breakdown per alliance:
        ``{"blue": {"autoCount": ..., "teleopCount": ..., "shift1Count": ..., ...}, "red": {...}}``.
    match13_xp:
        Optional Match13 per-team xP map from ``web.match13.get_match_team_xp(...)``.
    alliances:
        Optional roster ``{"blue": ["3128", ...], "red": [...]}``.
    """
    cfg = cfg or AttributionConfig()
    events = _normalize_events(ball_events)
    flat_launch, has_box_telemetry = _de_lag_samples(launch_timeline)

    # Collect roster / known robots per alliance
    roster: dict[str, list[str]] = {"blue": [], "red": []}
    has_explicit_roster: dict[str, bool] = {"blue": False, "red": False}
    for al in ("blue", "red"):
        seen = set()
        for t in (alliances or {}).get(al) or ():
            if t is not None:
                s = str(t).strip()
                if s and s not in seen:
                    seen.add(s)
                    roster[al].append(s)
        if roster[al]:
            has_explicit_roster[al] = True
        else:
            for _t, rk, ral, _act, _sc, _dt, _hb, _dh, _ax in flat_launch:
                if ral == al and rk not in seen:
                    seen.add(rk)
                    roster[al].append(rk)
    roster_set = {al: set(roster[al]) for al in ("blue", "red")}

    # Compute total shooting duration & high-Hz ball counts per robot (for telemetry & fire rates)
    shoot_s_total: dict[str, float] = defaultdict(float)
    shoot_s_by_shift: dict[tuple[str, str], float] = defaultdict(float)
    pass_s_total: dict[str, float] = defaultdict(float)
    shots_counted_by_r: dict[str, float] = defaultdict(float)
    clean_shots_by_r: dict[str, float] = defaultdict(float)
    passes_counted_by_r: dict[str, float] = defaultdict(float)

    # Build quick lookup from t_s -> (period, remaining) using score_timeline
    sc_sorted = sorted(score_timeline or (), key=lambda x: float(x[0]))
    sc_ts = np.array([float(x[0]) for x in sc_sorted], float) if sc_sorted else np.zeros(0, float)

    def _period_shift_at(t_q: float) -> tuple[str, str]:
        if len(sc_ts) == 0:
            return "teleop", "unknown"
        idx = int(np.searchsorted(sc_ts, t_q))
        idx = max(0, min(len(sc_sorted) - 1, idx))
        p_raw = str(sc_sorted[idx][2] or "").lower()
        p = "auto" if p_raw in ("auto", "auto_pause") else (p_raw or "unknown")
        rem = sc_sorted[idx][3]
        return p, _shift_bucket_name(p_raw, rem)

    for t_eff, rk, _al, act, _sc, dt, _hb, _dh, _ax in flat_launch:
        if act == "shooting":
            shoot_s_total[rk] += dt
            _p, sh = _period_shift_at(t_eff)
            shoot_s_by_shift[(rk, sh)] += dt
        elif act == "passing":
            pass_s_total[rk] += dt

    for ev in events:
        rb = ev["robot"]
        if rb is None:
            continue
        rb = str(rb)
        if ev["kind"] == "shooting" and ev["hub_bound"]:
            shots_counted_by_r[rb] += ev["mult"]
            if not ev["ambiguous"]:
                clean_shots_by_r[rb] += ev["mult"]
        elif ev["kind"] == "passing":
            passes_counted_by_r[rb] += ev["mult"]

    sides = ("blue", "red")
    readings = [
        int(value) if (value := (scores or {}).get(side)) is not None else float("nan")
        for _, scores, _, _ in sc_sorted for side in sides
    ]
    increments = []
    for i, delta in enumerate(native.call("increments", readings, len(readings))):
        if delta > 0:
            t_s, _, period, remaining = sc_sorted[i // 2]
            raw = str(period or "unknown").lower()
            increments.append({
                "t": float(t_s), "alliance": sides[i % 2], "delta": int(delta),
                "period": "auto" if raw == "auto_pause" else raw,
                "shift": _shift_bucket_name(raw, remaining),
            })

    lookbacks = cfg.latency_max_s, cfg.latency_expand_max_s
    evidence = {}
    for side in sides:
        windows = [(inc["t"] - lag, inc["t"]) for inc in increments
                   if inc["alliance"] == side for lag in lookbacks]
        evidence[side] = _ball_windows(events, air_samples, side, windows)

    # The sorted timeline lets us send only the current latency window over the ABI.
    times = [sample[0] for sample in flat_launch]
    prepped = []
    solo_samples = defaultdict(list)
    for inc in increments:
        t, al = inc["t"], inc["alliance"]
        for lookback in lookbacks:
            start, stop = t - lookback, t - cfg.latency_min_s
            rows = flat_launch[bisect_left(times, start):bisect_right(times, stop if stop >= start else t)]
            wb = evidence[al][start, t]
            plan = _claim(rows, al, wb, cfg, roster=roster[al], explicit=has_explicit_roster[al],
                          telemetry=has_box_telemetry, shooting=shoot_s_total, inc=inc)
            if not plan["expand"]:
                break
        prepped.append((inc, plan, wb))
        if plan["calibrate"]:
            solo_samples[plan["teams"][0]].extend((t, inc["delta"], plan["durations"][0]))

    solo_rates = {}
    for rk, intervals in solo_samples.items():
        rate, = native.call("calibrate_solo", [
            cfg.latency_min_s, cfg.latency_max_s, cfg.solo_cal_min_s, cfg.solo_cal_min_pts,
            cfg.min_fire_rate_bps, cfg.max_fire_rate_bps, *intervals,
        ])
        if rate >= 0:
            solo_rates[rk] = rate

    # PASS 2: Attribute every OCR increment using the tiered cascade
    ocr_pts_by_robot: dict[str, float] = defaultdict(float)
    ocr_pts_by_robot_period: dict[tuple[str, str], float] = defaultdict(float)
    ocr_pts_by_robot_shift: dict[tuple[str, str], float] = defaultdict(float)
    method_pts: dict[str, float] = defaultdict(float)
    robot_method_pts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    non_fuel_pts: dict[str, float] = {"blue": 0.0, "red": 0.0}
    attributed_events: list[dict] = []

    for inc, plan, wb in prepped:
        al = inc["alliance"]
        delta = float(inc["delta"])
        period = inc["period"]
        shift = inc["shift"]
        t_s = inc["t"]

        weights, method = _weights(plan, wb, solo_rates, match13_xp, period, cfg)
        if method == "non_fuel_ignored":
            non_fuel_pts[al] += delta
            method_pts[method] += delta
            attributed_events.append({
                "t": round(t_s, 2), "alliance": al, "delta": int(delta),
                "period": period, "shift": shift, "method": method,
                "balls_in_air": wb["peak_balls_in_air"], "splits": {},
            })
            continue

        splits = {}
        for rk, w in weights.items():
            pts = delta * float(w)
            ocr_pts_by_robot[rk] += pts
            ocr_pts_by_robot_period[(rk, period)] += pts
            ocr_pts_by_robot_shift[(rk, shift)] += pts
            robot_method_pts[rk][method] += pts
            splits[rk] = round(pts, 2)
        method_pts[method] += delta
        attributed_events.append({
            "t": round(t_s, 2),
            "alliance": al,
            "delta": int(delta),
            "period": period,
            "shift": shift,
            "method": method,
            "hub_balls_counted": round(float(wb["total_hub_balls"]), 1),
            "balls_in_air": int(wb["peak_balls_in_air"]),
            "ambiguity_frac": round(float(wb["ambiguity_frac"]), 2),
            "splits": splits,
        })

    # PASS 3: Optional official TBA hubScore reconciliation (strips climbs/fouls & handles OCR gaps)
    final_auto: dict[str, float] = defaultdict(float)
    final_teleop: dict[str, float] = defaultdict(float)
    final_shifts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    reconciled_with_tba = False

    SHIFT_TBA_KEYS = (
        ("auto", "autoCount", "auto"),
        ("transition", "transitionCount", "teleop"),
        ("shift1", "shift1Count", "teleop"),
        ("shift2", "shift2Count", "teleop"),
        ("shift3", "shift3Count", "teleop"),
        ("shift4", "shift4Count", "teleop"),
        ("endgame", "endgameCount", "teleop"),
    )

    for al, teams in roster.items():
        if not teams:
            continue
        official = tba_hub_scores.get(al) if isinstance(tba_hub_scores, Mapping) else None
        official = official if isinstance(official, Mapping) else {}
        by_shift = any(official.get(key) is not None for _, key, _ in SHIFT_TBA_KEYS[1:])
        by_period = any(official.get(k) is not None for k in ("auto", "teleop", "autoCount", "teleopCount"))
        if not by_shift and not by_period:
            for r in teams:
                final_auto[r] += ocr_pts_by_robot_period.get((r, "auto"), 0.0)
                final_teleop[r] += (ocr_pts_by_robot_period.get((r, "teleop"), 0.0)
                                    + ocr_pts_by_robot_period.get((r, "unknown"), 0.0))
            continue
        reconciled_with_tba = True
        buckets = SHIFT_TBA_KEYS if by_shift else (
            ("auto", "autoCount", "auto"), ("teleop", "teleopCount", "teleop"),
        )
        points = ocr_pts_by_robot_shift if by_shift else ocr_pts_by_robot_period
        for bucket, key, period in buckets:
            value = official.get(key)
            if value is None and not by_shift:
                value = official.get(period)
            target = float(value or 0)
            if target <= 0:
                continue
            data = [target, by_shift, period == "auto", cfg.match13_min_xp,
                    *match13.xp_inputs(teams, match13_xp)]
            for r in teams:
                data.extend((points.get((r, bucket), 0), shoot_s_by_shift.get((r, bucket), 0),
                             solo_rates.get(r, -1)))
            totals = final_auto if period == "auto" else final_teleop
            for r, pts in zip(teams, native.call("official", data, len(teams))):
                totals[r] += pts
                if by_shift:
                    final_shifts[r][bucket] += pts

    # Collect shooting robot locations (~0.5 s cadence) per robot for shot charts & analytics
    L_m, W_m = 16.541, 8.069
    hub_xy = {"blue": (4.625, W_m * 0.5), "red": (L_m - 4.625, W_m * 0.5)}
    shoot_locs_by_r: dict[str, list[dict]] = defaultdict(list)
    last_loc_t: dict[str, float] = {}
    for t_s, st_map in launch_timeline or ():
        for rk, st in (st_map or {}).items():
            if st.get("action") != "shooting":
                continue
            al = str(st.get("alliance") or "blue")
            if has_explicit_roster.get(al) and str(rk) not in roster_set[al]:
                continue
            if st.get("x") is None or st.get("y") is None:
                continue
            lag = float(st.get("t_lag_s") or 0.0)
            t_eff = max(0.0, float(t_s) - lag)
            if (t_eff - last_loc_t.get(str(rk), -1e9)) < 0.45:
                continue
            last_loc_t[str(rk)] = t_eff
            x, y = float(st["x"]), float(st["y"])
            ax, ay = (L_m - x, W_m - y) if al == "red" else (x, y)
            hx, hy = hub_xy.get(al, (4.625, W_m * 0.5))
            dist_m = float(np.hypot(x - hx, y - hy))
            per_s, sh_s = _period_shift_at(t_eff)
            shoot_locs_by_r[str(rk)].append({
                "t": round(t_eff, 2),
                "period": per_s,
                "shift": sh_s,
                "x": round(x, 2),
                "y": round(y, 2),
                "ax": round(ax, 2),
                "ay": round(ay, 2),
                "dist_to_hub_m": round(dist_m, 2),
            })

    # Assemble per-robot summary
    robots_out: dict[str, dict] = {}
    for al in ("blue", "red"):
        for rk in roster[al]:
            auto_p = float(final_auto.get(rk, 0.0))
            tele_p = float(final_teleop.get(rk, 0.0))
            tot_p = auto_p + tele_p
            sh_s = float(shoot_s_total.get(rk, 0.0))
            est_rate = (
                solo_rates.get(rk)
                if rk in solo_rates
                else (tot_p / sh_s if sh_s >= 1.0 and tot_p > 0 else (
                    shots_counted_by_r.get(rk, 0.0) / sh_s if sh_s >= 1.0 else None
                ))
            )
            locs = shoot_locs_by_r.get(rk) or []
            mean_pos = (
                [round(float(np.mean([p["x"] for p in locs])), 2),
                 round(float(np.mean([p["y"] for p in locs])), 2)]
                if locs else None
            )
            mean_pos_al = (
                [round(float(np.mean([p["ax"] for p in locs])), 2),
                 round(float(np.mean([p["ay"] for p in locs])), 2)]
                if locs else None
            )
            dists_m = [p["dist_to_hub_m"] for p in locs]
            dist_stats = (
                {
                    "mean": round(float(np.mean(dists_m)), 2),
                    "min": round(float(np.min(dists_m)), 2),
                    "max": round(float(np.max(dists_m)), 2),
                }
                if dists_m else None
            )
            robots_out[rk] = {
                "robot": rk,
                "alliance": al,
                "auto_points": round(auto_p, 1),
                "teleop_points": round(tele_p, 1),
                "total_points": round(tot_p, 1),
                "ocr_points": round(float(ocr_pts_by_robot.get(rk, 0.0)), 1),
                "shooting_s": round(sh_s, 2),
                "passing_s": round(float(pass_s_total.get(rk, 0.0)), 2),
                "shots_counted_60hz": int(round(shots_counted_by_r.get(rk, 0.0))),
                "clean_shots_60hz": int(round(clean_shots_by_r.get(rk, 0.0))),
                "passes_counted_60hz": int(round(passes_counted_by_r.get(rk, 0.0))),
                "solo_fire_rate_bps": round(float(solo_rates[rk]), 2) if rk in solo_rates else None,
                "estimated_fire_rate_bps": round(float(est_rate), 2) if est_rate is not None else None,
                "mean_shooting_pos": mean_pos,
                "mean_shooting_pos_alliance": mean_pos_al,
                "shooting_dist_to_hub_m": dist_stats,
                "shooting_positions": locs,
                "method_points": {k: round(v, 1) for k, v in sorted(robot_method_pts.get(rk, {}).items())},
                "shift_points": {k: round(v, 1) for k, v in sorted(final_shifts.get(rk, {}).items())},
            }

    return {
        "reconciled_with_tba": reconciled_with_tba,
        "used_match13": bool(match13_xp),
        "robots": robots_out,
        "alliance_totals": {
            al: {
                "auto_points": round(sum(robots_out[r]["auto_points"] for r in roster[al]), 1),
                "teleop_points": round(sum(robots_out[r]["teleop_points"] for r in roster[al]), 1),
                "total_points": round(sum(robots_out[r]["total_points"] for r in roster[al]), 1),
                "non_fuel_ignored": round(non_fuel_pts[al], 1),
            }
            for al in ("blue", "red")
        },
        "method_totals": {k: round(v, 1) for k, v in sorted(method_pts.items())},
        "events": attributed_events,
    }


def enrich_volleys_with_balls(
    volleys: Sequence[dict],
    ball_events: Sequence[Any],
    attribution: Optional[Mapping[str, Any]] = None,
) -> list[dict]:
    """Attach high-Hz ball counts, fire rates, and attributed points to each volley dict."""
    events = _normalize_events(ball_events)
    attr_events = list((attribution or {}).get("events") or ())
    out = []
    for v in volleys or ():
        v_copy = dict(v)
        rk = str(v.get("robot") or "")
        act = str(v.get("action") or "")
        t0 = float(v.get("t_start") or 0.0)
        t1 = float(v.get("t_end") or t0)
        dur = max(0.1, float(v.get("duration_s") or (t1 - t0)))
        pad0, pad1 = t0 - 0.35, t1 + 0.35

        balls = 0.0
        clean_balls = 0.0
        for ev in events:
            if str(ev.get("robot") or "") != rk:
                continue
            if not (pad0 <= ev["t_launch"] <= pad1):
                continue
            if act == "shooting" and ev["hub_bound"]:
                balls += ev["mult"]
                if not ev["ambiguous"]:
                    clean_balls += ev["mult"]
            elif act == "passing" and ev["kind"] == "passing":
                balls += ev["mult"]
                if not ev["ambiguous"]:
                    clean_balls += ev["mult"]

        v_copy["balls_counted"] = int(round(balls))
        v_copy["clean_balls_counted"] = int(round(clean_balls))
        v_copy["fire_rate_bps"] = round(balls / dur, 2) if balls > 0 else 0.0

        if act == "shooting" and attr_events:
            v_pts = 0.0
            for ae in attr_events:
                ta = float(ae.get("t") or 0.0)
                if (t0 + 0.2) <= ta <= (t1 + 3.2):
                    v_pts += float((ae.get("splits") or {}).get(rk, 0.0))
            v_copy["attributed_points"] = round(v_pts, 1)
        out.append(v_copy)
    return out


def attribute_live_increment(
    alliance: str,
    t_now: float,
    delta: int,
    launch_timeline: Sequence[tuple[float, Mapping[str, dict]]],
    ball_tracker: Any = None,
    solo_rates: Optional[Mapping[str, float]] = None,
    match13_xp: Optional[Mapping[str, Mapping[str, Any]]] = None,
    period: str = "teleop",
    cfg: Optional[AttributionConfig] = None,
) -> tuple[dict[str, float], str]:
    """Lightweight online version for live OCR score updates in ``web/app.py``.

    Returns ``(weights_by_robot_key, method_name)`` where weights sum to 1.0
    (or empty dict when no shooting/ball evidence exists).
    """
    cfg = cfg or AttributionConfig()
    w0 = float(t_now) - cfg.latency_max_s
    w1 = float(t_now) - cfg.latency_min_s

    # Scan only recent tail of launch_timeline
    recent = []
    for t_s, st_map in reversed(launch_timeline or ()):
        if float(t_s) < w0 - 1.0:
            break
        recent.append((float(t_s), st_map))
    recent.reverse()

    flat, _ = _de_lag_samples(recent)
    if ball_tracker is not None:
        ws = ball_tracker.summarize_window(w0, float(t_now), alliance)
        wb = {
            "clean_by_r": ws["per_robot_clean"],
            "all_by_r": ws["per_robot_all"],
            "total_hub_balls": ws["total_hub_balls"],
            "ambiguity_frac": ws["ambiguity_frac"],
            "mean_balls_in_air": ws["mean_balls_in_air"],
            "peak_balls_in_air": ws["peak_balls_in_air"],
        }
    else:
        wb = {
            "clean_by_r": {}, "all_by_r": {}, "total_hub_balls": 0.0,
            "ambiguity_frac": 1.0, "mean_balls_in_air": 0.0, "peak_balls_in_air": 0,
        }

    rows = (s for s in flat if w0 <= s[0] <= w1)
    plan = _claim(rows, alliance, wb, cfg)
    return _weights(plan, wb, solo_rates or {}, match13_xp, period, cfg)
