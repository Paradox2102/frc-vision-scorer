"""From launch rates to the shot credit the replay and scouting read.

The network says how many balls each robot sent in every tenth of a second. The scoreboard says when an alliance gained
points. The scorer's own attribution joins the two, so exports keep their format.
"""

import numpy as np

from web.field.score_attribution import attribute_match_points, enrich_volleys_with_balls
from web.scouting.clock import MatchClock

ON, OFF = 0.55, 0.25  # balls per second to start and to keep a volley
HUB = {"blue": (4.625, 4.03), "red": (11.915, 4.03)}


def spells(rate, on=ON, off=OFF):
    """True while a robot is firing: above ``on``, then until it falls below ``off``."""
    out, now = np.zeros(len(rate), bool), False
    for i, r in enumerate(rate):
        now = r > (off if now else on)
        out[i] = now
    return out


def per_second(rate, width=5):
    """Balls per second over half a second. A tick without a view counts as nothing."""
    return np.convolve(np.nan_to_num(rate), np.ones(width), "same") * 10 / width


def balls(rate, times, keep):
    """One time per expected ball: where the running total passes each half."""
    total = np.cumsum(np.where(keep, np.nan_to_num(rate), 0))
    n = int(total[-1] + 0.5) if len(total) else 0
    return [float(times[np.searchsorted(total, k + 0.5)]) for k in range(n)]


def document(rates, frames, scores, roster, periods, fps, *, ids):
    """The fuel document of a replay, without floor snapshots."""
    times = np.array([f["frame_num"] / fps for f in frames])
    clock = MatchClock(periods)
    at = [clock.at(f["frame_num"]) for f in frames]
    where = {t: {} for t in roster}
    for i, f in enumerate(frames):
        for r in f["robots"]:
            where[r["team_number"]][i] = r.get("attribution_field_pos") or r["field_pos"]
    states, events = [{} for _ in frames], []
    for team, rate in rates.items():
        side = roster[team]
        hub, other = per_second(rate[:, 0]), per_second(rate[:, 1])
        shoot = spells(hub) & (hub >= other)
        away = spells(other) & ~shoot
        for kind, keep, column in (("shooting", shoot, 0), ("passing", away, 1)):
            for t in balls(rate[:, column], times, keep):
                events.append({"t_launch": t, "t_end": t + 0.9, "kind": kind, "alliance": side, "robot": team,
                               "ambiguous": False, "hub_bound": kind == "shooting", "mult": 1})
        for i, pos in where[team].items():
            action = "shooting" if shoot[i] else "passing" if away[i] else "idle"
            states[i][team] = {"action": action, "alliance": side, "x": float(pos[0]), "y": float(pos[1]), "target": list(HUB[side]),
                               "shoot_score": round(float(min(1, hub[i] / 4)), 3), "pass_score": round(float(min(1, other[i] / 4)), 3),
                               "t_lag_s": 0.0, "has_box": bool(not np.isnan(rate[i, 0]))}
    events.sort(key=lambda e: e["t_launch"])
    timeline = list(zip(map(float, times), states, strict=True))
    board = [(float(t), dict(s), c[0] if c else None, c[2] if c else None) for t, s, c in zip(times, scores, at, strict=True)]
    points = attribute_match_points(timeline, board, ball_events=events,
                                    alliances={side: [t for t in roster if roster[t] == side] for side in ("blue", "red")})
    from web.field.fuel_launch import extract_volleys

    # Volleys use match time, points use video time.
    clocked = [(c[1], s) for c, s in zip(at, states, strict=True) if c and c[1] is not None]
    shift = next((float(t) - c[1] for t, c in zip(times, at, strict=True) if c and c[1] is not None), 0.0)
    volleys = enrich_volleys_with_balls(
        extract_volleys(clocked), [{**e, "t_launch": e["t_launch"] - shift, "t_end": e["t_end"] - shift} for e in events],
        {**points, "events": [{**e, "t": float(e["t"]) - shift} for e in points.get("events", ())]})
    return {**ids, "engine": "onepass", "frames": [], "volleys": volleys, "point_attribution": points,
            "shots": {"tick_s": round(float(np.median(np.diff(times))), 4), "t0_s": round(float(times[0]), 4),
                      "hub": {t: [round(float(v), 3) for v in np.nan_to_num(r[:, 0])] for t, r in rates.items()},
                      "other": {t: [round(float(v), 3) for v in np.nan_to_num(r[:, 1])] for t, r in rates.items()}}}
