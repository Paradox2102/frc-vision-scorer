"""From launch rates to the shot credit the replay and scouting read.

The network says how many balls each robot sent in every tenth of a second. The scoreboard says when an alliance gained
points. ``points`` matches the two ball by ball. The scorer's own attribution still writes the document, so exports keep
their format, and its splits are replaced.
"""

import numpy as np

from web.field.score_attribution import attribute_match_points, enrich_volleys_with_balls
from web.scouting.clock import MatchClock

from . import attendance, lights, points

ON, OFF = 0.55, 0.25  # balls per second to start and to keep a volley
HUB = {"blue": (4.625, 4.03), "red": (11.915, 4.03)}


def able(rates, times, told=None, absent=None):
    """(rates without the balls a robot cannot have fired, {team: {"hub", "elsewhere"}} balls taken out).

    The network looks at one robot and the score of its alliance, so a robot that stands beside a scoring partner gets some of the partner's balls.
    Without a connection or after a stop the field keeps a robot disabled, and one that did not play fired nothing. Taken out here, before
    the points are shared, they go to whoever did fire. ``told``: lights.read after lights.compare. ``absent``: attendance.check.

    A light that says so while the cameras saw the robot drive is not believed."""
    out, gone = {t: r.copy() for t, r in rates.items()}, {}
    never = {attendance.MISSING, attendance.UNSEEN, attendance.STOOD}
    off = [(e["team"], (times >= e["t0"]) & (times < e["t1"])) for e in (told or {}).get("events", ())
           if e["kind"] in (lights.LOST, lights.ESTOP, lights.ASTOP) and e.get("verdict") != "against"]
    off += [(r["team"], np.ones(len(times), bool)) for r in absent or () if r["verdict"] in never]
    for team, when in off:
        if team not in out:
            continue
        hub, elsewhere = np.nansum(out[team][when], axis=0)
        out[team][when] = 0.0
        if hub + elsewhere >= 0.05:
            before = gone.get(team, {"hub": 0.0, "elsewhere": 0.0})
            gone[team] = {"hub": round(before["hub"] + float(hub), 1), "elsewhere": round(before["elsewhere"] + float(elsewhere), 1)}
    return out, gone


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


def recredit(doc, rates, scores, roster, times, left, counter=None):
    """Replace who got the points in an attribution document by the ball-by-ball match."""
    counted = {t: np.nan_to_num(r[:, 0]) * spells(per_second(r[:, 0])) for t, r in rates.items()}  # the shots everybody is shown
    found, delay = points.credit(counted, scores, roster, left, counter)
    if counter:
        extra = {s: max(0, int((scores[-1].get(s) or 0) - counter[-1][s])) for s in ("red", "blue")}  # fouls and climbs
    events, by = [], {t: {"auto": 0.0, "teleop": 0.0, "shift": {}} for t in roster}
    for e in doc.get("events", ()):
        side = found[e["alliance"]]
        i = int(np.abs(times - float(e["t"])).argmin())  # its time is rounded
        balls = float(side["gain"][i])
        if balls <= 0:
            continue
        splits = {t: round(float(v), 3) for t, v in zip(side["teams"], side["given"][:, i], strict=True) if v >= 0.005}
        events.append({**e, "delta": int(round(balls)), "method": "matched", "splits": splits, "uncredited": round(max(0.0, balls - sum(splits.values())), 3)})
        for t, v in splits.items():
            by[t]["auto" if e["period"] == "auto" else "teleop"] += v
            by[t]["shift"][e["shift"]] = by[t]["shift"].get(e["shift"], 0.0) + v
    robots = {}
    for t, r in (doc.get("robots") or {}).items():
        mine = by.get(t, {"auto": 0.0, "teleop": 0.0, "shift": {}})
        total = round(mine["auto"] + mine["teleop"], 1)
        robots[t] = {**r, "auto_points": round(mine["auto"], 1), "teleop_points": round(mine["teleop"], 1), "total_points": total, "ocr_points": total,
                     "method_points": {"matched": total}, "shift_points": {k: round(v, 1) for k, v in mine["shift"].items()}}
    totals = {}
    for side, f in found.items():
        mine = [r for t, r in robots.items() if roster.get(t) == side]
        totals[side] = {"auto_points": round(sum(r["auto_points"] for r in mine), 1), "teleop_points": round(sum(r["teleop_points"] for r in mine), 1),
                        "total_points": round(sum(r["total_points"] for r in mine), 1), "non_fuel_ignored": float(extra[side] if counter else sum(p for _, p in f["other"])),
                        "uncredited": round(f["uncredited"], 1)}
    credited = round(sum(t["total_points"] for t in totals.values()), 1)
    return {**doc, "events": events, "robots": robots, "alliance_totals": totals, "method_totals": {"matched": credited}, "delay_s": round(delay / 10, 1),
            "non_fuel": [{"t": round(float(times[i]), 2), "alliance": side, "points": p} for side, f in found.items() for i, p in f["other"]]}


def document(rates, frames, scores, roster, periods, fps, *, ids, counter=None, impossible=None):
    """The fuel document of a replay, without floor snapshots. ``impossible``: the balls that ``able`` took out."""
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
    board = [(float(t), dict(s), c[0] if c else None, c[2] if c else None) for t, s, c in zip(times, counter or scores, at, strict=True)]
    given = attribute_match_points(timeline, board, ball_events=events,
                                   alliances={side: [t for t in roster if roster[t] == side] for side in ("blue", "red")})
    left = [c[2] if c and c[0] == "teleop" and c[2] is not None else np.nan for c in at]
    given = recredit(given, rates, scores, roster, times, left, counter)
    from web.field.fuel_launch import extract_volleys

    # Volleys use match time, points use video time.
    clocked = [(c[1], s) for c, s in zip(at, states, strict=True) if c and c[1] is not None]
    shift = next((float(t) - c[1] for t, c in zip(times, at, strict=True) if c and c[1] is not None), 0.0)
    volleys = enrich_volleys_with_balls(
        extract_volleys(clocked), [{**e, "t_launch": e["t_launch"] - shift, "t_end": e["t_end"] - shift} for e in events],
        {**given, "events": [{**e, "t": float(e["t"]) - shift} for e in given.get("events", ())]})
    changes = [[round(float(t), 2), b["red"], b["blue"]] for i, (t, b) in enumerate(zip(times, counter or (), strict=False)) if i == 0 or b != counter[i - 1]]
    return {**ids, "engine": "onepass", "frames": [], "balls_scored": changes or None, "volleys": volleys, "point_attribution": given, "impossible": impossible or {},
            "shots": {"tick_s": round(float(np.median(np.diff(times))), 4), "t0_s": round(float(times[0]), 4),
                      "hub": {t: [round(float(v), 3) for v in np.nan_to_num(r[:, 0])] for t, r in rates.items()},
                      "other": {t: [round(float(v), 3) for v in np.nan_to_num(r[:, 1])] for t, r in rates.items()}}}
