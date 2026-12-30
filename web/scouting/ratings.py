"""Evidence behind editable, per-phase scouting grades. No effect on tracking."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import deque
from itertools import pairwise

from web.scouting.motion import Evidence

RATINGS_VERSION = 3

# Match seconds exclude the pause between autonomous and teleop.
REBUILT = [
    ("auto", "Autonomous", 0, 20),
    ("teleop", "Teleop", 20, 130),
    ("endgame", "Endgame", 130, 160),
    ("transition", "Transition", 20, 30),
    ("shift1", "Shift 1", 30, 55),
    ("shift2", "Shift 2", 55, 80),
    ("shift3", "Shift 3", 80, 105),
    ("shift4", "Shift 4", 105, 130),
]


def rating(value, reason, confidence="Low"):
    return {
        "value": value,
        "reason": reason,
        "confidence": confidence if value else None,
    }


def neutral(reason):
    return rating(3, reason, "Needs review")


def evaluate(
    key, duration, known, moving, crossings, pressure, notes, points, total, actions
):
    """All times in seconds. Only observed speed time contributes to inactivity."""
    inactive = (
        known >= 0.8 * duration and moving < 0.5 and not (points or pressure or actions)
    )
    sparse = known < 0.5 * duration
    if sparse:
        return {
            k: rating(
                None,
                "Autonomous has no driver control"
                if k == "drive" and key == "auto"
                else "Less than half the phase has measured speed",
            )
            for k in ("performance", "drive", "stability", "defense")
        }
    if inactive:
        performance = rating(
            1, f"No sustained movement or contribution in {known:.1f} observed seconds"
        )
    elif pressure and not (points or actions):
        performance = rating(3, "Defense only · neutral phase rating")
    elif points and total:
        share = points / total
        performance = rating(
            1 + bisect_right([0.1, 0.25, 0.4, 0.6], share),
            f"{points:.1f} estimated fuel points · {share:.0%} of attributed alliance points",
        )
    elif moving < 0.5 and not (points or actions):
        performance = rating(None, "Insufficient observed time to assess inactivity")
    elif actions:
        performance = neutral(f"{actions} volleys · outcome unclear")
    else:
        performance = neutral(f"{moving:.1f} s moving · role or outcome unclear")

    drive = rating(None, "Autonomous has no driver control")
    if key != "auto":
        attempts = [c for c in crossings if c["outcome"] in ("success", "abort")]
        successes = sum(c["outcome"] == "success" for c in attempts)
        if moving < 0.5:
            drive = rating(None, "Insufficient observed driving")
        elif len(attempts) >= 2:
            drive = rating(
                1 + bisect_right([0.2, 0.4, 0.6, 0.8], successes / len(attempts)),
                f"{successes} of {len(attempts)} crossings completed · {moving:.1f} s driving",
            )
        else:
            drive = neutral(
                f"{moving:.1f} s driving · fewer than two crossing attempts"
            )

    stalls = [c for c in crossings if c.get("stuck", 0) >= 1]
    if inactive:
        stability = rating(1, "No sustained movement or activity observed")
    elif stalls:
        c = max(stalls, key=lambda x: x["stuck"])
        agrees = any(
            n["type"] == "stuck"
            and c["t0"] - 1 <= n["t_match"] <= c["t0"] + c["dur"] + 8
            for n in notes
        )
        reason = f"{c['stuck']:.1f} s stalled" + (
            " · crossing completed" if c["outcome"] == "success" else ""
        )
        stability = rating(
            2 if c["stuck"] >= 5 or len(stalls) > 1 else 3,
            reason + (" · broadcast agrees" if agrees else ""),
            "Medium" if agrees else "Low",
        )
    elif any(n["type"] in ("stuck", "dead", "broken", "tipped") for n in notes):
        stability = neutral("Broadcast reports a problem · check for recovery")
    elif moving < 0.5:
        stability = rating(None, "Insufficient movement evidence to assess stability")
    else:
        stability = rating(
            5 if known >= 0.9 * duration else 4,
            f"{known / duration:.0%} speed coverage · no observed stall or reported issue",
        )

    defense = rating(None, "No defensive attempt observed")
    if pressure:
        defense = rating(
            1 + bisect_right([1, 3, 7, 15], pressure),
            f"{pressure:.1f} s applying pressure · duration only",
        )
    elif any(n["type"] == "defense_played" for n in notes):
        defense = neutral("Defense reported by the announcer · verify on video")
        if not (points or actions):
            performance = rating(3, "Defense reported · neutral phase rating")
            if inactive:
                stability = neutral(
                    "Reported defense conflicts with stationary tracking"
                )
    return {
        "performance": performance,
        "drive": drive,
        "stability": stability,
        "defense": defense,
    }


def incident_time(note, crossings):
    """Attribute a delayed call to the nearest preceding stall without changing the cue."""
    t = note.get("t_match")
    if t is None or note["type"] != "stuck":
        return t
    return max(
        (
            c["t0"]
            for c in crossings
            if c.get("stuck", 0) >= 1 and c["t0"] <= t <= c["t0"] + c["dur"] + 8
        ),
        default=t,
    )


def displacement_conflict(samples, start, end):
    """Veto an inactivity inference when two pairs of raw measurements disagree.

    A gap may split a short drive into fragments with no usable speed. Use
    displacement only as a reason to abstain, never to bridge the gap.
    """
    recent = deque()
    for a, b in pairwise(samples):
        if not (
            start <= a.t_match < b.t_match < end
            and a.slot
            and a.slot == b.slot
            and b.t_match - a.t_match <= 1.5 * a.dt + 1e-9
        ):
            continue
        while recent and b.t_match - recent[0][0].t_match > 1.0:
            recent.popleft()
        for c, d in recent:
            if c.slot != a.slot or d.t_match >= a.t_match:
                continue
            distance = min(
                math.hypot(y.x - x.x, y.y - x.y) for x in (c, d) for y in (a, b)
            )
            if distance >= 1.0:
                return {
                    "frames": [c.frame_num, d.frame_num, a.frame_num, b.frame_num],
                    "min_displacement_m": round(distance, 2),
                }
        recent.append((a, b))
    return None


def card(md, team, defense, notes, phases):
    """Use explicit season windows. Other games support scout-entered grades."""
    if md.year != 2026:
        return [
            {
                "key": k,
                "label": label,
                "performance": rating(None, "Review this season's objectives"),
                "drive": rating(None, "No driving evidence"),
                "stability": rating(None, "Scout review needed"),
                "defense": rating(None, "No defensive attempt observed"),
            }
            for k, label, _, _ in REBUILT[:3]
        ]
    tm = md.teams.get(team)
    alliance, _ = md.station_of(team)
    evidence = Evidence(tm.samples if tm else [], alliance, md.year)
    fuel = md.fuel_attribution or {}
    events = (fuel.get("point_attribution") or {}).get("events") or []
    windows = {p["phase"]: (p["start_s"], p["end_s"]) for p in phases}
    if "teleop" in windows and "endgame" in windows:
        windows["teleop"] = (windows["teleop"][0], windows["endgame"][0])
    crossings = defense.get("crossings", [])
    placed = [(incident_time(n, crossings), n) for n in notes]
    result = []
    for key, label, start, end in REBUILT:
        known, moving = evidence.seconds(start, end)
        pressure = points = total = 0.0
        for ep in defense.get("episodes", []):
            if ep["role"] == "gave" and not ep.get("hidden"):
                pressure += evidence.seconds(
                    max(start, ep["t0"]), min(end, ep["t0"] + ep["s"])
                )[0]
        for event in events:
            if (
                event.get("method") == "non_fuel_ignored"
                or event.get("alliance") != alliance
            ):
                continue
            shift = event.get("shift") or event.get("period")
            if shift != key and not (
                key == "teleop"
                and shift in {"transition", "shift1", "shift2", "shift3", "shift4"}
            ):
                continue
            for robot, value in (event.get("splits") or {}).items():
                value = max(0, float(value or 0))
                total += value
                if str(robot) == str(team):
                    points += value
        # Volley times are source-video seconds, not game-clock seconds.
        lo, hi = windows.get(key, (0, 0))
        actions = sum(
            str(v.get("robot")) == str(team) and lo <= v.get("t_start", -1) < hi
            for v in fuel.get("volleys") or []
        )
        attempts = [
            c
            for c in crossings
            if start <= c["t0"] < end
            and c["dur"] > 0
            and evidence.seconds(c["t0"], c["t0"] + c["dur"])[0] >= 0.8 * c["dur"]
        ]
        comments = [n for t, n in placed if t is not None and start <= t < end]
        grades = evaluate(
            key,
            end - start,
            known,
            moving,
            attempts,
            pressure,
            comments,
            points,
            total,
            actions,
        )
        conflict = None
        if grades["performance"]["value"] == grades["stability"]["value"] == 1:
            conflict = displacement_conflict(evidence.measured, start, end)
            if conflict:
                reason = (
                    "Measured positions shifted by at least "
                    f"{conflict['min_displacement_m']:.2f} m within a second. "
                    "Speed alone cannot establish inactivity."
                )
                for field in ("performance", "stability"):
                    grades[field] = rating(None, reason)
        result.append(
            {
                "inactivity_conflict": conflict,
                "key": key,
                "label": label,
                "start": start,
                "end": end,
                "evidence": evidence.summary(start, end),
                "points": round(points, 1) if events else None,
                **grades,
            }
        )
    return result
