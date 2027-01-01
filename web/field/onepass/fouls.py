"""Foul calls of a 2026 match: when an alliance was given points for one, how many, and what probably caused it.

The broadcast shows the total score and a ball counter. What lies between them are fouls and climbs. A rise of that gap is a
referee's entry on the tablet, some 3 to 17 seconds after the act. Climbs at the end never showed there while a match was
on, climbs in auto do (15 points, like a major foul), so those are told apart by the official result or by who stood at the tower.

The paths then say what may have caused a call. Only rules that explained calls clearly better than chance on whole events
are named (docs/one-pass-fouls.md). A pin does not show in positions, so it is only named when a referee counted it. Most calls
keep no cause.

``referees`` adds what the officials showed. A raised flag right before the points confirms a call. One without points can be a
warning, or a foul that was entered after the match. ``lights`` says whether a robot that is named was connected at all.
"""

import json
from pathlib import Path

import numpy as np

from web.scouting.clock import MatchClock

from . import lights

FILENAME = "fouls.json"
MINOR, MAJOR = 5, 15
HOLD = 4  # readings in a row, half a second apart, that must show the same gap
LENGTH, WIDTH = 16.541, 8.069  # metres
TOWER = (2.1, 3.96, 1.6)  # a robot at its tower: this close to its own wall, around this y, this far to either side
TOUCH = 1.25  # metres between the centres of robots that touch
OVER = 0.45  # metres a centre is past the middle when the bumpers are all across
UNSEEN = 0.6  # seconds a path may be guessed
AUTO_CLIMB = 27.0  # seconds into the match by when a climb in auto has shown
ALONE, OWED = 4.0, 3.0  # strength a signal needs without points after it, and when the official result has more foul points than the screen
BEFORE = (-0.5, 6.5)  # seconds from a foul signal to its points. Half of them take 2 to 3
COUNTED = 8.0  # seconds after the last swing of a count within which points belong to that pin
PAIR = 1.6  # metres between two robots in a pin
CLEAR = 1.83  # metres (6 ft) a robot has to back off to end a pin
SOON = 8.0  # seconds from an act to the signal for it
SHOWN = 4.0  # seconds a warning or a penalty stays on the replay page
OTHER = {"red": "blue", "blue": "red"}


def rises(gaps, hold=HOLD):
    """[(time, points)] of lasting changes in [(time, total minus balls)]. A withdrawn foul is negative."""
    out, now = [], 0
    for i, (t, gap) in enumerate(gaps):
        if gap == now or gap < 0 or gap % MINOR:
            continue
        ahead = [g for _, g in gaps[i:i + hold]]
        if len(ahead) >= min(hold, 3) and all(g == gap for g in ahead):
            out.append((t, gap - now))
            now = gap
    return out


def official(breakdown):
    """{side: points and counts} from The Blue Alliance's breakdown, or None before it is published.

    ``points`` are what the side was given, ``minor`` and ``major`` what it committed."""
    if not breakdown or any("foulPoints" not in (breakdown.get(s) or {}) for s in OTHER):
        return None
    return {s: {"points": b["foulPoints"], "minor": b.get("minorFoulCount") or 0, "major": b.get("majorFoulCount") or 0,
                "auto_climb": b.get("autoTowerPoints") or 0} for s in OTHER for b in [breakdown[s]]}


class Paths:
    """Where every robot was, as steady rows per analysed picture. Guessed stretches are left out."""

    def __init__(self, frames, roster, periods, fps):
        clock = MatchClock(periods)
        self.times = np.array([f["frame_num"] for f in frames]) / fps
        at = [clock.at(f["frame_num"]) for f in frames]
        self.period = np.array([a[0] if a else "" for a in at])
        self.left = np.array([a[2] if a else np.nan for a in at])
        self.side, self.at = dict(roster), {}
        rows = {t: [] for t in roster}
        for i, f in enumerate(frames):
            for r in f["robots"]:
                if r["state"] == "visible" and str(r["team_number"]) in rows:
                    rows[str(r["team_number"])].append((i, *r["field_pos"][:2]))
        for t, seen in rows.items():
            xy = np.full((len(frames), 2), np.nan)
            if seen:
                i = np.array([s[0] for s in seen])
                near = np.searchsorted(self.times[i], self.times)
                known = self.times[i]
                away = np.minimum(np.abs(self.times - known[np.clip(near - 1, 0, len(i) - 1)]), np.abs(self.times - known[np.clip(near, 0, len(i) - 1)]))
                for k in (0, 1):
                    xy[:, k] = np.interp(self.times, known, [s[k + 1] for s in seen])
                xy[away > UNSEEN] = np.nan
            self.at[t] = xy

    def home(self, team):
        """A path seen from the team's own wall: x grows away from it."""
        xy = self.at[team]
        return xy if self.side[team] == "blue" else np.array([LENGTH, WIDTH]) - xy

    def at_tower(self, team):
        x, y = self.home(team).T
        return (x < TOWER[0]) & (np.abs(y - TOWER[1]) < TOWER[2])

    def spells(self, yes, least):
        """[(first, last picture)] of stretches at least ``least`` seconds long."""
        edge = np.flatnonzero(np.diff(np.r_[0, yes.astype(int), 0]))
        tick = float(np.median(np.diff(self.times)))
        return [(a, b - 1) for a, b in zip(edge[::2], edge[1::2], strict=True) if (b - a) * tick >= least - 1e-6]


def touches(paths):
    """G420: a robot against an opponent that is at its own tower in the last 30 seconds."""
    out = []
    late = (paths.period == "teleop") & (paths.left <= 31)
    for victim in paths.side:
        there = paths.at_tower(victim) & late
        if not there.any():
            continue
        for robot, side in paths.side.items():
            if side == paths.side[victim]:
                continue
            apart = np.hypot(*(paths.at[robot] - paths.at[victim]).T)
            for a, b in paths.spells(there & (apart < TOUCH), 0.2):
                out.append({"rule": "G420", "robot": robot, "other": victim, "from": a, "to": b, "within": 20.0,
                            "why": f"{robot} touched {victim} at its tower in the last 30 seconds"})
    return out


def crossings(paths):
    """G403: a robot all the way over the centre line in auto."""
    out = []
    for robot in paths.side:
        over = paths.home(robot)[:, 0] - LENGTH / 2
        for a, b in paths.spells((over > OVER) & (paths.period == "auto"), 0.3):
            out.append({"rule": "G403", "robot": robot, "other": None, "from": a, "to": b, "within": 22.0,
                        "why": f"{robot} was over the centre line in auto"})
    return out


def pinned(count, paths):
    """The two opponents that were together while a referee counted: {robots, share of the time, metres}, or None."""
    now, best = (paths.times >= count["from"] - 2) & (paths.times <= count["to"]), None
    for a, side in paths.side.items():
        for b, other in paths.side.items():
            if side != "red" or other != "blue":
                continue
            apart = np.hypot(*(paths.at[a][now] - paths.at[b][now]).T)
            share = float(np.mean(np.nan_to_num(apart, nan=99.0) < PAIR)) if now.any() else 0.0
            if share >= 0.5 and (best is None or (share, -np.nanmean(apart)) > best[:2]):
                best = share, -float(np.nanmean(apart)), a, b
    return best and {"red": best[2], "blue": best[3], "share": round(best[0], 2), "metres": round(-best[1], 2)}


def apart(a, b):
    """Whether two boxes (x0, y0, x1, y1) hold two people. Somebody whose arm goes up can be found twice."""
    return abs(a[0] + a[2] - b[0] - b[2]) > 1.2 * max(a[2] - a[0], b[2] - b[0]) or abs(a[3] - b[3]) > 0.6 * max(a[3] - a[1], b[3] - b[1])


def shown(signs):
    """Signals of several officials at the same moment are one: [{kind, from, to, strength, swings, boxes}]."""
    out = []
    for e in sorted(signs, key=lambda e: e["from"]):
        last = next((o for o in reversed(out) if o["kind"] == e["kind"] and e["from"] <= o["to"] + 1.0), None)
        if last is None:
            out.append({"kind": e["kind"], "from": e["from"], "to": e["to"], "strength": e["strength"], "swings": e["swings"], "boxes": [e["box"]]})
        else:
            last.update(to=max(last["to"], e["to"]), strength=max(last["strength"], e["strength"]), swings=max(last["swings"], e["swings"]))
            if all(apart(e["box"], b) for b in last["boxes"]):
                last["boxes"].append(e["box"])
    return [{**o, "from": round(o["from"], 2), "to": round(o["to"], 2), "strength": round(o["strength"], 1)} for o in out]


def join(calls, signs, paths, strong):
    """Gives every call the signal that came before it, and a counted pin as its cause. Returns (signals without points, counts)."""
    signs = shown(signs)
    signals, counts = ([e for e in signs if e["kind"] == k] for k in ("signal", "count"))
    for e in counts:
        e["robots"] = pinned(e, paths)
    for c in calls:
        near = [e for e in signals if BEFORE[0] <= c["t"] - e["from"] <= BEFORE[1]]
        best = max(near, key=lambda e: e["strength"], default=None)
        c["signal"] = best and {k: best[k] for k in ("from", "to", "strength", "boxes")}
        for e in near:
            e["call"] = c["t"]
        count = next((e for e in reversed(counts) if e["from"] + 1 <= c["t"] <= e["to"] + COUNTED), None)
        if count is not None:
            count.setdefault("calls", []).append(c["t"])
            if c["cause"] is None:
                pair = count["robots"]
                who = f"{pair[c['alliance']]} pinned {pair[c['given_to']]}, " if pair else ""
                c["cause"] = {"rule": "G418", "robot": pair and pair[c["alliance"]], "other": pair and pair[c["given_to"]],
                              "why": f"{who}a referee counted {count['swings']} swings", "from": count["from"], "to": count["to"]}
    return [e for e in signals if "call" not in e and e["strength"] >= strong], counts


def cause(t, side, points, acts, paths, within=None):
    """The act of a robot of ``side`` that best explains a call at ``t``, or None. Both rules are major fouls. ``within``: seconds
    to look back, if ``t`` is when an official signalled. Points take longer to show."""
    if points < MAJOR:
        return None
    fits = [a for a in acts if paths.side[a["robot"]] == side and paths.times[a["from"]] <= t + 0.5 and paths.times[a["to"]] >= t - (within or a["within"])]
    if not fits:
        return None
    best = max(fits, key=lambda a: a["to"] - a["from"])
    return {**{k: best[k] for k in ("rule", "robot", "other", "why")},
            "from": round(float(paths.times[best["from"]]), 2), "to": round(float(paths.times[best["to"]]), 2)}


def guess(rule, robot, other):
    """What probably happened, short enough for the picture."""
    return {"G418": f"Likely G418: {robot} pinned {other}", "G420": f"Likely G420: {robot} touched {other} at its tower",
            "G403": f"Likely G403: {robot} crossed the centre line in auto"}[rule]


def steps(doc, paths, acts):
    """What the replay page shows, in the order of time: [{state, side, robots, text, from, to, since, call}].

    ``state`` is counting, warning or penalty. ``side`` committed it, if known. ``robots``: the offender first, empty if nothing tells who it
    was. Then no guess is made either: robots touch as often at any other moment as right before a signal. ``since`` is when it began, ``call``
    the time of the points, None without any."""
    calls, out = doc["calls"], []

    def add(state, side, robots, text, start, end, since=None, call=None):
        out.append({"state": state, "side": side, "robots": robots, "text": text, "from": round(start, 2), "to": round(end, 2),
                    "since": round(start if since is None else since, 2), "call": call})

    counts = doc["counts"] or []
    for e in counts:
        pair = e["robots"]
        # who pins whom is known from the points, also from those of a count of the same two robots shortly before or after
        same = [o for o in counts if o is e or (pair and o["robots"] and abs(o["from"] - e["from"]) < 20 and all(o["robots"][s] == pair[s] for s in OTHER))]
        side = next((c["alliance"] for o in sorted(same, key=lambda o: o is not e) for c in calls if c["t"] in o.get("calls", ())), None)
        robots = [] if pair is None else [pair[side], pair[OTHER[side]]] if side else [pair["red"], pair["blue"]]
        named = robots and f"{robots[0]} on {robots[1]}" if side else robots and f"{robots[0]} and {robots[1]}"
        end = e["to"] + 0.6
        add("counting", side, robots, f"Likely a pin: {named}" if robots else "A referee counts a pin", e["from"], end, e["from"] - 2)
        if not e.get("calls"):
            after = (paths.times > e["to"]) & (paths.times < e["to"] + 4)
            free = bool(robots) and bool((np.nan_to_num(np.hypot(*(paths.at[robots[0]] - paths.at[robots[1]])[after].T)) > CLEAR).any())
            went = f"{robots[0]} let {robots[1]} go in time" if free and side else f"{named} came apart in time" if free else "the count stopped, no points followed"
            add("warning", side, robots, f"Pin: {went}", end, end + SHOWN, e["from"] - 2)
    for c in calls:
        why, sign, robots = c["cause"], c.get("signal"), []
        text, start, since = f"{size(c['points'])}, cause not known", sign["from"] if sign else c["t"], None
        end = max(start, c["t"]) + SHOWN
        if why and why["robot"]:
            robots, text, since = [r for r in (why["robot"], why["other"]) if r], guess(why["rule"], why["robot"], why["other"]), why["from"]
            if why["rule"] == "G418":
                start = sign["from"] if sign else min(c["t"], why["to"])
                end = max(start + SHOWN, c["t"] + 2)
            elif sign and sign["from"] - why["to"] > SOON:
                end = sign["to"] + SHOWN
            else:
                start, end = why["from"], max(why["to"], sign["to"] if sign else 0) + SHOWN
        elif why:
            text = f"{size(c['points'])} after a pin count"
        add("penalty", c["alliance"], robots, text, start, end, since, c["t"])
    truth, signals = doc["official"], doc["signals"] or []
    owed = {s: truth[s]["points"] - doc["live"][s] for s in OTHER if truth[s]["points"] > doc["live"][s]} if truth else {}
    for e in signals:
        if truth and not owed:
            add("warning", None, [], "A referee signalled, no points followed", e["from"], e["to"] + SHOWN)
            continue
        given = next(iter(owed)) if len(owed) == 1 else None  # only one alliance got points that the screen never showed
        why = given and cause(e["from"], OTHER[given], owed[given], acts, paths, SOON)
        if why:
            add("penalty", OTHER[given], [r for r in (why["robot"], why["other"]) if r], guess(why["rule"], why["robot"], why["other"]),
                why["from"], max(why["to"], e["to"]) + SHOWN, why["from"])
        else:
            add("penalty", given and OTHER[given], [], "A referee signalled, no points on the screen", e["from"], e["to"] + SHOWN)
    out.sort(key=lambda s: s["from"])
    for i, s in enumerate(out):  # one thing at a time about the same robots
        later = next((o["from"] for o in out[i + 1:] if set(o["robots"]) == set(s["robots"])), None)
        if later is not None:
            s["to"] = min(s["to"], later)
    return [s for s in out if s["to"] > s["from"]]


def size(points):
    return {MINOR: "Minor foul", MAJOR: "Major foul"}.get(points, f"{points} points")


def climbed(t, side, paths):
    """Whether a robot of ``side`` stood at its own tower as auto ended, for a rise at ``t``."""
    auto = np.flatnonzero((paths.period == "auto") & (paths.left <= 3) & (paths.times <= t + 0.5))
    return any(paths.at_tower(r)[auto].any() for r, s in paths.side.items() if s == side)


def read(gaps, frames, roster, periods, fps, breakdown=None, signs=None, told=None):
    """The document of a match. ``gaps`` {side: [(analysed picture, total minus balls)]} as the scoreboard showed them, ``signs`` what
    ``referees.Watch`` saw and ``told`` what the station lights showed, None if nobody looked."""
    paths, truth = Paths(frames, roster, periods, fps), official(breakdown)
    acts = touches(paths) + crossings(paths)
    auto = np.flatnonzero(paths.period == "auto")
    start = float(paths.times[auto[0]]) if len(auto) else float(paths.times[0])
    calls, climbs = [], []
    for given in OTHER:
        side, mine = OTHER[given], []
        climb = truth[given]["auto_climb"] if truth else None
        for t, points in rises([(float(paths.times[i]), g) for i, g in gaps.get(given, ()) if i < len(paths.times)]):
            if points < 0:  # the referee took one back
                taken = next((c for c in reversed(mine) if c["points"] == -points and c["withdrawn"] is None), None)
                if taken:
                    taken["withdrawn"] = round(t, 2)
                continue
            while points >= MAJOR and t - start < AUTO_CLIMB and (climb >= MAJOR if truth else not climb and climbed(t, given, paths)):
                climbs.append({"t": round(t, 2), "alliance": given, "points": MAJOR})
                points, climb = points - MAJOR, climb - MAJOR if truth else MAJOR
            if points:
                i = int(np.abs(paths.times - t).argmin())
                mine.append({"t": round(t, 2), "alliance": side, "given_to": given, "points": points, "period": str(paths.period[i]) or None,
                             "left": None if np.isnan(paths.left[i]) else round(float(paths.left[i]), 1), "withdrawn": None,
                             "cause": cause(t, side, points, acts, paths)})
        calls += mine
    calls.sort(key=lambda c: c["t"])
    live = {s: sum(c["points"] for c in calls if c["given_to"] == s and c["withdrawn"] is None) for s in OTHER}
    owed = truth is not None and any(truth[s]["points"] > live[s] for s in OTHER)
    unpaid, counts = join(calls, signs, paths, OWED if owed else ALONE) if signs is not None else (None, None)
    for c in calls:
        if told and c["cause"] and c["cause"]["robot"]:
            light = lights.during(told, c["cause"]["robot"], c["cause"]["from"], c["cause"]["to"])
            c["cause"]["light"] = light if light in (lights.LOST, lights.ESTOP) else None
    doc = {"calls": calls, "signals": unpaid, "counts": counts, "climbs": sorted(climbs, key=lambda c: c["t"]), "live": live, "official": truth}
    return {**doc, "steps": steps(doc, paths, acts)}


def save(folder, doc):
    target = Path(folder) / FILENAME
    tmp = target.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(doc, allow_nan=False, separators=(",", ":")))
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
