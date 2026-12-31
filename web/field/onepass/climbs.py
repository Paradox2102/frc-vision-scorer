"""Climbing in 2025: which cage was taken hold of, by whom, and why a robot did not climb.

An untouched cage hangs straight. It mostly tips when a robot takes hold of it, well before the robot leaves the floor. The climb camera
stands on blue's side, so blue robots hide their own cages. There the robot itself tells: a network trained on official results sees
whether it stands or hangs. The official result says who climbed. For everybody else one of four answers:

- ``tried and failed``: it came off the floor at least in part, or held a cage that tipped.
- ``ran out of time``: it reached a free cage in the last seconds and no try was seen. Never counted as a failed try, and only a hint:
  a picture does not show whether it came to climb or to park.
- ``no try seen``: under the barge, nothing more. Not the same as parked on purpose, because many tries stay hidden: against 80 robots judged
  by two reviewers "tried and failed" was right 14 times in 17, but 30 of 44 real tries were not seen, most of them blue ones.
- ``never tried``: it was somewhere else.
"""

import numpy as np

from web.field import algae_geometry as G

TIPPED = 15.0  # degrees away from hanging straight
HOLDS = 0.3  # share of a tipped cage's picture that lies on the robot holding it, on average
LINED_UP = 0.75
ZONE_X = 1.1  # metres from the middle of the barge that count as under it, robot's middle


class Cages:
    """The six cages through the climb camera, tick by tick."""

    def __init__(self, cal, field):
        self.cal, self.slots = cal, G.cage_slots(field)
        self.top = np.array([cal.field_to_image((*c.xy, 1.45)) for c in self.slots], float)
        self.low = np.array([cal.field_to_image((*c.xy, 0.1)) for c in self.slots], float)
        self.times, self.tilt, self.held = [], [], []  # ``held``: the outline that belongs to each cage, or None

    def feed(self, t, found):
        """``found`` is [(side, corners [4, 2], confidence)] of one picture."""
        from scipy.optimize import linear_sum_assignment

        tilt, held = np.full(len(self.slots), np.nan), [None] * len(self.slots)
        for side in ("red", "blue"):
            here = [np.asarray(c, float) for s, c, _ in found if s == side]
            ids = [i for i, c in enumerate(self.slots) if c.alliance == side]
            if not here:
                continue
            cost, angle = np.zeros((len(here), len(ids))), np.zeros((len(here), len(ids)))
            for a, box in enumerate(here):
                edges = np.stack([box[1] - box[0], box[2] - box[1]])
                size = np.linalg.norm(edges, axis=1)
                axis, middle = edges[size.argmax()] / size.max(), box.mean(0)
                for b, i in enumerate(ids):
                    line = self.low[i] - self.top[i]
                    down = line / np.linalg.norm(line)
                    off = middle - self.top[i]
                    along, aside = off @ down, abs(off[0] * down[1] - off[1] * down[0])
                    reach = np.linalg.norm(line)  # about two cages long, so distances come in cages
                    cost[a, b] = aside / (0.45 * reach) + max(0.0, -along, along - reach) / (0.45 * reach)
                    angle[a, b] = np.degrees(np.arccos(np.clip(abs(axis @ down), 0, 1)))
            for a, b in zip(*linear_sum_assignment(cost), strict=True):
                if cost[a, b] < 1.3:
                    tilt[ids[b]], held[ids[b]] = angle[a, b], here[a]
        self.times.append(t)
        self.held.append(held)
        self.tilt.append(tilt)

    def tips(self, hold=1.0):
        """[(cage number, first tick, last tick, largest tilt)]: the stretches in which a cage hung tipped, longer than a bump lasts."""
        t, rows, out = np.array(self.times), np.array(self.tilt).reshape(len(self.times), -1), []
        for i in range(rows.shape[1]):
            seen = np.flatnonzero(np.isfinite(rows[:, i]))
            if len(seen) < 5:
                continue
            smooth = np.array([np.median(rows[seen, i][np.abs(t[seen] - t[q]) <= 0.35]) for q in seen])
            start, last = None, None
            for q, v in [*zip(seen, smooth, strict=True), (None, 0.0)]:
                on = q is not None and v > TIPPED
                if start is not None and (not on or t[q] - t[last] > 2.0):
                    if t[last] - t[start] >= hold:
                        out.append((i, int(start), int(last), float(np.nanmax(rows[start:last + 1, i]))))
                    start = None
                if on:
                    start, last = q if start is None else start, q
        return out


def follow(view, robots=None, cal=None):
    """Robots of the climb camera as tracks with a name: {team: {tick: (box, off the floor?)}}.

    Names are read from the bumpers. A robot whose bumper is hidden, mostly by the banner across the panel, gets the name of the solved
    path that runs under it, as long as that robot is not seen elsewhere in the panel at the same time."""
    tracks, live = [], []
    for n, tick in enumerate(view):
        free = list(range(len(tick["robots"])))
        for tr in sorted(live, key=lambda q: -len(q["ticks"])):
            old, best = tr["ticks"][max(tr["ticks"])][0], None
            for i in free:
                box = tick["robots"][i][0]
                w, h = min(old[2], box[2]) - max(old[0], box[0]), min(old[3], box[3]) - max(old[1], box[1])
                both = max(0, w) * max(0, h)
                same = both / ((old[2] - old[0]) * (old[3] - old[1]) + (box[2] - box[0]) * (box[3] - box[1]) - both)
                if same > 0.35 and (best is None or same > best[0]):
                    best = (same, i)
            if best:
                tr["ticks"][n] = (tick["robots"][best[1]][0], tick["robots"][best[1]][2], tick["robots"][best[1]][1])
                free.remove(best[1])
        for i in free:
            tr = {"ticks": {n: (tick["robots"][i][0], tick["robots"][i][2], tick["robots"][i][1])}, "votes": {}}
            tracks.append(tr)
            live.append(tr)
        for box, team, p in tick["reads"]:
            x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            on = [tr for tr in live if n in tr["ticks"] and (b := tr["ticks"][n][0])[0] <= x <= b[2] and b[1] <= y <= b[3] + 6]
            if on:  # a bumper sits at the foot of its robot
                tr = min(on, key=lambda q: abs(q["ticks"][n][0][3] - box[3]))
                tr["votes"][team] = tr["votes"].get(team, 0) + p
        live = [tr for tr in live if n - max(tr["ticks"]) <= 5]
    out, blank = {}, []
    for tr in sorted(tracks, key=lambda q: -sum(q["votes"].values())):
        total = sum(tr["votes"].values())
        if total >= 1.5 and max(tr["votes"].values()) > 0.7 * total:
            ticks = out.setdefault(max(tr["votes"], key=tr["votes"].get), {})
            for n, v in tr["ticks"].items():
                ticks.setdefault(n, v)
        elif len(tr["ticks"]) >= 8:
            blank.append(tr)
    if robots is None or cal is None:
        return out
    for tr in sorted(blank, key=lambda q: -len(q["ticks"])):
        off = {}
        for n in sorted(tr["ticks"])[::3]:
            box, near = tr["ticks"][n][0], []
            for team, _ in robots.path:
                if n in out.get(team, {}):
                    continue
                side = next(q for q in robots.path if q[0] == team)
                place, age = robots.at(side, view[n]["t"])
                if age > 1.5:
                    continue
                u = cal.field_to_image((*place, 0.0))
                if u is not None:
                    wide = max(20.0, box[2] - box[0])
                    colour = tr["ticks"][n][2] if len(tr["ticks"][n]) > 2 else None
                    near.append((abs(u[0] - (box[0] + box[2]) / 2) / wide + 0.5 * abs(u[1] - box[3]) / wide + (3.0 if colour not in (None, side[1]) else 0.0), team))
            for far, team in near:
                off.setdefault(team, []).append(min(far, 3.0))
        mean = sorted((float(np.mean(v)), team) for team, v in off.items() if len(v) * 3 >= 0.5 * len(tr["ticks"]))
        if mean and mean[0][0] < 0.7 and (len(mean) < 2 or mean[1][0] > mean[0][0] + 0.35):
            ticks = out.setdefault(mean[0][1], {})
            for n, v in tr["ticks"].items():
                ticks.setdefault(n, v)
    return out


def holder(tip, cages, named):
    """[(share, team)] of who a tipped cage hangs on: the robot whose picture it lies on and whose feet are where that cage hangs."""
    i, a, b, _ = tip
    foot, reach = cages.low[i], np.linalg.norm(cages.low[i] - cages.top[i])
    score, count = {}, 0
    for n in range(a, b + 1):
        shape = cages.held[n][i]
        if shape is None:
            continue
        count += 1
        x0, y0, x1, y1 = *shape.min(0), *shape.max(0)
        for team, ticks in named.items():
            if n in ticks:
                q = ticks[n][0]
                on = max(0, min(x1, q[2]) - max(x0, q[0])) * max(0, min(y1, q[3]) - max(y0, q[1])) / max(1, (x1 - x0) * (y1 - y0))
                depth = np.exp(-(((q[3] - foot[1]) / (0.35 * reach)) ** 2))
                score[team] = score.get(team, 0) + on * depth
    return sorted(((v / max(1, count), team) for team, v in score.items()), reverse=True)


def rose(track, last=None, hold=0.8, sure=1.0):
    """(first second, best score) of a robot's longest stretch off the floor, or None. ``track`` is (seconds, scores)."""
    t, v = track
    if len(t) < 5:
        return None
    smooth = np.array([np.median(v[np.abs(t - q) <= 0.45]) for q in t])
    best, start = None, None
    for i, on in enumerate(np.r_[smooth > sure, False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if t[i - 1] - t[start] >= hold and (best is None or t[i - 1] - t[start] > best[2]):
                best = (float(t[start]), float(smooth[start:i].max()), float(t[i - 1] - t[start]))
            start = None
    return best


def verdicts(view, cages, robots, official, end):
    """[{team, side, official, answer, cage, tilt, lifted, watched, at}] for all robots. ``view`` is what the climb camera saw per tick
    (reefscape.barge), ``official`` {team: "DeepCage" | "ShallowCage" | "Parked" | "None"} and ``end`` the video second of the buzzer."""
    named, slots, out = follow(view, robots, cages.cal), cages.slots, []
    side_of = {team: side for team, side in robots.path}
    owned = {}
    for tip in cages.tips():
        who = [(share, team) for share, team in holder(tip, cages, named) if side_of.get(team) == slots[tip[0]].alliance]
        if who and who[0][0] > HOLDS and (len(who) < 2 or who[0][0] > 1.4 * who[1][0]):
            owned.setdefault(who[0][1], []).append((tip, who[0][0]))
    times = np.array([tick["t"] for tick in view])
    for (team, side), v in robots.path.items():
        ticks = named.get(team, {})
        order = sorted(ticks)
        lift = rose((times[order], np.array([ticks[n][1] for n in order]))) if order else None
        last = v[(v[:, 0] > end - 1.5) & (v[:, 0] < end + 1.0)]
        spot = np.median(last[:, 1:], axis=0) if len(last) else v[-1, 1:]
        mine = owned.get(team, [])
        row = {"team": team, "side": side, "official": official.get(team), "at": spot.round(2).tolist(), "watched": round(len(ticks) / max(1, len(view)), 2),
               "cage": slots[mine[-1][0][0]].key if mine else None, "tilt": round(max(m[0][3] for m in mine)) if mine else None,
               "since": round(float(times[mine[0][0][1]]) - end, 1) if mine else None, "lifted": None if lift is None else round(lift[0] - end, 1)}
        under = abs(spot[0] - 8.774) < ZONE_X
        if official.get(team) in ("DeepCage", "ShallowCage"):
            row["answer"] = "climbed"
        elif mine or lift is not None:
            row["answer"] = "tried and failed"
        elif under or official.get(team) == "Parked":
            came = v[(v[:, 0] > end - 4) & (v[:, 0] < end - 2.5)]
            late = len(came) and np.hypot(*(np.median(came[:, 1:], axis=0) - spot)) > 1.0
            near = min(float(np.hypot(*(spot - c.xy))) for c in slots if c.alliance == side)
            row["answer"] = "ran out of time" if late and near < LINED_UP else "no try seen"
        else:
            row["answer"] = "never tried"
        row["sure"] = row["answer"] in ("climbed", "tried and failed", "never tried")
        out.append(row)
    return out
