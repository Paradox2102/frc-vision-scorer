"""Who scored each algae of a 2025 match: robot or human player, net or processor, and when.

The scoreboard says that an algae scored and where (score_steps). The processor has a sensor that counts the ball one to five seconds
after the robot stood at the opening, so the robot's path gives scorer and moment. Net points are entered by hand and come late: there
the ball itself is followed back from the net to where its flight began. A ball in the processor goes to the other alliance's human
player, so a human player can only throw what was delivered before. Points without a ball anybody saw stay without a scorer.
"""

import numpy as np

from web.field import algae_geometry as G

SIZE = G.ALGAE_RADIUS_M * 2
MID = 8.774  # the barge
FLYING = 1.8  # metres a second across the picture: faster than robots carry, slower than anybody throws
LATE = (-0.6, 12.0)  # seconds a net point trails the ball
REACH = 1.3  # metres from a robot's middle to a ball it lets go
AT_PROCESSOR = 1.0  # metres between a robot delivering and the usual spot in front of the processor
ROLLS = (-6.5, 0.0)  # seconds from the count back to the delivery
HANDED = 0.8  # seconds a human player needs at the very least from the delivery to the throw


class Robots:
    """Where every robot was. ``result`` is the engine's, times are seconds of video."""

    def __init__(self, result, fps):
        path = {}
        for f in result["frames"]:
            for r in f["robots"]:
                if r["field_pos"] and r["team_number"]:
                    path.setdefault((r["team_number"], r["alliance"]), []).append((f["frame_num"] / fps, *r["field_pos"]))
        self.path = {k: np.array(v) for k, v in path.items()}

    def at(self, team, t):
        """(place, seconds to the nearest sighting)."""
        v = self.path[team]
        return np.array([np.interp(t, v[:, 0], v[:, i]) for i in (1, 2)]), float(np.abs(v[:, 0] - t).min())

    def closest(self, spot, a, b, side=None):
        """[(metres, team, second)] of the robots (of one alliance) to a spot during a..b, nearest first."""
        out = []
        for team, v in self.path.items():
            m = (v[:, 0] >= a) & (v[:, 0] <= b)
            if (side is None or team[1] == side) and m.any():
                far = np.hypot(*(v[m, 1:] - spot).T)
                out.append((float(far.min()), team[0], float(v[m, 0][far <= far.min() + 0.15][-1])))  # it leaves once the ball is gone
        return sorted(out)


class Hands:
    """Which robot had an algae in its arms, and when. A held ball stays under the line of sight to the robot at a fitting distance."""

    def __init__(self, tracks, robots, near=0.6):
        self.held = {}
        for team, v in robots.path.items():
            times = []
            for tr in tracks:
                t, x, eye = tr["t"], tr["xyz"], tr["eye"]
                if len(t) < 4 or t[-1] < v[0, 0] or t[0] > v[-1, 0]:
                    continue
                place = np.c_[np.interp(t, v[:, 0], v[:, 1]), np.interp(t, v[:, 0], v[:, 2])]
                ray, d = x - eye, place - eye[:2]
                level = np.linalg.norm(ray[:, :2], axis=1)
                along = (d * ray[:, :2]).sum(1) / level
                aside = np.abs(d[:, 0] * ray[:, 1] - d[:, 1] * ray[:, 0]) / level
                share = np.maximum(along / level, 0.05)
                height, depth = eye[2] + ray[:, 2] * share, np.log(share)
                off = aside + 2.5 * np.maximum(0, np.maximum(depth - 0.12, -depth - 0.25)) + np.maximum(0, np.maximum(0.35 - height, height - 2.7))
                times.append(t[off < near])
            self.held[team[0]] = np.unique(np.round(np.concatenate(times), 1)) if times else np.zeros(0)

    def releases(self, team):
        """Seconds at which the robot had a ball for a while and then no longer: thrown, placed, dropped or handed over."""
        h = self.held.get(team, np.zeros(0))
        ends = [t for t, after in zip(h, np.r_[h[1:], np.inf]) if after - t > 0.9]
        out = []
        for t in ends:
            if self.share(team, t - 1.5, t) > 0.5 and self.share(team, t + 0.25, t + 1.75) < 0.35 and (not out or t - out[-1] > 1.5):
                out.append(float(t))
        return out

    def share(self, team, a, b):
        """Part of the time a..b that the robot was seen with a ball."""
        h = self.held.get(team, np.zeros(0))
        return float(((h >= a) & (h <= b)).sum() / max(1.0, (b - a) * 10))


def flights(tracks, nets):
    """Every time a ball flew into a net: [{side, t, start, spot, view, eye}]. ``start`` is when the flight began, ``spot`` where."""
    out = []
    for tr in tracks:
        x, t, box = tr["xyz"], tr["t"], tr["boxes"]
        if len(t) < 4:
            continue
        middle, wide = (box[:, :2] + box[:, 2:]) / 2, np.maximum((box[:, 2:] - box[:, :2]).max(1), 1)
        speed = np.r_[0, np.linalg.norm(np.diff(middle, axis=0), axis=1) / wide[1:] * SIZE / np.maximum(np.diff(t), 0.03)]
        shape = (box[:, 2] - box[:, 0]) / np.maximum(box[:, 3] - box[:, 1], 1)
        round_ = (shape > 0.88) & (shape < 1.14)  # the whole ball shows, so its size can be trusted
        for side, z in nets.items():
            inside = (np.abs(x[:, 0] - MID) < 0.85) & (x[:, 1] > z.y_bounds[0] - 0.6) & (x[:, 1] < z.y_bounds[1] + 0.6) & (x[:, 2] > 1.75) & (x[:, 2] < 4.5)
            # The far net hides behind the graphics: a ball that vanishes on its way up to it counts too, a little less.
            into, last = [(i, True) for i in np.flatnonzero(inside[1:] & ~inside[:-1]) + 1], len(t) - 1
            toward = np.abs(x[max(0, last - 3), 0] - MID) - np.abs(x[last, 0] - MID)
            if (not into and speed[-2:].max() > FLYING and toward > 0.15 and x[last, 2] > 1.3 and np.abs(x[last, 0] - MID) < 2.2
                    and z.y_bounds[0] - 1.5 < x[last, 1] < z.y_bounds[1] + 1.5):
                into = [(last, False)]
            for i, arrived in into:
                fast = [j for j in range(max(1, i - 15), i + 1) if speed[j] > FLYING]
                if not fast:
                    continue
                j = fast[-1]
                while j > 1 and (speed[j - 1] > FLYING * 0.6 or (j > 2 and speed[j - 2] > FLYING)):
                    j -= 1
                j = max(0, j - 1)
                if np.linalg.norm(x[i] - x[j]) < 0.7:
                    continue
                stays = inside[i:i + 8].mean() if arrived else 0.5
                out.append({"side": side, "t": float(t[i]), "start": float(t[j]), "spot": np.median(x[max(0, j - 2):j + 1], axis=0), "view": tr["view"],
                            "before": [(float(t[k]), x[k], bool(round_[k])) for k in range(max(0, j - 15), j + 1)],
                            "eye": tr["eye"], "stays": float(stays), "arrived": arrived})
    out.sort(key=lambda f: f["t"])
    keep = []
    for f in out:  # one ball in two views, or in two pieces of a track
        twin = next((k for k in keep if k["side"] == f["side"] and abs(k["t"] - f["t"]) < 0.8 and np.linalg.norm(k["spot"][:2] - f["spot"][:2]) < 1.6), None)
        if twin is None:
            keep.append(f)
        elif f["start"] < twin["start"]:
            keep[keep.index(twin)] = f
    return keep


def thrower(flight, robots, nets, hands=1):
    """[(how badly it fits in metres, team or "human player")], best first.

    The line of sight to the ball is exact, the distance along it is not: a ball half hidden by a hand or an arm looks small and so
    seems too far away. So a candidate has to stand under that line, at a distance where the ball is at a height it can be let go.
    ``hands`` is how many balls the alliance's human player can have."""
    spot, eye, side = flight["spot"], flight["eye"], flight["side"]

    def off(place, low, high, spot=spot, whole=flight["before"][-1][2]):
        ray = spot - eye
        level = np.linalg.norm(ray[:2])
        d = np.asarray(place)[:2] - eye[:2]
        along = float(d @ ray[:2]) / level
        aside = abs(float(d[0] * ray[1] - d[1] * ray[0])) / level
        share = max(along / level, 0.05)
        height = eye[2] + ray[2] * share
        depth = np.log(share)
        return aside + 2.5 * max(0.0, depth - 0.1, -depth - (0.1 if whole else 0.4)) + max(0.0, low - height, height - high)

    best = []
    for team in robots.path:
        if robots.at(team, flight["start"])[1] < 1.0:  # the robot that carried the ball stays under it, a neighbour does not
            carried = [off(robots.at(team, t)[0], 0.2, 2.6, x, whole) for t, x, whole in flight["before"]]
            best.append((float(np.mean(carried)) + (0.5 if team[1] != side else 0), team[0]))
    if hands > 0:
        best.append((off(nets[side].hp_origin_xy, 0.8, 2.6) * 0.7, "human player"))  # they walk about behind the wall
    return sorted(best)


def shots(side, air, robots, hands, nets):
    """Every algae sent at one alliance's net: [{t, by, sure, seen, base, flight, maybe}]. ``base`` is how doubtful the shot itself is.

    A flight names whoever stood under its start, and a robot that lost its ball that moment settles who it was. A robot at the net
    that loses its ball without a visible flight counts too: the far net is half hidden behind the graphics."""
    z, lost = nets[side], []
    for team in robots.path:
        for t in hands.releases(team[0]):
            place, age = robots.at(team, t)
            if age < 1.0 and abs(place[0] - MID) < 2.7 and z.y_bounds[0] - 0.9 < place[1] < z.y_bounds[1] + 0.9 and team[1] == side:
                lost.append({"t": t, "by": team[0], "used": False})
    out = []
    for f in (f for f in air if f["side"] == side):
        who = []
        for off, name in f["who"]:
            gone = [x for x in lost if x["by"] == name and -0.7 < f["start"] - x["t"] < 1.2]
            still = name != "human player" and hands.share(name, f["start"] + 0.6, f["start"] + 1.8) > 0.6
            who.append((off - 0.6 * bool(gone) + 0.5 * still, name))
        who.sort()
        sure = who[0][0] < REACH and (len(who) < 2 or who[1][0] > who[0][0] + 0.25)
        for x in lost:
            x["used"] |= x["by"] == who[0][1] and -0.7 < f["start"] - x["t"] < 1.2
        out.append({"t": f["t"], "start": f["start"], "by": who[0][1] if sure else None, "how": "thrown", "maybe": [w for _, w in who[:2]], "flight": f,
                    "base": (0.0 if f["arrived"] else 0.6) + (1.2 if f["stays"] < 0.5 else 0) + (0 if who[0][0] < REACH else 1.0)})
    out += [{"t": x["t"] + 0.6, "start": x["t"], "by": x["by"], "how": "let go at the net", "maybe": [x["by"]], "flight": None, "base": 0.9}
            for x in lost if not x["used"]]
    return sorted(out, key=lambda x: x["t"])


def scored(steps, tracks, robots, field):
    """[{t, side, where, by, off, seen}] for the algae among ``steps`` ({side: [score_steps.explain rows + second]})."""
    from scipy.optimize import linear_sum_assignment

    nets, doors = G.barge_net_zones(field), G.processor_zones(field)
    given = {side: [q["second"] for q in steps[other] for _ in range(q["algae"]) if q["readings"] and all("processor" in o for o in q["readings"])]
             for side, other in (("red", "blue"), ("blue", "red")) if other in steps}
    air, hands = flights(tracks, nets), Hands(tracks, robots)
    for f in air:
        f["who"] = thrower(f, robots, nets, sum(t + ROLLS[0] + HANDED < f["start"] for t in given.get(f["side"], ())))
    out = []
    for side, rows in steps.items():
        thrown = []
        for q in rows:
            for n in range(q["algae"]):
                where = {tuple(x for x in o if x in G_KINDS)[n:n + 1] for o in q["readings"]}
                where = next(iter(where))[0] if len(where) == 1 and next(iter(where)) else None
                if where == "processor":
                    near = robots.closest(doors[side].scoring_pose_xy, q["second"] + ROLLS[0], q["second"] + ROLLS[1])  # either alliance: some feed
                    # the other side's processor on purpose, because the ball comes out at their own human player
                    # Close to the opening, a ball in its arms on the way there, none on the way out.
                    near = sorted((far - 0.8 * hands.share(who, at - 3.0, at) + 0.4 * hands.share(who, at + 1.0, at + 3.0), who, at) for far, who, at in near if far < 2.3)
                    sure = bool(near) and near[0][0] < AT_PROCESSOR and (len(near) < 2 or near[1][0] > near[0][0] + 0.4)
                    out.append({"how": "at the processor" if sure else None, "t": near[0][2] if sure else q["second"], "side": side, "where": where, "by": near[0][1] if sure else None, "off": near[0][0] if near else None,
                                "maybe": [x[1] for x in near[:2]], "entered": q["second"]})
                else:
                    thrown.append((q["second"], where))
        if not thrown:
            continue
        tries = shots(side, air, robots, hands, nets)
        # What the human player was given and is not seen throwing is theirs to have thrown unseen, once each.
        got = sorted(t + ROLLS[0] + 3.5 for t in given.get(side, ()))
        for x in (x for x in tries if x["by"] == "human player"):
            before = [g for g in got if g < x["start"]]
            if before:
                got.remove(before[-1])
        n = len(thrown)
        cost = np.full((n, len(tries) + len(got) + n), 1e3)
        cost[:, len(tries) + len(got):] = 4.5  # nobody knows
        for i, (t, _) in enumerate(thrown):
            for j, x in enumerate(tries):
                late = t - x["t"]
                if LATE[0] < late < LATE[1]:
                    cost[i, j] = abs(late - 1.5) * (0.3 if late > 1.5 else 0.8) + x["base"]
            for j, g in enumerate(got):
                if 2.0 < t - g < 25:
                    cost[i, len(tries) + j] = 2.8 + 0.04 * (t - g)
        for i, j in zip(*linear_sum_assignment(cost), strict=True):
            t, where = thrown[i]
            x = tries[j] if j < len(tries) else None
            hidden = x is None and j < len(tries) + len(got)
            out.append({"t": x["start"] if x else t, "side": side, "where": where or "net", "by": x["by"] if x else "human player" if hidden else None,
                        "how": (x["how"] if x["by"] else None) if x else "had a ball" if hidden else None, "off": None,
                        "maybe": x["maybe"] if x else [], "entered": t, "flight": x["flight"] if x else None})
            if x:
                x["scored"] = True
    return sorted(out, key=lambda e: e["t"])


G_KINDS = ("net", "processor")
