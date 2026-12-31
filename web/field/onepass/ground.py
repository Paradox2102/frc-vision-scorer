"""Coral and algae that lie still, how long they lie there, and which robot takes them away.

A piece at rest keeps its place in the picture. Placed on the carpet it must also have the size a piece has at that spot: what hangs on
a branch or sits in a robot would land far behind and look too big. A robot driving in front hides a piece for a while, so a piece only
counts as taken when it does not come back, and only a robot that was over it can have taken it.
"""

import numpy as np

from web.field import algae_geometry as G

from . import pieces as P

FIELD = (17.55, 8.05)
STILL = 0.35  # of its own size a resting piece may jitter
SPOT = {"coral": 0.35, "algae": 0.45}  # metres within which two sightings are the same piece
BACK = 12.0  # seconds a hidden piece may take to show again
TAKE = 0.95  # metres between a robot's middle and the piece it picks up


def through(eye, spot, centres, wide=1.08, tall=1.95):
    """True when the line of sight to a place on the carpet passes through a reef: then the piece may as well hang on a branch."""
    way = np.r_[spot, 0.0] - eye
    for c in centres.values():
        flat = way[:2]
        near = float(np.clip(((c - eye[:2]) @ flat) / (flat @ flat), 0, 1))
        half = wide**2 - np.linalg.norm(eye[:2] + near * flat - c) ** 2
        if half <= 0:
            continue
        inside = np.sqrt(half) / np.linalg.norm(flat)
        enters, leaves = max(0.0, near - inside), min(1.0, near + inside)
        # The line falls on its way, so it is lowest where it leaves. A piece beside the base only has the edge in front of it.
        if eye[2] + leaves * way[2] < tall and (leaves - enters) * np.linalg.norm(flat) > 0.7:
            return True
    return False


def lying(track, eye, kind):
    """[(first index, last index, place)] of the stretches of one box track that lie still on the carpet."""
    box, t = track["boxes"], track["t"]
    middle, size = (box[:, :2] + box[:, 2:]) / 2, (box[:, 2:] - box[:, :2]).max(1)
    out, i = [], 0
    while i < len(t) - 5:
        j = i
        while j + 1 < len(t) and np.linalg.norm(middle[j + 1] - np.median(middle[i:j + 1], axis=0)) < STILL * size[i]:
            j += 1
        if t[j] - t[i] >= 0.7:
            b = np.median(box[i:j + 1], axis=0)
            radius = G.ALGAE_RADIUS_M if kind == "algae" else G.CORAL_FLOOR_Z_M
            spot = eye.floor([b], z=radius)[0]
            if np.isfinite(spot).all() and 0.1 < spot[0] < FIELD[0] - 0.1 and 0.1 < spot[1] < FIELD[1] - 0.1:
                far = np.linalg.norm(np.r_[spot, radius] - eye.at)
                real = 2 * np.tan(eye.angles([b])[0] / 2) * far  # metres across
                low, high = (0.09, 0.42) if kind == "coral" else (0.28, 0.54)
                if low < real < high:
                    out.append((i, j, spot))
        i = max(j, i + 1)
    return out


def resting(loose, eyes, centres, kind):
    """[{kind, spot, start, stop, views}]: pieces lying on the carpet, seen by any camera. ``loose`` holds box tracks of the kind."""
    found = []
    for tr in loose:
        for i, j, spot in lying(tr, eyes[tr["view"]], kind):
            if min(np.linalg.norm(spot - c) for c in centres.values()) > G.REEF_CIRCUMRADIUS_M + 0.05 and not through(eyes[tr["view"]].at, spot, centres):
                found.append([float(tr["t"][i]), float(tr["t"][j]), spot, tr["view"], j - i])
    found.sort(key=lambda f: f[0])
    out = []
    for a, b, spot, view, n in found:
        same = [o for o in out if np.linalg.norm(o["spot"] - spot) < SPOT[kind] and a - o["stop"] < BACK]
        if same:
            o = min(same, key=lambda o: np.linalg.norm(o["spot"] - spot))
            o["spot"] = (o["spot"] * o["n"] + spot * n) / (o["n"] + n)
            o.update(stop=max(o["stop"], b), n=o["n"] + n, views=o["views"] | {view})
        else:
            out.append({"kind": kind, "spot": np.array(spot), "start": a, "stop": b, "views": {view}, "n": n})
    return [o for o in out if o["stop"] - o["start"] >= 1.0]


def taken(rests, robots, over):
    """Adds ``by`` to every resting piece: the robot that was over it when it went, None when it stayed or nobody can tell."""
    for o in rests:
        o["by"], o["gone"] = None, o["stop"] < over - 1.5
        if not o["gone"]:
            continue
        near = sorted((float(np.hypot(*(robots.at(team, t)[0] - o["spot"]))), team[0]) for team in robots.path
                      for t in np.arange(o["stop"] - 0.3, o["stop"] + 1.3, 0.2) if robots.at(team, t)[1] < 0.5)
        best = {}
        for far, team in near:
            best.setdefault(team, far)
        order = sorted((far, team) for team, far in best.items())
        if order and order[0][0] < TAKE:
            o["by"] = order[0][1] if len(order) < 2 or order[1][0] > order[0][0] + 0.35 else None
            o["maybe"] = [team for far, team in order[:2] if far < TAKE + 0.35]
    return rests


def tracks(seen, cams, frames, fps, kind):
    """Box tracks of one kind in all views, with seconds."""
    return [{**tr, "view": name, "t": tr["frames"] / fps} for name in cams for tr in P.follow(seen[name], frames, kind)]
