"""Did every robot of the line-up take part?

The Blue Alliance does not tell. Since 2026 a team may leave its robot in the pit if somebody of the team reports to the field, and no result
shows it. And a robot nobody saw need not be missing: one that dies under a far trench hides there for the whole match. So a team
without a path gets the strongest word its evidence allows:

    not identified  one more robot of its colour plays than there are names, so its number was never read
    stood still     it was on the field: its station light was on, or it stands in the picture that is left when everything that moved is taken out
    missing         its station light stayed dark for the whole match (lights.never_lit), and it stands nowhere
    not seen        its light is out of view, and it stands nowhere that a camera shows. Almost always missing too
"""

import json
from pathlib import Path

import cv2
import numpy as np

FILENAME = "attendance.json"
VERSION = 1
UNNAMED, STOOD, MISSING, UNSEEN = "not identified", "stood still", "missing", "not seen"
PLAYED = 0.05  # share of the pictures with a measured position. Robots that played reach 0.19 at the very least, normally 0.5 to 0.95
MORE = 0.03  # share of the pictures with one robot more than there are names. Three play: 0.10 to 0.45. One is missing: up to 0.007
SURE, APART = 0.5, 1.2  # detector confidence, and metres between two robots, to count them as two
STILLS = 24  # pictures kept for the one without motion
CAMERAS = {"main": "main", "corner_left": "left corner", "corner_right": "right corner"}
NAMED = 0.4  # share of the match in which a robot with a name near a parked one explains it


class Stills:
    """Keeps some pictures of the pass, 6 MB each."""

    def __init__(self, cams, total):
        self.crops, self.every, self.kept = {n: c.crop_region for n, c in cams.items()}, max(1, total // STILLS), []

    def tap(self, index, frame, image):
        if index % self.every == 0:
            self.kept.append((frame, {n: image[y:y + h, x:x + w].copy() for n, (x, y, w, h) in self.crops.items()}))

    def picture(self, camera, start, end):
        """The median: robots and balls that moved are gone, a parked robot stays. None with too few pictures."""
        rows = [p[camera] for f, p in self.kept if start <= f <= end]
        if len(rows) < 8:
            return None
        return np.partition(np.stack(rows), len(rows) // 2, axis=0)[len(rows) // 2]


def apart(places):
    """How many robots these are, at least."""
    out = []
    for p in places:
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) > APART for q in out):
            out.append(p)
    return len(out)


def crowd(robots, side, names, start, end):
    """Share of the main camera's pictures that show more robots of a colour than ``names``."""
    rows = [r for f, r in robots.items() if start <= f <= end]
    more = sum(apart([r["pos"] for r in row if r["view"] == "main" and r["color"] == side and r["conf"] >= SURE]) > names for row in rows)
    return more / max(1, len(rows))


def word(light, more, parked):
    """(verdict, why) for a team without a path. ``light``: "on", "dark" or None. ``parked``: cameras that show a robot standing there."""
    if more >= MORE:
        return UNNAMED, f"another robot of its colour plays in {100 * more:.0f}% of the pictures, but its number was never read"
    if parked:
        return STOOD, f"a robot stands still in the {' and '.join(CAMERAS.get(n, n) for n in parked)} camera" + (", its station light was dark" if light == "dark" else "")
    if light == "on":
        return STOOD, "its station light was on, but no camera saw it drive"
    if light == "dark":
        return MISSING, "its station light stayed dark for the whole match"
    return UNSEEN, "most likely missing: no camera saw it or its station light"


def check(robots, frames, roster, told, span, parked=lambda side, teams: []):
    """[{team, side, station, verdict, why}] of the teams that did not play, or not under their number.

    ``robots``: what the detector saw, {frame: rows}. ``frames``: solved paths. ``told``: lights.read. ``span``: first and last frame of the match.
    ``parked(side, teams)`` looks for standing robots: [[cameras], ...], one entry per robot. It is only asked if somebody is unaccounted for."""
    from .deliver import stations

    start, end = span
    inside = [f for f in frames if start <= f["frame_num"] <= end]
    places, out = stations(roster), []
    share = {t: sum(r["state"] == "visible" and str(r["team_number"]) == t for f in inside for r in f["robots"]) / max(1, len(inside)) for t in roster}
    for side in ("blue", "red"):
        lost = [t for t in roster if roster[t] == side and share[t] < PLAYED]
        if not lost or not inside:
            continue
        more = crowd(robots, side, 3 - len(lost), start, end)
        lights = {t: "on" if places[t] in (told or {}).get("stations", {}) else "dark" if places[t] in (told or {}).get("dark", ()) else None for t in lost}
        found = parked(side, [t for t in roster if t not in lost]) if more < MORE else []
        # A robot that stands there belongs to a team whose light was on, before one that nobody knows about, before one whose light was dark.
        for t in sorted(lost, key=lambda t: {"on": 0, None: 1, "dark": 2}[lights[t]]):
            verdict, why = word(lights[t], more, found.pop(0) if found else None)
            out.append({"team": t, "side": side, "station": places[t], "verdict": verdict, "why": why})
    return sorted(out, key=lambda r: r["station"])


def standing(net, stills, cams, frames, fps_span, side, teams):
    """Robots of a colour that stand where no named robot does: [[cameras], ...], one entry per robot."""
    from .engine import place

    start, end = fps_span
    inside = [f for f in frames if start <= f["frame_num"] <= end]
    paths = {t: np.array([r["field_pos"][:2] for f in inside for r in f["robots"] if str(r["team_number"]) == t and r["state"] == "visible"]).reshape(-1, 2) for t in teams}
    found = []
    for name, cam in cams.items():
        picture = stills.picture(name, start, end)
        if picture is None:
            continue
        for box, conf, colour in closer(net, picture, name):
            if colour != side or (pos := place(box, cam, cam.crop_region[2:])) is None:  # without bumpers it is a sponsor's logo or a spectator
                continue
            if any((np.hypot(*(xy - pos).T) < 1.5).sum() > NAMED * len(inside) for xy in paths.values() if len(xy)):
                continue
            near = next((f for f in found if np.hypot(f[0][0] - pos[0], f[0][1] - pos[1]) < 2.0), None)
            if near is None:
                found.append([pos, conf, [name]])
            elif name not in near[2]:
                near[2].append(name)
    return [f[2] for f in sorted(found, key=lambda f: -f[1])]


def closer(net, picture, camera, least=0.4):
    """[(box, confidence, colour)] in a picture, also looked at in enlarged parts: most of a parked robot is hidden."""
    h, w = picture.shape[:2]
    parts = [(0, 0, w, h)] + [(x, y, w // 2, h // 2) for x in (0, w // 4, w // 2) for y in (0, h // 4, h // 2)]
    size = net.main_size if camera == "main" else w
    found = []
    for x, y, a, b in parts:
        tile = cv2.resize(picture[y:y + b, x:x + a], (size, round(size * b / a)), interpolation=cv2.INTER_CUBIC if size > a else cv2.INTER_AREA)
        k = size / a
        for box, conf, colour in net.boxes([tile], camera != "main")[0][0]:
            cut = (x and box[0] < 3) or (y and box[1] < 3) or (x + a < w and box[2] > size - 3) or (y + b < h and box[3] > tile.shape[0] - 3)
            if conf >= least and not cut:  # a robot on the edge of a part is whole in another one
                found.append((tuple(float(v) for v in (box[0] / k + x, box[1] / k + y, box[2] / k + x, box[3] / k + y)), float(conf), colour))
    out = []
    for f in sorted(found, key=lambda f: -f[1]):
        u, v = (f[0][0] + f[0][2]) / 2, f[0][3]
        if all(np.hypot(u - (g[0][0] + g[0][2]) / 2, v - g[0][3]) > 0.6 * (g[0][2] - g[0][0]) for g in out):
            out.append(f)
    return out


def brief(rows):
    """For the replay's summary."""
    return [{k: r[k] for k in ("team", "verdict", "why")} for r in rows]


def save(folder, rows):
    (Path(folder) / FILENAME).write_text(json.dumps({"version": VERSION, "absent": rows}))
