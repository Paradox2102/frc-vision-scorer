"""The light over each driver station: is that robot still connected?

Two lamps in the alliance's colour hang above an amber one, under the rail in the middle of every driver station. During a match:

    alliance lamps lit          connected and enabled
    alliance lamps blinking     the field lost the robot: a second lit, a second dark
    amber lit, the others dark  emergency stop
    amber blinking              stopped for the rest of autonomous (from FIRST's manual, not seen on video yet)

    all dark                    the station is bypassed: no robot, or one that does not take part (FIRST's 2026 manual, three cases on video)

They hang at known places, so a calibrated camera says where to look, and which station it is says whose robot it is. ``Watch`` keeps a
small grey cut of every light from the pictures the engine decodes anyway. When the match is over, ``locate`` finds the lamps in
them and ``states`` reads what they did. A light nobody could see is left out and not called dark: people, graphics and the edge of
the picture hide many of them. Only ``never_lit`` may say that one stayed dark, and only beside one that did not.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FILENAME = "lights.json"
VERSION = 1
# Metres. Stations 1 to 3 along the blue wall, measured at Curie and SoCal in 2026. The red wall is the same, turned half a circle.
ALONG = {"2026": (6.95, 5.16, 2.34)}
HEIGHTS = (1.885, 1.815, 1.745)  # upper and lower alliance lamp, amber lamp
SIZE, MOST = 88, 30  # pixels: a cut, and how far from its place a light is ever looked for
WIDE, CLOSE = 4.2, 0.9  # the same in gaps between the two lamps (7 cm), for stations 1 and 3, and for station 2 with the match clock beside it
GOOD = 95.0  # real lights score 104 to 181, signs and graphics up to 89
BEAT = (0.6, 1.4)  # seconds a blinking light stays lit or dark
TURNS = 4  # lit and dark stretches in a row that make it blink, so a loss under about four seconds goes unnoticed
PASSING = 0.45  # seconds. Balls and hands in front of a lamp are gone sooner
LASTING = 2.0  # seconds a lamp must stay amber
CLOCK = 0.46  # metres from station 2's light to the middle of the match clock, towards station 3
DARK = 0.15  # share of the match in which a dark light may seem lit: caps and hands pass in front of it
LOST, ESTOP, ASTOP, FINE, HIDDEN = "lost connection", "emergency stop", "autonomous stop", "connected", "hidden"
STOOD = 1.0  # metres within which a robot without a connection stays, unless somebody pushes it
IDLE = 0.15  # share of the time. Robots that work drive less than this in 2 of 100 half minutes (22 matches)


@dataclass
class Light:
    station: str  # B1 to R3
    camera: str
    x: int  # where the cut starts in the whole picture
    y: int
    lamps: np.ndarray  # (3, 2) pixels in the cut: upper, lower, amber
    clock: np.ndarray | None = None  # where the match clock hangs, for station 2


def spots(station, along, length, width):
    """Field positions of a station's three lamps."""
    y = along[int(station[1]) - 1]
    x, y = (0.0, y) if station[0] == "B" else (length, width - y)
    return [(x, y, z) for z in HEIGHTS]


def places(cams, hide=()):
    """Every light that a camera has in its picture and no graphic covers. ``hide``: (x, y, w, h) of graphics in the whole picture."""
    from web.field.field_model import FieldModel

    season = cams["main"].field_season
    along = ALONG.get(season[:4])
    if along is None:
        return []
    fm, out = FieldModel.load(season), []
    for name, cam in cams.items():
        if cam.K is None:
            continue
        left, top, w, h = cam.crop_region
        if min(w, h) < SIZE:
            continue
        covered = [*hide, *((left + a, top + b, c, d) for a, b, c, d in cam.masks or ())]
        for station in ("B1", "B2", "B3", "R1", "R2", "R3"):
            uv, ok = cam.project_checked(spots(station, along, fm.length_m, fm.width_m), -3, image_size=(w, h))
            if not ok[:2].all():
                continue
            at = uv + (left, top)
            u, v = at[:2].mean(0)
            if any(a - 8 <= u <= a + c + 8 and b - 8 <= v <= b + d + 8 for a, b, c, d in covered):
                continue
            x = int(np.clip(round(u) - SIZE // 2, left, left + w - SIZE))
            y = int(np.clip(round(v) - SIZE // 2, top, top + h - SIZE))
            clock = None
            if station[1] == "2":
                beside = spots(station, (0, along[1] - CLOCK, 0), fm.length_m, fm.width_m)
                clock = cam.project_checked(beside, None, image_size=(w, h))[0][0] + (left, top) - (x, y)
            out.append(Light(station, name, x, y, at - (x, y), clock))
    return out


class Watch:
    """Keeps the cuts during the pass. Costs about 13 MB a light."""

    def __init__(self, cams, *, hide=(), since=None, until=None):
        self.lights, self.rows = places(cams, hide), {}
        self.since, self.until = since or {}, until  # frames a corner camera came to rest, and all of them end

    def tap(self, index, frame, image):
        if self.lights:
            self.rows[index] = frame, [image[q.y:q.y + SIZE, q.x:q.x + SIZE].max(2) for q in self.lights]

    def finish(self, fps, roster, span=None):
        """What ``read`` says about the match, ``span`` being its first and last second. Frees the cuts.

        Recordings run on after the buzzer, when every light goes out."""
        rows, self.rows = [self.rows[i] for i in sorted(self.rows)], {}
        frames, cuts = np.array([f for f, _ in rows]), []
        for k, light in enumerate(self.lights):
            use = np.ones(len(rows), bool) if span is None else (frames >= span[0] * fps) & (frames <= span[1] * fps)
            if light.camera != "main":
                use &= (frames >= self.since.get(light.camera, 0)) & (frames < (np.inf if self.until is None else self.until))
            cuts.append((np.stack([c[k] for _, c in rows]) if rows else np.zeros((0, SIZE, SIZE), np.uint8), use))
        return read(self.lights, cuts, frames / fps, roster)


def gap(lamps):
    return max(float(np.hypot(*(lamps[1] - lamps[0]))), 2.0)


def response(picture, lamps, reach):
    """How much every place within ``reach`` pixels of the expected one looks like two lamps: both bright, darker between them and beside them."""
    blurred = cv2.GaussianBlur(picture.astype(np.float32), (0, 0), 0.8)
    down, middle = lamps[1] - lamps[0], (lamps[0] + lamps[1]) / 2
    beside = sideways(lamps)
    dx, dy = np.meshgrid(np.arange(-reach, reach + 1), np.arange(-reach, reach + 1))

    def at(q):
        return cv2.remap(blurred, (dx + q[0]).astype(np.float32), (dy + q[1]).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    best = None
    for stretch in (0.85, 1.0, 1.15):
        a, b = middle - down * stretch / 2, middle + down * stretch / 2
        sides = np.maximum(at(a + beside) + at(b + beside), at(a - beside) + at(b - beside)) / 2
        score = np.minimum(at(a), at(b)) - 0.8 * sides - 0.2 * at(middle)
        best = score if best is None else np.maximum(best, score)
    (u0, v0), (u1, v1), last = lamps[:2].min(0), lamps[:2].max(0), picture.shape[0] - 3
    best[(dx + u0 < 2) | (dy + v0 < 2) | (dx + u1 > last) | (dy + v1 > last)] = -np.inf  # outside the cut
    return best


def sideways(lamps):
    """From a lamp to the dark place beside it."""
    down = lamps[1] - lamps[0]
    return np.array([-down[1], down[0]]) * 0.95 * max(1.0, 3.0 / max(float(np.hypot(*down)), 1e-3))


def lit_up(cut):
    """One picture of some seconds with the lamps lit, also if they blink for half of them."""
    return np.percentile(cut[::max(1, len(cut) // 40)], 75, axis=0)


def looks(cut, lamps, reach, parts=12, best=3):
    """``response`` over a match. Both lamps must be lit in the same seconds: after an emergency stop the lower alliance lamp and the
    amber one look like a pair in any picture made from the whole match."""
    return np.sort([response(lit_up(p), lamps, reach) for p in np.array_split(cut, parts)], axis=0)[-best:].mean(0)


def follow(cut, lamps, parts=24, reach=5):
    """[(pictures, lamps)] through the match. Somebody leaning on a camera moves the picture by a few pixels, enough to lose a lamp."""
    pieces = np.array_split(np.arange(len(cut)), parts)
    views = [lit_up(cut[p]) for p in pieces]
    start, at = int(np.argmax([response(v, lamps, reach).max() for v in views])), [None] * parts
    for way in (range(start, parts), range(start, -1, -1)):
        here = lamps
        for k in way:
            near = response(views[k], here, reach) - 2.0 * np.hypot(*np.meshgrid(np.arange(-reach, reach + 1), np.arange(-reach, reach + 1)))
            y, x = np.unravel_index(near.argmax(), near.shape)
            if near[y, x] > 0.7 * GOOD:  # dark or hidden: it is still where it was
                here = here + (x - reach, y - reach)
            at[k] = here
    return list(zip(pieces, at, strict=True))


def locate(lights, cuts):
    """[(score, lamps)] per light.

    Cameras fit worst at the edges of the picture, where the walls are, so lights turn up to 30 pixels from their place. Nothing near stations 1 and 3
    looks like one. Beside station 2's light hangs the match clock, which does, so that light is only looked for where the others say it is."""
    out = [None] * len(lights)

    def search(i, start, gaps):
        q = lights[i].lamps + start
        reach = int(min(MOST, round(gaps * gap(q))))
        far = np.hypot(*np.meshgrid(np.arange(-reach, reach + 1), np.arange(-reach, reach + 1)))
        found = looks(cuts[i], q, reach)
        y, x = np.unravel_index((found - 3.5 * far / gap(q)).argmax(), found.shape)
        out[i] = float(found[y, x] - 3.5 * far[y, x] / gap(q)), q + (x - reach, y - reach)

    second = [i for i, q in enumerate(lights) if q.station[1] == "2"]
    for i in range(len(lights)):
        if i not in second:
            search(i, (0, 0), WIDE)
    for i in second:
        wall = [k for k, q in enumerate(lights) if k not in second and (q.camera, q.station[0]) == (lights[i].camera, lights[i].station[0]) and out[k][0] >= GOOD]
        near = min(wall, key=lambda k: lights[k].station) if wall else None  # station 1 is the nearer one
        search(i, (0, 0) if near is None else out[near][1][0] - lights[near].lamps[0], CLOSE)
    return out


def never_lit(lights, cuts, found):
    """Stations whose light is in plain view and stayed dark. ``found`` is what ``locate`` says.

    Where exactly it hangs is known from the light beside it on the same wall, which has to be lit. Without one it stays open: the camera may
    look somewhere else, or a graphic may cover the wall. So does a light near which anything else looks like a pair of lamps."""
    out = []
    for i, q in enumerate(lights):
        beside = [k for k, o in enumerate(lights) if (o.camera, o.station[0]) == (q.camera, q.station[0]) and k != i and found[k][0] >= GOOD]
        if found[i][0] >= GOOD or not beside:
            continue
        k = min(beside, key=lambda k: abs(int(lights[k].station[1]) - int(q.station[1])))
        place = q.lamps + (found[k][1][0] - lights[k].lamps[0])
        apart = gap(place)
        if place[:2].min() < 2 * apart or place[:2].max() > cuts[i].shape[1] - 1 - 2 * apart:
            continue
        reach = cuts[i].shape[1] // 2  # the whole cut: a camera that was turned has its lights far from where they should be
        dx, dy = np.meshgrid(np.arange(-reach, reach + 1), np.arange(-reach, reach + 1))
        score = looks(cuts[i], place, reach)
        if q.clock is not None:
            to = q.clock - q.lamps[0]
            score[(dx * to[0] + dy * to[1]) / np.hypot(*to) > CLOSE * apart] = -np.inf
        if score.max() >= GOOD:
            continue
        full = np.percentile(brightness(cuts[k], found[k][1])[0].mean(0), 85)
        lit = max((brightness(cuts[i], place + (a, b))[0].mean(0) > max(0.45 * full, 25)).mean() for a in (-3, 0, 3) for b in (-3, 0, 3))
        if lit < DARK:
            out.append(q.station)
    return out


def brightness(cut, lamps):
    """(alliance, amber) per picture, each above its surroundings, which follow changes of exposure."""
    cut = cut.astype(np.float32)

    def around(q, top=None):
        x, y = (int(np.clip(round(float(v)), 1, cut.shape[1] - 2)) for v in q)
        v = cut[:, y - 1:y + 2, x - 1:x + 2].reshape(len(cut), 9)
        return v.mean(1) if top is None else np.sort(v, 1)[:, -top:].mean(1)

    beside = sideways(lamps)
    sides = np.median([around(q + s) for q in lamps[:2] for s in (beside, -beside)], axis=0)
    amber = around(lamps[2], 5) - np.maximum(around(lamps[2] + beside), around(lamps[2] - beside))
    return np.array([around(q, 5) for q in lamps[:2]]) - sides, amber


def measured(cut, track):
    """``brightness`` along ``follow``. A nudge falls inside some piece, so every picture may also use the places of the pieces beside its own."""
    parts = []
    for k, (pictures, _) in enumerate(track):
        spots_near = np.unique([np.round(q, 2) for _, q in track[max(0, k - 1):k + 2]], axis=0)
        tries = [brightness(cut[pictures], q) for q in spots_near]
        pick = np.argmax([a.sum(0) for a, _ in tries], axis=0)
        every = np.arange(len(pictures))
        parts.append((np.stack([a for a, _ in tries])[pick, :, every].T, np.stack([b for _, b in tries])[pick, every]))
    return tuple(np.concatenate(v, axis=-1) for v in zip(*parts, strict=True))


def stretches(flags):
    """[(start, stop, value)] of equal neighbours."""
    flags = np.asarray(flags)
    if not len(flags):
        return []
    edges = [0, *(np.flatnonzero(flags[1:] != flags[:-1]) + 1).tolist(), len(flags)]
    return [(a, b, flags[a]) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def steady(flags, least):
    """Without stretches of fewer than ``least`` pictures."""
    flags = np.array(flags)
    for a, b, _ in stretches(flags):
        if b - a < least:
            flags[a:b] = flags[a - 1] if a else flags[b] if b < len(flags) else flags[a]
    return flags


def blinking(lit, rate):
    """[(start, stop)] of the times in which lit and dark take turns every second or so."""
    runs, found, i = stretches(lit), [], 0
    on_beat = [BEAT[0] <= (b - a) / rate <= BEAT[1] for a, b, _ in runs]
    while i < len(runs):
        k = i
        while k < len(runs) and on_beat[k]:
            k += 1
        if k - i >= TURNS:
            first = i - 1 if i and not runs[i - 1][2] and (runs[i - 1][1] - runs[i - 1][0]) / rate <= BEAT[1] else i
            found.append((runs[first][0], runs[k - 1][1]))
        i = max(k, i + 1)
    out = found[:1]
    for a, b in found[1:]:  # somebody in front of the lamp breaks the beat. Only a light that stayed lit ends it
        if any(v and (q - p) / rate > BEAT[1] for p, q, v in stretches(lit[out[-1][1]:a])):
            out.append((a, b))
        else:
            out[-1] = out[-1][0], b
    return out


def first_dark(lit, start, rate):
    """Where a blinking that was recognised from ``start`` on really began: its first dark turn can be too short to count as one."""
    before = stretches(lit[:start])[-2:]
    if len(before) == 2 and before[1][2] and not before[0][2] and (before[1][1] - before[1][0]) / rate <= BEAT[1]:
        return before[0][0]
    return start


def states(lit, amber, times):
    """[(from, to, state)] in seconds, from what the alliance and the amber lamps did in every picture."""
    if len(times) < 2:
        return []
    step = float(np.median(np.diff(times)))
    rate, end = 1 / step, len(times)
    every, amber = np.asarray(lit), np.asarray(amber)
    lit = steady(every, round(PASSING * rate))
    what = np.where(lit, FINE, HIDDEN).astype(object)
    for a, b in blinking(lit, rate):
        what[first_dark(every, a, rate):b] = LOST
    for a, b, v in stretches(what):
        if v != HIDDEN or b - a < LASTING * rate:
            continue
        soon = a + max(1, round(0.5 * rate))
        before = amber[max(0, a - round(rate)):a]
        if amber[soon:b].mean() > 0.8 and (not a or before.mean() < 0.3):  # one goes out as the other comes on
            what[a:end if not any(w - u > rate and f for u, w, f in stretches(lit[b:])) else b] = ESTOP  # nothing ends it before the match does
        elif blinking(steady(amber[a:b], round(PASSING * rate)), rate):
            what[a:b] = ASTOP
    what = steady(what, round(0.8 * rate))
    return [(round(float(times[a]), 2), round(float(times[b] if b < end else times[-1] + step), 2), str(v)) for a, b, v in stretches(what)]


def read(lights, cuts, times, roster):
    """{"stations": {B1: {team, side, camera, score, states}}, "events": [...], "unseen": [stations]}. Seconds are those of the recording.

    ``cuts``: (pictures, which of them count) per light. Of two cameras with the same light, the one that shows it best is read."""
    from .deliver import stations as order

    names = {station: team for team, station in order(roster).items()}
    enough = [i for i, (_, use) in enumerate(cuts) if use.sum() >= 50]
    shown, seen = [lights[i] for i in enough], [cuts[i][0][cuts[i][1]] for i in enough]
    found = locate(shown, seen)
    out, best = {"version": VERSION, "stations": {}, "events": []}, {}
    for i, (score, lamps) in zip(enough, found, strict=True):
        if score >= GOOD and score > best.get(lights[i].station, (0,))[0]:
            best[lights[i].station] = score, lamps, i
    for station, (score, lamps, i) in sorted(best.items()):
        cut, use = cuts[i]
        cut = cut[use]
        alliance, amber = measured(cut, follow(cut, lamps))
        full = np.maximum(np.percentile(alliance, 85, axis=1), 1)
        lit = (alliance > np.maximum(0.45 * full, 25)[:, None]).any(0)
        team = names[station]
        rows = states(lit, amber > max(0.5 * full.mean(), 25), times[use])
        out["stations"][station] = {"team": team, "side": roster[team], "camera": lights[i].camera, "score": round(score, 1), "states": rows}
        out["events"] += [{"station": station, "team": team, "side": roster[team], "kind": what, "t0": a, "t1": b, "lasted": b >= rows[-1][1] - BEAT[1]}
                          for a, b, what in rows if what in (LOST, ESTOP, ASTOP)]
    out["events"].sort(key=lambda e: e["t0"])
    out["dark"] = sorted({s for s in never_lit(shown, seen, found) if s not in out["stations"]})
    out["unseen"] = [s for s in ("B1", "B2", "B3", "R1", "R2", "R3") if s not in out["stations"] and s not in out["dark"]]
    return out


def compare(told, seen):
    """Adds to every event whether the robot really stood still: "agree", "against" or "open". ``seen`` is calls.Seen."""
    for e in told["events"]:
        a, b = min(e["t0"] + 2.0, e["t1"]), e["t1"]  # it may roll on for a moment
        metres, share = seen.driven(e["team"], a, b)
        drove = sum(max(0.0, min(b, q) - max(a, p)) for p, q in seen.drives[e["team"]])
        if share < 0.3:
            e.update(verdict="open", why="robot out of sight")
        elif metres < STOOD or drove < 1.0:
            e.update(verdict="agree", why="robot did not drive")
        elif drove < IDLE * (b - a):  # pushed, or mistaken for another robot for a moment
            e.update(verdict="agree", why=f"robot hardly drove, {drove:.0f} of {b - a:.0f} s")
        else:
            e.update(verdict="against", why=f"robot moved for {drove:.0f} s")
    return told


def during(told, team, a, b):
    """What the light of ``team`` showed from a to b seconds: the worst state, or None if nobody saw it."""
    row = next((s for s in told["stations"].values() if s["team"] == team), None)
    shown = {what for p, q, what in row["states"] if p < b and q > a} if row else set()
    return next((w for w in (ESTOP, LOST, ASTOP, FINE) if w in shown), None)


def brief(told):
    """For the replay's summary."""
    return {"read": {s: v["team"] for s, v in told["stations"].items()}, "dark": told.get("dark", []), "events": [{k: e[k] for k in ("team", "kind", "t0", "t1", "verdict") if k in e} for e in told["events"]]}


def save(folder, told):
    (Path(folder) / FILENAME).write_text(json.dumps(told))
