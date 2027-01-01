"""Where a robot can be while no detector sees it.

The main camera never moves and is calibrated, so for every 15 cm of carpet three things are known in advance: the pixels a robot
would cover there, whether a hub or reef hides them, and whether a robot can stand there at all. A place that looks like the empty
field has no robot on it.

``Route`` finds the path between two sightings of a robot that stays off carpet seen to be empty, at a speed a robot can drive. Places
the main camera measured are never touched. A place only a corner camera gave is dropped when the main camera sees empty carpet there.

The field map and the idea of letting empty carpet count come from Parallax RT by JacobS012 (AGPL-3.0),
https://github.com/JacobS012/frc-vision-scorer, file ``web/realtime/fieldmap.py``. He looks for bumper colour, or none. Here the whole
match is known, so "empty" means that the picture equals the field without robots: bumpers of any colour and people in front are not empty.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

CELL = 0.15
EDGE = 0.25  # a robot's middle stays this far from the wall
SCALE = 0.25  # of the grey pictures, from camera pixels

BODY = (0.30, 0.05, 0.45)  # half width, bottom and top of what any robot fills
CHANGED = 12  # grey levels
STAND_IN = 0.20  # at most this share of the body may look changed. No robot the main camera had measured was called empty then (0 of 4,690)
FOOT = (0.30, 0.35, 0.05, 0.19)  # half width, metres nearer to the camera than the middle, bottom and top of the bumper face it sees
FOOT_BARE = 0.20  # the same for the foot alone (5 of 4,547). A robot changes the picture of carpet a metre in front of it, but not at this strip
GUARD = 0.51  # height of the rail along the field, which hides the foot of a robot next to it
SPAN, STRAY, SLACK = 300, 3, 12  # pixels to either side that count as the same part of the picture, boxes that must reach as low, and pixels of slack


def grid(length, width):
    xs, ys = np.arange(EDGE, length - EDGE + 1e-6, CELL), np.arange(EDGE, width - EDGE + 1e-6, CELL)
    return xs, ys


def small(panel):
    """A small grey copy of one main-view picture."""
    half = cv2.resize(panel, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(cv2.resize(half, None, fx=SCALE / 0.5, fy=SCALE / 0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def crossed(eye, footprint, top, spots, height=0.12):
    """Spots whose bumper is hidden: the line from the camera passes through a convex footprint below its top."""
    eye, poly = np.asarray(eye, float), np.asarray(footprint, float)
    way = spots - eye[:2]
    enter, leave, hit = np.zeros(len(spots)), np.ones(len(spots)), np.ones(len(spots), bool)
    for p, q in zip(poly, np.roll(poly, -1, axis=0), strict=True):
        n = np.array([q[1] - p[1], p[0] - q[0]])
        n = -n if n @ (poly.mean(0) - p) > 0 else n
        num, den = (p - eye[:2]) @ n, way @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = num / den
        enter = np.where(den < 0, np.maximum(enter, t), enter)
        leave = np.where(den > 0, np.minimum(leave, t), leave)
        hit &= ~((den == 0) & (num < 0))
    return hit & (enter < leave) & (eye[2] + (height - eye[2]) * leave < top)


def inside(footprint, spots, margin):
    poly = np.asarray(footprint, np.float32)
    return np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), True) > -margin for x, y in spots])


class Carpet:
    """The tables for one camera. ``field`` is its FieldModel."""

    def __init__(self, camera, field):
        from web.field.occlusion import structure_prisms

        self.camera, self.dims = camera, (field.length_m, field.width_m)
        self.xs, self.ys = grid(*self.dims)
        gx, gy = np.meshgrid(self.xs, self.ys)
        self.shape, self.spots = gx.shape, np.stack([gx, gy], -1).reshape(-1, 2)
        w, h = camera.image_size
        size = tuple(round(round(v * 0.5) * SCALE / 0.5) for v in (h, w))
        eye = np.asarray(camera.camera_center, float)
        ray = self.spots - eye[:2]
        ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-6)
        side = np.stack([-ray[:, 1], ray[:, 0]], 1)
        body, good = self._box(self.spots, side, BODY[0], BODY[1], BODY[2])
        self.body = self._sums(body, size)
        front = self.spots - ray * FOOT[1]
        foot, seen = self._box(front, side, FOOT[0], FOOT[2], FOOT[3])
        self.foot, self.feet = self._sums(foot, size), np.c_[foot[:, [0, 2]].mean(1), foot[:, 3]]
        near = 0.0 if eye[1] < self.dims[1] / 2 else self.dims[1]
        part = np.clip((near - eye[1]) / np.where(np.abs(front[:, 1] - eye[1]) < 1e-6, 1e-6, front[:, 1] - eye[1]), 0, 1)
        self.foot_open = seen & self._within(foot, 0.9) & (eye[2] + (FOOT[2] - eye[2]) * part > GUARD)  # the line of sight passes above the rail
        self.free = np.ones(len(self.spots), bool)
        open_ = np.ones(len(self.spots), bool)
        for p in structure_prisms(field):
            self.free &= ~inside(p.footprint, self.spots, 0.25)
            open_ &= ~crossed(eye, p.footprint, p.z_top, self.spots)
        for x, y, bw, bh in camera.masks or ():  # broadcast graphics
            open_ &= ~((body[:, 2] > x) & (body[:, 0] < x + bw) & (body[:, 3] > y) & (body[:, 1] < y + bh))
        self.open = open_ & good & self._within(body, 0.9)

    def _box(self, middle, side, half, low, high):
        """Pixel boxes [x0, y0, x1, y1] of upright strips, and which of them lie in front of the camera."""
        pts = np.stack([np.c_[middle + side * s * half, np.full(len(middle), z)] for s in (-1, 1) for z in (low, high)], 1)
        uv, ok = self.camera.project_checked(pts.reshape(-1, 3), margin_px=None)
        uv, ok = uv.reshape(-1, 4, 2), ok.reshape(-1, 4).all(1)
        uv[~ok] = 0
        return np.concatenate([uv.min(1), uv.max(1)], 1), ok

    def _within(self, box, share):
        """At least this share of each box is in the picture."""
        w, h = self.camera.image_size
        cut = np.clip(box, 0, [w, h, w, h])
        area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
        return (cut[:, 2] - cut[:, 0]) * (cut[:, 3] - cut[:, 1]) >= share * np.maximum(area, 1e-6)

    @staticmethod
    def _sums(box, size):
        """Where to look up each box in an integral picture of ``size`` (rows, columns), and its area."""
        h, w = size
        b = np.round(box * SCALE)
        x0, y0 = np.clip(b[:, 0], 0, w - 1), np.clip(b[:, 1], 0, h - 1)
        x1, y1 = np.maximum(np.clip(b[:, 2], 1, w), x0 + 1), np.maximum(np.clip(b[:, 3], 1, h), y0 + 1)
        at = [(y * (w + 1) + x).astype(np.intp) for y, x in ((y1, x1), (y0, x1), (y1, x0), (y0, x0))]
        return at, (x1 - x0) * (y1 - y0)

    @staticmethod
    def _share(mask, sums):
        total = cv2.integral(mask, sdepth=cv2.CV_32S).ravel()
        return [(total[a] - total[b] - total[c] + total[d]) / area for (a, b, c, d), area in sums]


class Evidence:
    """The pictures of a match, kept small during the pass and looked up afterwards where a robot is missing.

    ``grey``: what ``small`` gave for every tick. ``boxes``: the robot boxes of every tick in camera pixels."""

    def __init__(self, carpet, grey, boxes):
        self.c, self.grey, self.boxes = carpet, grey, boxes
        n = len(grey)
        some = np.unique(np.linspace(0, n - 1, min(n, 120)).astype(int))
        self.empty = self._field(some)
        self.in_sight = self._in_sight()

    def _in_sight(self):
        """Places whose foot is not below the lowest point any robot's box reached in that part of the picture. What lies lower is
        behind a wall, people or a graphic in front of the field. It never changes, so it would pass for empty carpet."""
        boxes = np.array([b for rows in self.boxes for b in rows], float).reshape(-1, 4)
        if not len(boxes):
            return np.zeros(len(self.c.spots), bool)
        middle, feet = boxes[:, [0, 2]].mean(1), self.c.feet
        columns = np.arange(0, self.c.camera.image_size[0] + SPAN, SPAN / 4)
        low = [np.sort(boxes[np.abs(middle - x) < SPAN, 3])[-STRAY:] for x in columns]
        return feet[:, 1] <= np.interp(feet[:, 0], columns, [v[0] if len(v) == STRAY else -np.inf for v in low]) + SLACK

    def _field(self, some):
        """The field without robots: the median of each pixel over the moments no robot box covers it."""
        stack = self.grey[some].astype(np.float32)
        for k, i in enumerate(some):
            for x0, y0, x1, y1 in np.asarray(self.boxes[i]).reshape(-1, 4) * SCALE:
                stack[k, max(int(y0) - 2, 0) : int(y1) + 3, max(int(x0) - 2, 0) : int(x1) + 3] = np.nan
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                field = np.nanmedian(stack, 0)
        return field  # NaN where a robot always stood

    def look(self, i):
        """Which places are empty at tick ``i``."""
        c = self.c
        changed = ~(np.abs(self.grey[i] - self.empty) < CHANGED)  # never seen without a robot counts as changed
        body, foot = c._share(changed.astype(np.uint8), [c.body, c.foot])
        return c.open & ((body <= STAND_IN) | (c.foot_open & (foot <= FOOT_BARE)))


def wanted():
    """On unless ONEPASS_CARPET=0."""
    return os.environ.get("ONEPASS_CARPET", "1") != "0"


class Watch:
    """Keeps the small pictures of the main camera during the pass, about 0.1 MB each."""

    def __init__(self, camera):
        self.camera, self.pool, self.jobs = camera, ThreadPoolExecutor(2, thread_name_prefix="carpet"), []

    def tap(self, index, frame, image):
        x, y, w, h = map(int, self.camera.crop_region)
        self.jobs.append((frame, self.pool.submit(small, image[y : y + h, x : x + w])))

    def finish(self, solved, seen, trace):
        """Fill the gaps of ``solved`` in place."""
        from web.field.field_model import FieldModel

        kept = {f: j.result() for f, j in self.jobs}
        self.close()
        frames = [f["frame_num"] for f in solved["frames"]]
        boxes = [[r["box"] for r in seen["robots"][f] if r["view"] == "main"] for f in frames]
        carpet = Carpet(self.camera, FieldModel.load(self.camera.field_season))
        evidence = Evidence(carpet, np.stack([kept[f] for f in frames]), boxes)
        return fill(solved, evidence, corner_only(solved, trace, seen["panels"]))

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


# Route
EMPTY_COST = 0.35  # per tick of 0.1 s
MOVE_COST = 1.0  # per tick and square metre
STEP = 0.6  # metres a robot can drive in a tick, with some slack for the two ends
TOUCH, TOUCH_COST = 0.55, 0.5  # no robot stands this close to another, metres, and what it costs per tick
SHORT = 3  # gaps of up to this many ticks stay straight lines
NEAR = 0.35  # metres around a place that decide whether it is empty
NEARBY, NEARBY_COST = 1.0, 0.15  # a robot is still near a dropped corner place: often just behind the hub beside it. Metres, and per tick at
# that distance. It levels off at twice that, below EMPTY_COST: bare carpet counts for more


class Route:
    def __init__(self, evidence):
        self.e, self.c = evidence, evidence.c
        n = int(STEP / CELL)
        self.moves = [(dy, dx, MOVE_COST * CELL**2 * (dx * dx + dy * dy)) for dy in range(-n, n + 1) for dx in range(-n, n + 1)
                      if np.hypot(dx, dy) * CELL <= STEP + 1e-9]
        self._looks = {}

    def look(self, i):
        if i not in self._looks:
            self._looks[i] = self.e.look(i)
        return self._looks[i]

    def worth(self, i, others):
        """What being at each cell is worth at tick ``i``. ``others`` are places of robots known then."""
        out = np.where(self.c.free, 0.0, -50.0) - EMPTY_COST * (self.look(i) & self.e.in_sight)
        for p in others:
            out = out - TOUCH_COST * (np.hypot(*(self.c.spots - p).T) < TOUCH)
        return out

    def cell(self, xy):
        c = self.c
        return (int(np.clip(round((xy[1] - c.ys[0]) / CELL), 0, len(c.ys) - 1)), int(np.clip(round((xy[0] - c.xs[0]) / CELL), 0, len(c.xs) - 1)))

    def is_empty(self, i, xy):
        """The main camera sees bare carpet at a place."""
        near = (np.hypot(*(self.c.spots - xy).T) < NEAR) & self.c.open & self.e.in_sight
        return bool(near.any() and self.look(i)[near].mean() > 0.5)

    def find(self, ticks, start, end, known, nearby=None):
        """Places for ``ticks``. ``start`` and ``end`` are the sightings around them, or None at the ends of the match. ``known(i)`` gives
        the places of the other robots. ``nearby``: {tick: dropped corner place}."""
        shape, n = self.c.shape, int(STEP / CELL)
        total = np.zeros(shape, np.float32)
        if start is not None:
            total[:] = -1e3
            total[self.cell(start)] = 0
        back = []
        for k, i in enumerate(ticks):
            worth = self.worth(i, known(i))
            if nearby and i in nearby:
                worth = worth - NEARBY_COST * np.minimum(((self.c.spots - nearby[i]) ** 2).sum(1) / NEARBY**2, 2)
            if k or start is not None:
                padded = np.pad(total, n, constant_values=-1e6)
                options = np.stack([padded[n - dy : n - dy + shape[0], n - dx : n - dx + shape[1]] - cost for dy, dx, cost in self.moves])
                pick = options.argmax(0)
                total = np.take_along_axis(options, pick[None], 0)[0]
            else:
                pick = np.zeros(shape, int)
            back.append(pick)
            total = total + worth.reshape(shape)
        if end is not None:
            y, x = self.cell(end)
            gy, gx = np.mgrid[: shape[0], : shape[1]]
            d2 = ((gy - y) ** 2 + (gx - x) ** 2) * CELL**2
            total = np.where(d2 <= STEP**2, total - MOVE_COST * d2, total - 20 * d2)
        y, x = np.unravel_index(int(total.argmax()), shape)
        path = []
        for k in range(len(ticks) - 1, -1, -1):
            path.append((self.c.xs[x], self.c.ys[y]))
            if k or start is not None:
                dy, dx, _ = self.moves[back[k][y, x]]
                y, x = y - dy, x - dx
        return np.array(path[::-1])


def smooth(path, start, end, width=2):
    """Take the steps of the grid out of a path without moving its ends."""
    full = np.array([p for p in (start, *path, end) if p is not None], float)
    first = start is not None
    reach = 3 * width
    weight = np.exp(-0.5 * (np.arange(-reach, reach + 1) / width) ** 2)
    out = np.empty_like(path)
    for k in range(len(path)):
        j = k + first
        r = min(reach, j if start is not None else reach, len(full) - 1 - j if end is not None else reach)
        ids = np.clip(np.arange(j - r, j + r + 1), 0, len(full) - 1)
        w = weight[reach - r : reach + r + 1]
        out[k] = (w[:, None] * full[ids]).sum(0) / w.sum()
    return out


def corner_only(result, trace, panels):
    """{(tick, team)} of the rows of a solved match that no main-view box or bumper supports."""
    main = {r["ref"] for rows in panels.values() for r in rows if r["view"] == "main"}
    out = set()
    for i, (frame, update) in enumerate(zip(result["frames"], trace, strict=True)):
        for r in frame["robots"]:
            kind, _, n = (r.get("source") or "").partition("/")
            if r["state"] == "visible" and n and not (int(n) in main if kind == "panel" else update["fused"][int(n)].get("has_main_box")):
                out.add((i, r["team_number"]))
    return out


def fill(result, evidence, suspects=(), *, ends=True):
    """Give every missing robot its most likely place. Changes ``result`` and returns what was done.

    The source of these rows is "motion_estimate", as for the other estimates, so shots are not credited from them.
    Rows with state "visible" are measurements and stay, unless they are among the ``suspects`` of ``corner_only`` and the carpet there
    is empty. Rows with another state, and ticks without the robot, are worked out anew."""
    route, frames = Route(evidence), result["frames"]
    sides = {r["team_number"]: r["alliance"] for f in frames for r in f["robots"] if r.get("team_number")}
    at, dropped = {t: {} for t in sides}, {t: {} for t in sides}
    for i, f in enumerate(frames):
        for r in f["robots"]:
            if r["state"] == "visible" and r.get("team_number"):
                t, xy = r["team_number"], np.asarray(r["field_pos"][:2], float)
                if (i, t) in suspects and route.is_empty(i, xy):
                    dropped[t][i] = xy
                else:
                    at[t][i] = xy
    gaps = []
    for t, seen in at.items():
        ticks = sorted(seen)
        if not ticks:
            continue
        edges = [(a, b) for a, b in zip(ticks, ticks[1:]) if b - a > SHORT + 1 or any(i in dropped[t] for i in range(a + 1, b))]
        if ends:
            edges += [(None, ticks[0])] * (ticks[0] > SHORT) + [(ticks[-1], None)] * (len(frames) - 1 - ticks[-1] > SHORT)
        gaps += [(t, a, b) for a, b in edges]
    gaps.sort(key=lambda g: (g[2] if g[2] is not None else len(frames)) - (g[1] if g[1] is not None else -1))  # short gaps first: they are surer
    done = []
    for t, a, b in gaps:
        ticks = list(range(0 if a is None else a + 1, len(frames) if b is None else b))

        def known(i, t=t):
            return [p[i] for s, p in at.items() if s != t and i in p]

        start, end = None if a is None else at[t][a], None if b is None else at[t][b]
        path = smooth(route.find(ticks, start, end, known, dropped[t]), start, end)
        for i, p in zip(ticks, path, strict=True):
            rows = frames[i]["robots"]
            old = next((r for r in rows if r.get("team_number") == t), None)
            new = {"field_pos": [float(p[0]), float(p[1])], "state": "estimated", "source": "motion_estimate", "evidence": "carpet"}
            if old is None:
                rows.append({"slot": f"carpet/{t}/{ticks[0]}", "alliance": sides[t], "team_number": t, **new})
            else:
                old.update(new)
                old.pop("attribution_field_pos", None)
        done.append({"team": t, "ticks": [ticks[0], ticks[-1]], "dropped": sum(i in dropped[t] for i in ticks)})
    return done
