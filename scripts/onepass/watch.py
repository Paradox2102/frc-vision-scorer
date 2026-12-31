"""A review video of one one-pass job with every layer drawn: field, robots, headings, paths, shots, points.

    python -m scripts.onepass.watch REPLAY_ID OUT.mp4 [--jobs 4] [--from 20 --to 40]
    python -m scripts.onepass.watch REPLAY_ID OUT_DIR --stills 35 60 95.5            seconds of video

The broadcast keeps its full size at the top left. On the right: the field from above, shots and points per robot. Below:
who fired when. Balls in flight are drawn from the shot count along a plain arc. They show what was credited, not where a
camera saw a ball. A mirrored broadcast is shown the right way round.
"""

import argparse
import gzip
import json
import math
import subprocess
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

W, H, SIDE, LOW = 1920, 1080, 640, 360
INK, PANEL, LINE = (30, 24, 20), (44, 36, 31), (84, 72, 64)
WHITE, MUTED = (246, 246, 244), (176, 164, 152)
TEAM = {"red": (84, 84, 255), "blue": (255, 168, 64)}
GOLD, CYAN, GREEN = (40, 205, 255), (230, 210, 60), (120, 220, 120)
HALF, LOWZ, HIGHZ = 0.43, 0.03, 0.16  # bumper half width, bottom and top, in metres
HUB = {"blue": (4.625, 4.03, 1.95), "red": (11.915, 4.03, 1.95)}
FLIGHT = 0.95
AA = cv2.LINE_AA


def text(img, s, x, y, size, color=WHITE, center=False):
    from scripts.whole_match_overlay import glyph

    m = glyph(str(s), size)
    h, w = m.shape[:2]
    x, y = int(x - (w / 2 if center else 0)), int(y - h / 2)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x1 > x0 and y1 > y0:
        m = m[y0 - y:y1 - y, x0 - x:x1 - x]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - m) + np.asarray(color, np.float32) * m
    return w


def blend(img, polygon, color, alpha):
    p = np.int32(np.round(polygon))
    x0, y0 = np.maximum(p.min(0) - 2, 0)
    x1, y1 = np.minimum(p.max(0) + 3, [img.shape[1], img.shape[0]])
    if x1 > x0 and y1 > y0:
        part = img[y0:y1, x0:x1]
        top = part.copy()
        cv2.fillPoly(top, [p - [x0, y0]], color, AA)
        part[:] = cv2.addWeighted(top, alpha, part, 1 - alpha, 0)


FIELD = {"perimeter": (150, 220, 150), "tape": (235, 235, 235), "hub": (225, 205, 90), "bump": (70, 170, 255), "trench": (200, 130, 255),
         "tower": (240, 120, 240), "outpost": (150, 150, 235), "other": (190, 190, 190)}
SHORTEST = {"hub": 0.42, "bump": 0.35, "trench": 0.3, "outpost": 0.4, "tower": 0.25, "perimeter": 0.5}


def draw_field(img, cam, fm):
    """The field's CAD edges through the full lens model. Short inner edges are left out so the shapes stay readable."""
    from web.field.season import wireframe_for

    h, w = img.shape[:2]
    for name, edges in (wireframe_for(fm) or {}).items():
        for edge in edges:
            pts = np.asarray(edge, float).reshape(-1, 3)
            for a, b in zip(pts[:-1], pts[1:], strict=True):
                far = float(np.linalg.norm(b - a))
                if far < SHORTEST.get(name, 0.2):
                    continue
                n = max(2, int(far / 0.12))
                uv, ok = cam.project_checked(a + (b - a) * np.linspace(0, 1, n + 1)[:, None], margin_px=200)
                for i in range(n):
                    if ok[i] and ok[i + 1]:
                        cv2.line(img, tuple(np.int32(np.round(uv[i]))), tuple(np.int32(np.round(uv[i + 1]))), FIELD.get(name, WHITE), 1, AA)


def ease(values, weights, stiff):
    """Smooth rows of numbers without lag: stay near them, but dislike sudden changes of speed. Gaps have weight 0."""
    n = len(values)
    if n < 4:
        return values
    d = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    return spsolve((sparse.diags(weights) + stiff * d.T @ d).tocsc(), np.nan_to_num(values) * weights.reshape(-1, *[1] * (values.ndim - 1)))


def flowing(times, track, seen, face, sure, *, fastest=6.0, bridge=2.0, blink=0.5):
    """How to draw one robot: (track, seen, face) without jitter, blinking or short holes. For pictures only.

    A hole is bridged when the robot could have driven it. A jump no robot can make stays a jump: that is the solver
    changing its mind, and sliding a box across the field would show a drive that never happened."""
    track, seen, face, known = track.copy(), seen.copy(), face.copy(), np.flatnonzero(~np.isnan(track[:, 0]))
    if len(known) < 4:
        return track, seen, face
    gap, far = np.diff(times[known]), np.linalg.norm(np.diff(track[known], axis=0), axis=1)
    cut = np.flatnonzero((far > fastest * gap + 0.3) | (gap > bridge)) + 1
    for part in np.split(known, cut):
        a, b = part[0], part[-1] + 1
        if len(part) < 4:
            continue
        have = np.isin(np.arange(a, b), part)
        track[a:b] = ease(track[a:b], np.where(have, np.where(seen[a:b], 1.0, 0.3), 0.0), 3.0)
        ok = ~np.isnan(face[a:b])
        if ok.sum() < 4:
            continue
        h = np.interp(np.arange(a, b), np.flatnonzero(ok) + a, np.unwrap(face[a:b][ok]))
        h = np.unwrap(h)
        trust = np.where(ok, 0.1 + np.clip(sure[a:b], 0, 1), 0.02)
        for _ in range(4):  # a lone wrong answer loses its say
            soft = ease(h, trust, 4.0)
            trust = np.where(ok, 0.1 + np.clip(sure[a:b], 0, 1), 0.02) / (1 + (np.degrees(h - soft) / 20) ** 2)
        face[a:b] = soft
    edges = np.flatnonzero(np.diff(np.r_[1, seen.astype(int), 1]))
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if b < len(times) and a > 0 and times[b] - times[a] < blink:
            seen[a:b] = True
    return track, seen, face


class Scene:
    def __init__(self, rid):
        from scripts.onepass.shots_audit import views
        from web.field import camera_orientation
        from web.field.calibration import CameraCalibration
        from web.field.field_model import FieldModel
        from web.field.onepass import credit
        from web.field.radar import Radar
        from web.field.season import layout_for_event

        folder = Path("web/replays") / rid
        meta, paths = json.loads((folder / "meta.json").read_text()), json.loads((folder / "whole_match.json").read_text())
        s = meta["summary"]
        self.key, self.fps = paths["summary"]["match_key"], paths["summary"]["source_fps"]
        self.roster = paths["summary"]["whole_match"]["roster"]
        self.teams = [t for c in ("blue", "red") for t, v in self.roster.items() if v == c]
        solved = paths.get("cameras")  # what the engine really used. Older replays only name the stored versions
        self.cams = {n: CameraCalibration.from_json(c["calibration"]) for n, c in solved.items()} if solved else views(s, self.key)
        source = next(p for p in (Path(d) / f"{self.key}.mp4" for d in ("data/videos", "data/test_footage")) if p.exists())
        self.source, self.video = source, camera_orientation.oriented(source, s.get("camera_orientation") or {})
        self.mirrored = [n for n, r in (s.get("camera_orientation") or {}).items() if r.get("status") == "mirrored"]
        self.times = np.array([f["frame_num"] for f in paths["frames"]]) / self.fps
        n, self.track = len(self.times), {t: np.full((len(self.times), 2), np.nan) for t in self.teams}
        self.seen = {t: np.zeros(n, bool) for t in self.teams}
        for i, f in enumerate(paths["frames"]):
            for r in f["robots"]:
                if (t := str(r["team_number"])) in self.track:
                    self.track[t][i], self.seen[t][i] = r["field_pos"][:2], r["state"] == "visible"
        turned = paths.get("headings") or {}
        self.face = {t: np.radians(np.array([np.nan if v is None else v for v in turned[t]["deg"]], float)) if t in turned else np.full(n, np.nan) for t in self.teams}
        self.sure = {t: np.array(turned[t]["sure"]) if t in turned else np.zeros(n) for t in self.teams}
        for t in self.teams:
            self.track[t], self.seen[t], self.face[t] = flowing(self.times, self.track[t], self.seen[t], self.face[t], self.sure[t])
        fuel = json.load(gzip.open(folder / "floor_fuel.json.gz", "rt"))
        self.rate, self.balls = {}, []
        for kind in ("hub", "other"):
            for t in self.teams:
                r = np.array(fuel["shots"][kind].get(t, np.zeros(n)), float)[:n]
                smooth = credit.per_second(r)
                self.rate[t, kind] = smooth
                keep = credit.spells(smooth)
                self.balls += [(b, t, kind) for b in credit.balls(r, self.times, keep)]
        self.balls.sort()
        self.when = [b[0] for b in self.balls]
        self.gains = sorted(((float(e["t"]), {str(k): float(v) for k, v in (e.get("splits") or {}).items()}) for e in fuel["point_attribution"].get("events", ())), key=lambda g: g[0])
        totals = fuel["point_attribution"].get("alliance_totals") or {}
        self.loose = {side: [round(t.get("uncredited") or 0), round(t.get("non_fuel_ignored") or 0)] for side, t in totals.items()}
        self.scores = [(f.get("scores") or {}) for f in meta["frames"]][:n]
        self.seconds = s.get("processing_sec") or (s.get("timings") or {}).get("total")
        fm = FieldModel.load(layout_for_event(self.key.split("_")[0]))
        self.hub = HUB
        self.wire = {}
        for name, cam in self.cams.items():
            w, h = cam.image_size
            dark = np.zeros((h, w, 3), np.uint8)
            draw_field(dark, cam, fm)
            self.wire[name] = dark, (dark.max(2) > 40)
        self.radar = Radar(fm.length_m, fm.width_m, px_per_m=36, field_model=fm)
        base = self.radar._base
        self.zoom = (SIDE - 20) / base.shape[1]
        self.map = cv2.resize(base, None, fx=self.zoom, fy=self.zoom, interpolation=cv2.INTER_AREA)
        self.strip = self.timeline()

    def at(self, t):
        """Index just before t and the share of the way to the next update."""
        i = int(np.clip(bisect_right(self.times, t) - 1, 0, len(self.times) - 2))
        return i, float(np.clip((t - self.times[i]) / max(1e-6, self.times[i + 1] - self.times[i]), 0, 1))

    def where(self, team, t):
        i, a = self.at(t)
        p = (1 - a) * self.track[team][i] + a * self.track[team][i + 1]
        return None if np.isnan(p).any() else p

    def heading(self, team, t):
        i, a = self.at(t)
        h0, h1 = self.face[team][i], self.face[team][i + 1]
        if np.isnan(h0) or np.isnan(h1):
            return None
        return h0 + a * ((h1 - h0 + math.pi) % (2 * math.pi) - math.pi)

    def timeline(self):
        """The strip under the video: one row per robot, gold for shots at the hub, cyan for passes, hatched where unseen."""
        img = np.full((LOW, W + SIDE, 3), INK, np.uint8)
        self.x0, self.x1 = 150, W + SIDE - 30
        t0, t1 = self.times[0], self.times[-1]
        self.to_x = lambda t: self.x0 + (self.x1 - self.x0) * (t - t0) / (t1 - t0)
        for k, team in enumerate(self.teams):
            y = 34 + k * 52
            cv2.rectangle(img, (self.x0, y), (self.x1, y + 44), PANEL, -1)
            text(img, team, 74, y + 22, 24, TEAM[self.roster[team]], True)
            gone = ~self.seen[team]
            for i in np.flatnonzero(gone):
                x = int(self.to_x(self.times[i]))
                cv2.line(img, (x, y + 38), (x, y + 43), LINE, 2)
            for kind, color in (("other", CYAN), ("hub", GOLD)):
                r = np.clip(self.rate[team, kind] / 12, 0, 1) * 36
                pts = [(self.to_x(t), y + 37 - v) for t, v in zip(self.times, r, strict=True)]
                if r.max() > 0.3:
                    cv2.fillPoly(img, [np.int32([(self.x0, y + 37), *pts, (self.x1, y + 37)])], color, AA)
        text(img, "gold: shots at the hub   cyan: passes   ticks: robot not seen, place estimated", self.x0 + 330, 18, 15, MUTED, True)
        return img

    def ring(self, xy, h, z, reach=HALF):
        c, s = math.cos(h), math.sin(h)
        return [(xy[0] + reach * (c * a - s * b), xy[1] + reach * (s * a + c * b), z) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]

    def project(self, cam, points, past=60):
        uv, ok = cam.project_checked(np.asarray(points, float), margin_px=past)
        return np.asarray(uv, float), np.asarray(ok, bool)

    def robot(self, img, cam, name, team, t, i):
        xy = self.where(team, t)
        if xy is None:
            return None
        h, color, seen = self.heading(team, t), TEAM[self.roster[team]], self.seen[team][i]
        past = [self.track[team][j] for j in range(max(0, i - 18), i + 1) if not np.isnan(self.track[team][j]).any()] + [xy]
        uv, ok = self.project(cam, [(x, y, 0.02) for x, y in past])
        for a in range(1, len(uv)):
            if ok[a - 1] and ok[a]:
                cv2.line(img, tuple(np.int32(uv[a - 1])), tuple(np.int32(uv[a])), color, 1 + (a > len(uv) // 2), AA)
        base, okb = self.project(cam, self.ring(xy, h or 0.0, LOWZ), 900)
        roof, okr = self.project(cam, self.ring(xy, h or 0.0, HIGHZ), 900)
        if not (okb.all() and okr.all()):
            return None
        high, wide = img.shape[:2]  # half out of the picture is still drawn, fully outside is not
        if not any(0 <= u <= wide and 0 <= v <= high for u, v in np.concatenate([base, roof])):
            return None
        if h is None:  # position known, direction not: a circle instead of a made-up square
            c, r = base.mean(0), np.linalg.norm(base - base.mean(0), axis=1).mean()
            cv2.ellipse(img, tuple(np.int32(c)), (int(r), max(3, int(np.ptp(base[:, 1]) * 0.6))), 0, 0, 360, color, 2, AA)
        else:
            blend(img, roof, color, 0.28 if seen else 0.10)
            for q in (base, roof):
                cv2.polylines(img, [np.int32(np.round(q))], True, color, 2 if seen else 1, AA)
            for a, b in zip(base, roof, strict=True):
                cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), color, 2 if seen else 1, AA)
            blend(img, np.array([base[0], base[1], roof[1], roof[0]]), WHITE, 0.75 if seen else 0.3)  # the front bumper
            ahead, oka = self.project(cam, [(*xy, HIGHZ), (xy[0] + 0.95 * math.cos(h), xy[1] + 0.95 * math.sin(h), HIGHZ)], 900)
            if oka.all():
                cv2.arrowedLine(img, tuple(np.int32(ahead[0])), tuple(np.int32(ahead[1])), WHITE if seen else MUTED, 2, AA, tipLength=0.28)
        lift, okl = self.project(cam, [(*xy, 1.05)], 900)
        return (lift[0] if okl[0] else roof.min(0)), seen

    def shots(self, img, cam, t):
        a, b = bisect_right(self.when, t - FLIGHT), bisect_right(self.when, t)
        for when, team, kind in self.balls[a:b]:
            start = self.where(team, when)
            if start is None:
                continue
            if kind == "hub":
                goal = self.hub[self.roster[team]]
            else:  # a pass towards the own side
                goal = (start[0] + (-4 if self.roster[team] == "blue" else 4), start[1], 0.1)
            share = np.clip(np.array([(t - when) / FLIGHT - d for d in (0.10, 0.05, 0.0)]), 0, 1)
            rise = 1.6 + 0.12 * math.hypot(goal[0] - start[0], goal[1] - start[1])
            path = [(start[0] + s * (goal[0] - start[0]), start[1] + s * (goal[1] - start[1]), 0.6 + s * (goal[2] - 0.6) + 4 * rise * s * (1 - s)) for s in share]
            uv, ok = self.project(cam, path)
            if ok.all():
                cv2.polylines(img, [np.int32(uv)], False, GOLD if kind == "hub" else CYAN, 3, AA)
                cv2.circle(img, tuple(np.int32(uv[-1])), 5, GOLD if kind == "hub" else CYAN, -1, AA)
                cv2.circle(img, tuple(np.int32(uv[-1])), 5, INK, 1, AA)

    def labels(self, img, tags, t, i):
        """Number plates, pushed apart so that none covers another."""
        placed = []
        for team, (p, seen) in sorted(tags.items(), key=lambda q: -q[1][0][1]):
            rate = max(self.rate[team, "hub"][i], 0)
            away = max(self.rate[team, "other"][i], 0)
            note = f"{rate:.0f}/s" if rate > 0.8 else f"pass {away:.0f}/s" if away > 0.8 else ""
            w = 18 + 15 * len(team) + (12 + 11 * len(note) if note else 0)
            x, y = float(np.clip(p[0], w / 2 + 2, img.shape[1] - w / 2 - 2)), float(np.clip(p[1], 18, img.shape[0] - 18))
            for _ in range(8):
                hit = next((q for q in placed if abs(q[0] - x) < (q[2] + w) / 2 + 4 and abs(q[1] - y) < 34), None)
                if hit is None:
                    break
                y = hit[1] - 35
            y = max(18, y)
            placed.append((x, y, w))
            box = np.array([[x - w / 2, y - 15], [x + w / 2, y - 15], [x + w / 2, y + 15], [x - w / 2, y + 15]])
            blend(img, box, INK, 0.82 if seen else 0.5)
            cv2.polylines(img, [np.int32(box)], True, TEAM[self.roster[team]], 2 if seen else 1, AA)
            text(img, team, x - w / 2 + 9 + 7.5 * len(team), y, 20, WHITE if seen else MUTED, True)
            if note:
                text(img, note, x + w / 2 - 6 - 5.5 * len(note), y, 16, GOLD if rate > 0.8 else CYAN, True)

    def side(self, canvas, t, i):
        panel = canvas[:H, W:]
        panel[:] = INK
        level, _, number = self.key.partition("_")[2].partition("m")
        text(panel, f"{self.key.partition('_')[0]}  {self.key.partition('_')[2]}", 20, 34, 30)
        note = f"one-pass engine, {self.seconds:.0f} s to process" if self.seconds else "one-pass engine"
        text(panel, note + (", mirrored feed corrected" if self.mirrored else ""), 20, 68, 16, MUTED)
        m = self.map.copy()
        for team in self.teams:
            xy = self.where(team, t)
            if xy is None:
                continue
            color, seen, h = TEAM[self.roster[team]], self.seen[team][i], self.heading(team, t)

            def px(p):
                u, v = self.radar.field_to_pixel(p[:2])
                return u * self.zoom, v * self.zoom

            past = [px(self.track[team][j]) for j in range(max(0, i - 30), i + 1) if not np.isnan(self.track[team][j]).any()]
            if len(past) > 1:
                cv2.polylines(m, [np.int32(past)], False, color, 2, AA)
            q = np.array([px(c) for c in self.ring(xy, h or 0.0, 0)])
            cv2.fillPoly(m, [np.int32(np.round(q))], color if seen else tuple(int(0.5 * c + 100) for c in color), AA)
            cv2.polylines(m, [np.int32(np.round(q))], True, INK, 1, AA)
            if h is not None:
                cv2.line(m, tuple(np.int32(q[0])), tuple(np.int32(q[1])), WHITE, 4, AA)
            if self.rate[team, "hub"][i] > 0.8:
                g = px(self.hub[self.roster[team]])
                cv2.line(m, tuple(np.int32(px(xy))), tuple(np.int32(g)), GOLD, 2, AA)
            c = px(xy)
            for d, col in ((3, INK), (1, WHITE)):
                cv2.putText(m, team, (int(c[0] - 6 * len(team)), int(c[1] - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, d, AA)
        y = 92
        panel[y:y + m.shape[0], 10:10 + m.shape[1]] = m
        y += m.shape[0] + 34
        for x, s in ((20, "Team"), (190, "Shots"), (310, "Points"), (440, "Now")):
            text(panel, s, x, y, 17, MUTED)
        done = bisect_right(self.when, t)
        shots = {k: sum(1 for b in self.balls[:done] if b[1] == k and b[2] == "hub") for k in self.teams}
        points = dict.fromkeys(self.teams, 0.0)
        for when, split in self.gains:
            if when > t:
                break
            for k, v in split.items():
                if k in points:
                    points[k] += v
        for k, team in enumerate(self.teams):
            yy = y + 40 + k * 58
            cv2.rectangle(panel, (10, yy - 25), (SIDE - 10, yy + 25), PANEL, -1)
            cv2.rectangle(panel, (10, yy - 25), (16, yy + 25), TEAM[self.roster[team]], -1)
            text(panel, team, 28, yy, 25)
            text(panel, shots[team], 190, yy, 25)
            text(panel, f"{points[team]:.0f}", 310, yy, 25)
            rate, away = self.rate[team, "hub"][i], self.rate[team, "other"][i]
            state, color = (f"shooting {rate:.0f}/s", GOLD) if rate > 0.8 else (f"passing {away:.0f}/s", CYAN) if away > 0.8 else ("hidden", MUTED) if not self.seen[team][i] else ("", MUTED)
            text(panel, state, 440, yy, 18, color)
            sure = self.sure[team][i]
            cv2.rectangle(panel, (440, yy + 17), (440 + int(170 * sure), yy + 20), GREEN if sure > 0.6 else MUTED, -1)
        yy = y + 40 + 6 * 58 + 6
        for s in ("White bumper and arrow: the front. Green bar: how sure.", "Solid: seen now. Thin: hidden, place estimated.",
                  "Gold dots are counted shots drawn on a plain arc,", "not balls a camera followed."):
            text(panel, s, 20, yy, 15, MUTED)
            yy += 23
        now = self.scores[min(i, len(self.scores) - 1)] if self.scores else {}
        text(panel, f"Scoreboard read: blue {now.get('blue', 0)}, red {now.get('red', 0)}", 20, H - 22, 18)

    def draw(self, image, t):
        canvas = np.empty((H + LOW, W + SIDE, 3), np.uint8)
        canvas[:H, :W] = image
        i, _ = self.at(t)
        for name, cam in self.cams.items():
            x, y, w, h = cam.crop_region
            view = canvas[y:y + h, x:x + w]
            lines, mask = self.wire[name]
            view[mask] = (0.4 * view[mask] + 0.6 * lines[mask]).astype(np.uint8)
            tags = {}
            for team in self.teams:
                if (tag := self.robot(view, cam, name, team, t, i)) is not None:
                    tags[team] = tag
            self.shots(view, cam, t)
            self.labels(view, tags, t, i)
        self.side(canvas, t, i)
        canvas[H:] = self.strip
        x = int(self.to_x(t))
        cv2.line(canvas, (x, H + 30), (x, H + LOW - 14), WHITE, 2, AA)
        return canvas


def part(job):
    rid, out, first, last, stride = job
    from web.field.camera_orientation import open_capture

    cv2.setNumThreads(1)
    scene = Scene(rid)
    cap = open_capture(scene.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    cmd = ["ffmpeg", "-loglevel", "error", "-nostdin", "-y", "-f", "rawvideo", "-s", f"{W + SIDE}x{H + LOW}", "-pix_fmt", "bgr24", "-r", f"{scene.fps / stride:.6f}",
           "-i", "pipe:0", "-an", "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "23", "-b:v", "0", "-g", "60", "-pix_fmt", "yuv420p", str(out)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for f in range(first, last):
            ok, image = cap.read()
            if not ok:
                break
            if (f - first) % stride == 0:
                enc.stdin.write(scene.draw(image, f / scene.fps).tobytes())
    return str(out)


def main():
    from web.field.camera_orientation import open_capture

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay")
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--from", dest="start", type=float)
    p.add_argument("--to", dest="stop", type=float)
    p.add_argument("--stills", type=float, nargs="*")
    a = p.parse_args()
    scene = Scene(a.replay)
    if a.stills:
        a.out.mkdir(parents=True, exist_ok=True)
        cap = open_capture(scene.video)
        for t in a.stills:
            cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * scene.fps))
            ok, image = cap.read()
            if ok:
                cv2.imwrite(str(a.out / f"{scene.key}_{t:05.1f}s.jpg"), scene.draw(image, t), [cv2.IMWRITE_JPEG_QUALITY, 92])
        return
    stride = max(1, round(scene.fps / 30))
    first, last = round((a.start or scene.times[0]) * scene.fps), round((a.stop or scene.times[-1]) * scene.fps)
    cuts = [first + round((last - first) * k / a.jobs / stride) * stride for k in range(a.jobs + 1)]
    tmp = a.out.with_suffix(".parts")
    tmp.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        files = list(pool.map(part, [(a.replay, tmp / f"{k}.mp4", cuts[k], cuts[k + 1], stride) for k in range(a.jobs)]))
    (tmp / "list.txt").write_text("".join(f"file '{Path(f).resolve()}'\n" for f in files))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-ss", f"{first / scene.fps:.3f}",
                    "-i", str(scene.source), "-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-shortest", "-movflags", "+faststart", str(a.out)], check=True)
    for f in (*files, tmp / "list.txt"):
        Path(f).unlink()
    tmp.rmdir()
    print(a.out, f"{a.out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
