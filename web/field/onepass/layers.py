"""Everything the layered replay page draws over a recording of a match, from a finished one-pass replay folder.

The page itself is web/static/layers.html. The app serves it for every one-pass replay at /layers/<replay>/, and
scripts/onepass/replay_page.py writes the same files for a hosted copy.
"""

import gzip
import json
import uuid
from html import escape
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

ABOUT = {2026: "field wireframe, bumper boxes, team numbers, paths, shots, passes, a map from above, points per robot and a timeline of who fired when",
         2025: "field wireframe, robots, team numbers, paths, corals on their branches, algae, pieces on the ground, climbs, a map from above, pieces per robot and a timeline of who scored when"}
SHORTEST = {"hub": 0.62, "bump": 0.35, "trench": 0.3, "outpost": 0.6, "tower": 0.25, "perimeter": 0.5}  # inner edges only clutter a small screen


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
    changing its mind, and sliding a box across the field would show a drive that never happened. ``face`` is how the box is turned,
    in radians. It only counts up to quarter turns, so the shortest way from one answer to the next is never more than 45 degrees."""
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
        h = np.interp(np.arange(a, b), np.flatnonzero(ok) + a, np.unwrap(face[a:b][ok], period=np.pi / 2))
        trust = np.where(ok, 0.1 + np.clip(sure[a:b], 0, 1), 0.02)
        for _ in range(4):  # a lone wrong answer loses its say
            soft = ease(h, trust, 4.0)
            trust = np.where(ok, 0.1 + np.clip(sure[a:b], 0, 1), 0.02) / (1 + (np.degrees(h - soft) / 20) ** 2)
        face[a:b] = soft
    ok = ~np.isnan(face)
    face[ok] = np.unwrap(face[ok], period=np.pi / 2)  # from one part to the next as well
    edges = np.flatnonzero(np.diff(np.r_[1, seen.astype(int), 1]))
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if b < len(times) and a > 0 and times[b] - times[a] < blink:
            seen[a:b] = True
    return track, seen, face


class Match:
    """Paths, box angles, shots and points of a replay folder, smoothed for drawing."""

    def __init__(self, folder):
        from web.field.calibration import CameraCalibration

        from . import credit

        folder = Path(folder)
        meta, paths = json.loads((folder / "meta.json").read_text()), json.loads((folder / "whole_match.json").read_text())
        s = meta["summary"]
        self.key, self.fps = paths["summary"]["match_key"], paths["summary"]["source_fps"]
        self.roster = paths["summary"]["whole_match"]["roster"]
        self.teams = [t for c in ("blue", "red") for t, v in self.roster.items() if v == c]
        self.summary = s
        self.cams = {n: CameraCalibration.from_json(c["calibration"]) for n, c in (paths.get("cameras") or {}).items()}
        self.mirrored = [n for n, r in (s.get("camera_orientation") or {}).items() if r.get("status") == "mirrored"]
        self.times = np.array([f["frame_num"] for f in paths["frames"]]) / self.fps
        n, self.track = len(self.times), {t: np.full((len(self.times), 2), np.nan) for t in self.teams}
        self.seen = {t: np.zeros(n, bool) for t in self.teams}
        for i, f in enumerate(paths["frames"]):
            for r in f["robots"]:
                if (t := str(r["team_number"])) in self.track:
                    self.track[t][i], self.seen[t][i] = r["field_pos"][:2], r["state"] == "visible"
        turned = paths.get("boxes") or paths.get("headings") or {}  # older replays claimed to know the front: only the box is used
        self.face = {t: np.radians(np.array([np.nan if v is None else v for v in turned[t]["deg"]], float)) if t in turned else np.full(n, np.nan) for t in self.teams}
        self.sure = {t: np.array(turned[t]["sure"]) if t in turned else np.zeros(n) for t in self.teams}
        for t in self.teams:
            self.track[t], self.seen[t], self.face[t] = flowing(self.times, self.track[t], self.seen[t], self.face[t], self.sure[t])
        with gzip.open(folder / "floor_fuel.json.gz", "rt") as f:
            fuel = json.load(f)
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
        self.impossible = {t: round(n["hub"] + n["elsewhere"]) for t, n in (fuel.get("impossible") or {}).items()}
        totals = fuel["point_attribution"].get("alliance_totals") or {}
        self.loose = {side: [round(t.get("uncredited") or 0), round(t.get("non_fuel_ignored") or 0)] for side, t in totals.items()}
        self.scores = [(f.get("scores") or {}) for f in meta["frames"]][:n]
        self.seconds = s.get("processing_sec") or (s.get("timings") or {}).get("total")


def ints(a, scale):
    return [None if not np.isfinite(v) else int(round(float(v) * scale)) for v in a]


def lens(cal):
    """What the page needs to draw through a camera, from a stored calibration."""
    d = np.zeros(5)
    raw = np.ravel(cal["D"])[:5]
    d[:len(raw)] = raw
    return {"crop": list(cal["crop_region"]), "K": np.round(cal["K"], 4).tolist(), "D": np.round(d, 6).tolist(),
            "R": np.round(cv2.Rodrigues(np.ravel(cal["rvec"]).astype(float))[0], 7).tolist(), "t": np.round(np.ravel(cal["tvec"]), 5).tolist()}


def geometry(scene):
    """One 2026 match for the layered replay page."""
    cams = {name: lens({"crop_region": c.crop_region, "K": c.K, "D": c.D, "rvec": c.rvec, "tvec": c.tvec}) for name, c in scene.cams.items()}
    teams = [{"team": t, "side": scene.roster[t], "x": ints(scene.track[t][:, 0], 1000), "y": ints(scene.track[t][:, 1], 1000),
              "h": ints(np.degrees(scene.face[t]), 10), "sure": ints(scene.sure[t], 100), "seen": scene.seen[t].astype(int).tolist(),
              "hub": ints(scene.rate[t, "hub"], 10), "other": ints(scene.rate[t, "other"], 10)} for t in scene.teams]
    index = {t: i for i, t in enumerate(scene.teams)}
    scores, last = [], None
    for t, s in zip(scene.times, scene.scores, strict=False):
        now = (int(s.get("blue", 0)), int(s.get("red", 0)))
        if now != last:
            scores.append([round(float(t), 2), *now])
            last = now
    return {"season": 2026, "times": np.round(scene.times, 3).tolist(), "cams": cams, "teams": teams,
            "balls": [[round(float(t), 3), index[k], int(kind == "hub")] for t, k, kind in scene.balls],
            "gains": [[round(t, 2), {index[k]: round(v, 3) for k, v in g.items() if k in index}] for t, g in scene.gains],
            "scores": scores, "seconds": scene.seconds, "mirrored": scene.mirrored, "loose": scene.loose,
            "impossible": [[index[t], n] for t, n in scene.impossible.items() if n and t in index]}


def captions(words, most=12, pause=1.2):
    """[start, end, text] of a few words at a time: whole sentences, long ones in even parts."""
    from .calls import tidy

    out, line = [], []
    for k, (a, b, word) in enumerate(words):
        line.append((a, b, word))
        if k + 1 == len(words) or word.endswith((".", "!", "?")) or words[k + 1][0] - b > pause:
            size = -(-len(line) // -(-len(line) // most))
            out += [line[n:n + size] for n in range(0, len(line), size)]
            line = []
    return [[round(q[0][0], 2), round(q[-1][1], 2), tidy(" ".join(w for *_, w in q))] for q in out]


def said(heard, teams):
    """The announcer's part of the page: captions, and the calls about robots with what the cameras saw."""
    index = {t: i for i, t in enumerate(teams)}
    return {"said": captions(heard["words"]),
            "calls": [[c["t0"], c["t1"], index.get(c["team"], -1), c["type"], c["quote"], c["verdict"], c["at"], c["until"], c["why"], c.get("light")] for c in heard["calls"]]}


def shone(told, teams):
    """The station lights' part of the page: what went wrong, and whose light could be seen at all."""
    index = {t: i for i, t in enumerate(teams)}
    return {"lights": [[index[e["team"]], e["t0"], e["t1"], e["kind"], e["verdict"], e["why"], int(e["lasted"])] for e in told["events"]],
            "lit": sorted(index[s["team"]] for s in told["stations"].values())}


def called(doc, teams):
    """The foul calls for the page, and what to show in the picture about them.

    fouls: [when, seconds left, side that fouled, points, taken back at, cause or None, [when, officials] of the signal before it or None]
    steps: [from, to, state, side, offender, other robot, text, since, time of its points or None], see ``fouls.steps``. -1: no such robot"""
    index = {t: i for i, t in enumerate(teams)}

    def act(c):
        return c and [index.get(c["robot"], -1), index.get(c["other"], -1), c["rule"], c["from"], c["to"], c["why"], c.get("light")]

    return {"fouls": [[c["t"], c["left"], c["alliance"], c["points"], c["withdrawn"], act(c["cause"]), (q := c.get("signal")) and [q["from"], len(q["boxes"])]] for c in doc["calls"]],
            "steps": [[s["from"], s["to"], s["state"], s["side"], *(index.get(r, -1) for r in (*s["robots"], None, None)[:2]), s["text"], s["since"], s["call"]]
                      for s in doc.get("steps") or []],
            "foul_points": {"live": doc["live"], "official": doc["official"] and {s: v["points"] for s, v in doc["official"].items()}}}


def away(doc, teams):
    """The teams whose robot did not play, with the reason."""
    index = {t: i for i, t in enumerate(teams)}
    return {"away": [[index[r["team"]], r["verdict"], r["why"]] for r in doc["absent"]]}


def extras(folder, teams):
    """What the steps beside the engine found, as far as this replay has it."""
    parts = {}
    for name, tell in (("calls.json", said), ("lights.json", shone), ("attendance.json", away), ("fouls.json", called)):
        if (file := Path(folder) / name).is_file():
            parts.update(tell(json.loads(file.read_text()), teams))
    return parts


def page(season, title, other=None):
    """index.html for matches of one season. ``other`` is (address, words) of a link in the header."""
    html = (Path(__file__).resolve().parents[2] / "static/layers.html").read_text()
    swaps = {"<title>Match replay layers</title>": f"<title>{escape(title)}</title>", "<h1>Match replay layers</h1>": f"<h1>{escape(title)}</h1>", "{{layers}}": ABOUT[season]}
    if other:
        swaps['<a id="other" hidden></a>'] = f'<a id="other" href="{escape(other[0])}">{escape(other[1])}</a>'
    for old, new in swaps.items():
        if html.count(old) != 1:
            raise ValueError(f"layers.html no longer has {old!r} once")
        html = html.replace(old, new)
    return html


def serve(folder, name, title, fps, seconds):
    """One of the files the page asks for, for the replay in ``folder``: a document or a path. None for anything else."""
    folder = Path(folder)
    if name == "matches.json":
        return [{"slug": "match", "title": title, "season": 2026}]
    if name == "match.json":
        match = Match(folder)
        return {"slug": "match", "title": title, "key": match.key, "fps": fps, "parts": [{"file": "video.mp4", "start": 0, "length": seconds, "stream": True}],
                **geometry(match), **extras(folder, match.teams)}
    if name in ("field.json", "field.jpg"):
        drawn = plan(json.loads((folder / "whole_match.json").read_text())["summary"]["match_key"].split("_")[0], folder)
        return drawn if name == "field.json" else folder / "field.jpg"
    return None


def flat_map(layout, out, margin=0.75, wide=1500, name="field.jpg"):
    """AdvantageScope's flat field drawing cut a little outside the walls. Returns the metres it covers.

    The balls laid out for the start are painted over: they are gone within seconds and hide robots."""
    from web.field import field2d

    stem = field2d._stem_for_layout(layout)
    if stem is None:
        return None
    meta, image = json.loads((field2d.FIELD2D_DIR / f"{stem}.json").read_text()), cv2.imread(str(field2d.FIELD2D_DIR / f"{stem}.jpg"))
    (x0, y0), (x1, y1) = meta["field_top_left_px"], meta["field_bottom_right_px"]
    sx, sy = (x1 - x0) / meta["field_length_m"], (y1 - y0) / meta["field_width_m"]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    balls = cv2.inRange(hsv, *(((78, 90, 60), (95, 255, 255)) if stem.startswith("2025") else ((15, 90, 60), (35, 255, 255))))
    balls = cv2.dilate(cv2.morphologyEx(balls, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), np.ones((5, 5), np.uint8))
    count, _, boxes, _ = cv2.connectedComponentsWithStats(balls)
    for x, y, w, h, area in boxes[1:count]:
        if area < 600 or x < x0 or x + w > x1 or y < y0 or y + h > y1:
            continue
        x, y, w, h = x - 12, y - 12, w + 24, h + 24  # with their shadow
        share = np.linspace(0, 1, w)[None, :, None]  # from the open carpet on both sides
        image[y:y + h, x:x + w] = (1 - share) * image[y:y + h, x - 9:x - 3].mean(1, keepdims=True) + share * image[y:y + h, x + w + 3:x + w + 9].mean(1, keepdims=True)
        for c in range(x, x + w):  # a line on the carpet that ran under the balls
            if image[y - 3, c].min() > 170:
                image[y:y + h, c] = image[y - 3, c]
    a, b, c, d = (int(round(v)) for v in (x0 - margin * sx, y0 - margin * sy, x1 + margin * sx, y1 + margin * sy))
    b, d = max(0, b), min(image.shape[0], d)
    part = image[b:d, a:c]
    half = out / f".{uuid.uuid4().hex}.jpg"  # the page asks for the drawing and its size at once, so nobody may see it half written
    try:
        cv2.imwrite(str(half), cv2.resize(part, (wide, round(wide * part.shape[0] / part.shape[1])), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
        half.replace(out / name)
    finally:
        half.unlink(missing_ok=True)
    return [round(v, 4) for v in ((a - x0) / sx, (y1 - d) / sy, (c - x0) / sx, (y1 - b) / sy)]


def plan(event, out):
    """field.json of a season: its CAD edges and the drawing from above, which is written beside it."""
    from web.field.field_model import FieldModel
    from web.field.season import layout_for_event, wireframe_for

    fm = FieldModel.load(layout_for_event(event))
    edges = {name: [np.round(np.ravel(e), 3).tolist() for e in rows if np.linalg.norm(np.subtract(e[3:], e[:3])) >= SHORTEST.get(name, 0.2)]
             for name, rows in (wireframe_for(fm) or {}).items()}
    return {"length": fm.length_m, "width": fm.width_m, "map": flat_map(fm.season, out), "edges": edges}
