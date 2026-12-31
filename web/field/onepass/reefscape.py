"""One pass over a 2025 match: robots, every coral and algae with its scorer, from a single decode of the recording.

The engine follows the robots and sees the pieces. Beside it, on the same pictures, the reef watcher looks at every branch and the
board reader follows the counters and the score.
"""

import numpy as np

from web.device import best_device
from web.field import algae_geometry as G
from web.field.field_model import FieldModel

from . import algae, ball_counter, climbs, coral, engine, ground, hang_net, pieces, reef_counters, reef_watch, score_steps, trough

IN_REEF = 1.0  # metres from a reef's middle within which no robot's middle can be: the base alone reaches 0.83
SAME = 28  # grey levels a graphic may flicker and still show the same number


class Board:
    """Algae, coral and score of both alliances, once per analysed picture. A graphic that did not change is not read again."""

    def __init__(self, boxes):
        self.boxes, self.last = boxes, {}
        self.rows = {name: [] for name in boxes}

    def feed(self, image):
        for name, (x, y, w, h) in self.boxes.items():
            crop, before = image[y:y + h, x:x + w], self.last.get(name)
            if before is None or int(np.abs(crop.astype(np.int16) - before[0]).max()) > SAME:
                read = ball_counter.read if name[1] == "score" else reef_counters.read
                before = self.last[name] = (crop.astype(np.int16), read(crop))
            self.rows[name].append(before[1])

    def steps(self, times, end):
        """{side: score_steps.explain rows with their second}. ``end`` is the video second of the clock's zero."""
        out = {}
        for side in ("red", "blue"):
            if (side, "algae") in self.rows and (side, "score") in self.rows:
                over = int(np.searchsorted(times, end + coral.AUTO_ENDS))
                found = score_steps.explain(reef_counters.settle(self.rows[side, "algae"]), score_steps.steady(self.rows[side, "score"]), over)
                out[side] = [{**q, "second": float(times[q["tick"]])} for q in found]
        return out


def board_boxes(pictures):
    """{(side, "algae" | "coral" | "score"): box} from some pictures of the recording, as far as they can be found."""
    from web.scoreboard import detect_regions

    out = {(side, n): b for side, pair in (reef_counters.locate(pictures) or {}).items() for n, b in zip(("algae", "coral"), pair, strict=True)}
    seen = [b for p in pictures if (b := detect_regions(p))]
    if len(seen) >= 3:
        for side in ("red", "blue"):
            out[side, "score"] = tuple(int(v) for v in np.median([b[f"{side}_center"] for b in seen], axis=0))
    return out


class CageWatch:
    """Finds the cages in the climb panel. ``net`` is the tilted-box network, loaded once per process."""

    def __init__(self, cam, net, start):
        self.cam, self.net, self.start, self.times, self.crops = cam, net, start, [], []

    def feed(self, t, image):
        if self.cam is not None and t >= self.start:
            x, y, w, h = self.cam.crop_region
            self.times.append(t)
            self.crops.append(image[y:y + h, x:x + w].copy())

    def cages(self, field, batch=32):
        if self.cam is None:
            return None
        out, self.found = climbs.Cages(self.cam, field), []
        for i in range(0, len(self.crops), batch):
            for t, r in zip(self.times[i:i + batch], self.net.predict(self.crops[i:i + batch], imgsz=800, conf=0.25, device=best_device(), verbose=False), strict=True):
                b = r.obb
                self.found.append([("red" if int(k) == 0 else "blue", c, float(p)) for k, c, p in zip(b.cls.cpu(), b.xyxyxyxy.cpu().numpy(), b.conf.cpu(), strict=True)])
                out.feed(t, self.found[-1])
        return out


def barge(seen, watch, net, fps):
    """What the climb camera saw, tick by tick: [{"t", "robots": [(box, colour, off the floor?)], "reads": [(box, team, p)], "cages": [...]}]."""
    if watch.cam is None or not watch.crops:
        return []
    ticks, crops = [], []
    for t, image, cages in zip(watch.times, watch.crops, watch.found, strict=True):
        f = round(t * fps)
        robots = [r for r in seen["robots"].get(f, ()) if r["view"] == "climb" and r["conf"] >= 0.35]
        reads = [(box, team, p) for box, team, p, side in seen["numbers"].get(f, ()) if p > 0.8 and seen["roster"].get(team) == side]
        ticks.append({"t": t, "robots": [[tuple(r["box"]), r["color"], 0.0] for r in robots], "reads": reads, "cages": cages})
        crops += [hang_net.crop(image, r["box"]) for r in robots]
    scores = iter(hang_net.look(net, np.stack(crops))) if crops else iter(())
    for tick in ticks:
        for r in tick["robots"]:
            r[2] = float(next(scores))
    return ticks


def outside(seen, field):
    """Without the "robots" that stand in a reef: a reef full of corals looks like one to the detector, and a robot nobody sees would be put there."""
    middles = list(G.reef_centers(field).values())
    for f, rows in seen["robots"].items():
        seen["robots"][f] = [r for r in rows if min(float(np.hypot(r["pos"][0] - m[0], r["pos"][1] - m[1])) for m in middles) > IN_REEF]
    return seen


def spans(match, cams, end):
    """(until, since) for observe_fast: the wide reef panels make room for three others twenty seconds before the end."""
    fps = match["fps"]
    return ({n: match["corners_until"] for n in cams if n.startswith("corner_")}, {n: round((end - 18.5) * fps) for n in cams if n.startswith(("end_", "climb"))})


def finish(match, cams, end, models, cage_net, official, *, layout, hang=None, ahead=26.0):
    """Only the end of a match: robots, cages and climbs. For studying climbs over many matches."""
    fps, field = match["fps"], FieldModel.load(layout)
    until, since = spans(match, cams, end)
    short = {**match, "ranges": [[max(match["ranges"][0][0], round((end - ahead) * fps)), match["ranges"][-1][1]]]}
    cages = CageWatch(cams.get("climb"), cage_net, end - 18.5)
    seen, _ = engine.observe_fast(short, cams, models, until=until, since=since, tap=lambda _, f, image: cages.feed(f / fps, image))
    trace, packed = engine.assemble(outside(seen, field), cams)
    result = engine.solve(short, trace, packed, seen["panels"], seen["roster"])
    found = cages.cages(field)
    view = barge(seen, cages, hang, fps) if found is not None else []
    return result, found, view, climbs.verdicts(view, found, algae.Robots(result, fps), official, end) if found is not None else []


def watch(match, cams, end, panels, boxes, models, net, *, layout, cage_net=None, hang=None, official=None):
    """Everything the match shows: {"robots": engine result, "corals": {side: [...]}, "algae": [...], "ground": {kind: [...]},
    "loose": tracks of algae}."""
    fps, field = match["fps"], FieldModel.load(layout)
    reef, board, times = reef_watch.ReefWatch(panels, net), Board(boxes), []

    def tap(_, frame, image):
        times.append(frame / fps)
        board.feed(image)
        reef.feed(frame / fps, image)
        cages.feed(frame / fps, image)

    cages = CageWatch(cams.get("climb") if cage_net is not None else None, cage_net, end - 18.5)
    until, since = spans(match, cams, end)
    seen, clock = engine.observe_fast(match, cams, models, until=until, since=since, tap=tap)
    with clock("solve robots"):
        trace, packed = engine.assemble(outside(seen, field), cams)
        result = engine.solve(match, trace, packed, seen["panels"], seen["roster"])
    with clock("corals"):
        found = reef.corals()
        for c in (c for side in found.values() for c in side):  # from here on in seconds of the match clock
            c["t"], c["window"] = round(c["t"] - end, 2), tuple(w - end for w in c["window"])
        corals = coral.credit(found, result, fps, coral.lineups_of(match), end, field)
    frames, eyes = sorted(f["frame_num"] for f in result["frames"]), {name: pieces.Eye(cam) for name, cam in cams.items()}
    robots = algae.Robots(result, fps)
    with clock("algae"):
        loose = [{**tr, "eye": eyes[tr["view"]].at, "xyz": eyes[tr["view"]].balls(tr["boxes"])} for tr in ground.tracks(seen["pieces"], cams, frames, fps, "algae")]
        steps = board.steps(np.array(times), end)
        balls = algae.scored(steps, loose, robots, field)
        low = trough.scored(steps, corals, robots, field, end)
    with clock("ground"):
        middles = G.reef_centers(field)
        lying = {"algae": ground.resting(loose, eyes, middles, "algae"),
                 "coral": ground.resting(ground.tracks(seen["pieces"], cams, frames, fps, "coral"), eyes, middles, "coral")}
        for rests in lying.values():
            ground.taken(rests, robots, end)
    with clock("climbs"):
        hung = cages.cages(field)
        ends = climbs.verdicts(barge(seen, cages, hang, fps), hung, robots, official or {}, end) if hung is not None else []
    return {"climbs": ends, "robots": result, "corals": corals, "trough": low, "steps": steps, "algae": balls, "ground": lying, "loose": loose, "pieces": seen["pieces"], "clock": clock}
