"""Watch both 2025 reefs through a whole match: solve the reef panels, cut them straight, and time every coral.

The broadcast shows two wide reef panels, two narrow ones for the last twenty seconds, and sometimes neither, when the
director fills the screen with another camera. A panel only counts while it looks like the panel that was solved.
"""

import numpy as np
import cv2

from . import barge_cams, lens_check, reef_net, reef_times
from .reef_view import ReefView

TOPS = (645, 733)  # where the lower panels start: most events, and the 2025 championship
ENDGAME = 20.0
SAME = 0.55  # how alike a panel must be to the solved one


def small(picture):
    """A tiny grey copy for comparing layouts. Robots change parts of it, another camera changes all of it."""
    g = cv2.resize(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), (48, 27), interpolation=cv2.INTER_AREA).astype(np.float32)
    g -= cv2.GaussianBlur(g, (0, 0), 6)
    return (g - g.mean()) / (g.std() + 1e-6)


def alike(a, b):
    return float((a * b).mean())


def steady(pictures):
    """The largest group of pictures that show the same thing."""
    s = np.stack([small(p).ravel() for p in pictures])
    near = (s @ s.T / s.shape[1]) > 0.4
    best = near[int(near.sum(1).argmax())]
    return [p for p, k in zip(pictures, best, strict=True) if k]


class Panel:
    def __init__(self, view, crop, start, stop, look):
        self.view, self.crop, self.start, self.stop, self.look = view, crop, start, stop, look

    def cut(self, image):
        x, y, w, h = self.crop
        panel = image[y:y + h, x:x + w]
        return self.view.cut(panel) if self.look is None or alike(small(panel), self.look) > SAME else None


def top_edge(pictures):
    """Which of TOPS the lower panels start at: a seam across the whole picture that stays while everything else moves."""
    still = lens_check.median(pictures).astype(np.float32).mean(2)
    step = np.median(np.abs(still[1:] - still[:-1]), axis=1)
    return max(TOPS, key=lambda y: step[y - 4:y + 4].max())


def panels(video, end, layout, fm, begin=None, known=None):
    """([Panel], notes): the reef panels of a recording whose match clock reaches 0:00 at ``end`` seconds. ``known`` holds cameras
    solved in another match of the event, {("wide" or "narrow", "left" or "right"): (top, calibration, look, reef)}."""
    change, begin = end - ENDGAME, end - 153 if begin is None else begin
    out, notes, known = [], {}, known or {}
    whole = lens_check.moments(video, {"all": (0, 0, 955, 1080)}, (begin + 3, change - 6), count=7)
    first = top_edge([p["all"] for _, p in whole])
    for name, wide, (a, b), (start, stop) in (("wide", (955, 965), (begin + 3, change - 6), (begin - 2, change + 3)),
                                              ("narrow", (568, 1352), (change + 5, end - 0.5), (change - 3, end + 4))):
        best = []
        for top in sorted(TOPS, key=lambda y: y != first):
            crops = {"left": (0, top, wide[0], 1080 - top), "right": (wide[1], top, 1920 - wide[1], 1080 - top)}
            seen, solved = lens_check.moments(video, crops, (a, b), count=11), []
            for side, crop in crops.items():
                same = steady([p[side] for _, p in seen])
                picture = lens_check.median(same)
                past = known.get((name, side))
                past = past if past and past[0] == top else None
                cal, note = barge_cams.solve(picture, fm, past[1] if past else None)
                if cal is None and past and past[2] is not None and alike(small(picture), past[2]) > SAME:  # same scene, tags covered
                    cal, note = past[1], {**note, "reef": past[3], "reason": "same camera in another match"}
                if cal is not None or f"{name} {side}" not in notes:
                    notes[f"{name} {side}"] = {**note, "top": top, "steady": f"{len(same)}/{len(seen)}"}
                if cal is not None:
                    notes[f"{name} {side}"].update(camera=cal, look=small(picture))
                    solved.append(Panel(ReefView(cal, note["reef"], layout, "barge"), crop, start, stop, small(picture)))
            best = max(best, solved, key=len)
            if best:  # the other height would show a strip of the main view
                break
        out += best
    return out, notes


class ReefWatch:
    """Feed it pictures in order, then ask for the corals."""

    def __init__(self, panels, net, main=None, batch=96):
        self.panels, self.net, self.batch, self.times = list(panels) + list(main or ()), net, batch, []
        self.wait, self.rows, self.out = [[] for _ in self.panels], [[] for _ in self.panels], [[] for _ in self.panels]

    def feed(self, t, image):
        i = len(self.times)
        self.times.append(t)
        for n, p in enumerate(self.panels):
            if p.start <= t <= p.stop and (cut := p.cut(image)) is not None:
                self.wait[n].append(cut)
                self.rows[n].append(i)
                if len(self.wait[n]) >= self.batch:
                    self._look(n)

    def _look(self, n):
        if self.wait[n]:
            v = self.panels[n].view
            self.out[n].append(reef_net.look(self.net, self.wait[n], v.spots, v.facing, v.kind))
            self.wait[n] = []

    def logits(self):
        """{side: [ticks, 36]}, NaN where no camera could see the place."""
        out = {}
        for side in ("red", "blue"):
            top, low = np.zeros((len(self.times), 36)), np.zeros((len(self.times), 36))
            for n, p in enumerate(self.panels):
                self._look(n)
                if p.view.side != side or not self.out[n]:
                    continue
                a, b = (np.concatenate(v) for v in zip(*self.out[n], strict=True))
                w = np.exp(np.clip(b, -12, 12)) * p.view.inside
                np.add.at(top, self.rows[n], a * w)
                np.add.at(low, self.rows[n], w)
            out[side] = np.where(low > 0, top / np.maximum(low, 1e-9), np.nan)
        return out

    def corals(self, rate=10.0):
        """{side: events} as reef_times.scored gives them."""
        return {side: reef_times.scored(x, np.array(self.times), rate) for side, x in self.logits().items()}
