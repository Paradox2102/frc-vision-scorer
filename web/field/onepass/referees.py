"""What the officials signal: a foul, or the count of a pin.

``Watch`` follows the officials in the main picture during the engine's pass. They wear vertical stripes, the head referee yellow.

``referee_net`` says for every picture of an official how sure it is that an arm is up. Here the seconds around it give it a meaning. An arm
that goes up and comes down again and again, about once a second, is a count. One that goes up and stays for a moment is a foul
signal, which comes some two seconds before the points show on the scoreboard.
"""

from pathlib import Path
from queue import Queue
from threading import Thread

import cv2
import numpy as np

PEOPLE = Path(__file__).resolve().parents[3] / "models/onepass/people.pt"  # YOLOv8 nano as its authors published it (AGPL 3.0). Finds people, knows no referees
LOOK = 3  # of the ten pictures a second every third is looked at
FIND = 3  # and people are searched in every third of those. In between they are where a straight line puts them
SMALL = 45  # pixels. Smaller people are spectators, and their arms cannot be seen
WORN = 0.4  # share of the last LATELY searches in which somebody has to look like an official
LATELY = 7
ALONE = 1.3  # people in yellow at a time. There is one head referee, so with more it is the colour of the volunteers
SURE, FAINT = 0.2, 0.08  # of the finder, to start following somebody and to go on
GONE = 4  # searches in a row without somebody end their row of pictures. Until then they are looked at where they stood: the finder
          # loses people just when an arm goes up
UP = 3.0  # from here an arm is up. Chosen on events the fit had not seen (docs/one-pass-referees.md)
WEAK = 2.5  # enough when points appear on the scoreboard right after it
SWING = 0.5  # a swing of a count may be weaker, as several have to follow each other
DIP = 2.0  # how far it has to fall between two swings
APART = (0.6, 2.1)  # seconds between two swings
SWINGS = 3  # that make a count
TOGETHER = 4.0  # seconds within which two signals are one


def swings(up):
    """Pictures at the top of each swing: the highest between two clear dips."""
    tops = []
    for i in range(len(up)):
        if up[i] < SWING or (i and up[i] < up[i - 1]) or (i + 1 < len(up) and up[i] <= up[i + 1]):
            continue
        if tops and up[tops[-1]:i + 1].min() > min(up[i], up[tops[-1]]) - DIP:
            if up[i] > up[tops[-1]]:  # still the same swing
                tops[-1] = i
        else:
            tops.append(i)
    return tops


def read(times, up, limit=UP):
    """[{kind, from, to, strength, swings}] of one official, from the time and the answer of ``referee_net`` for each picture, three a second."""
    times, up = np.asarray(times, float), np.asarray(up, float)
    out, used, tops = [], np.zeros(len(up), bool), swings(up)
    a = 0
    while a < len(tops):
        b = a
        while b + 1 < len(tops) and APART[0] <= times[tops[b + 1]] - times[tops[b]] <= APART[1]:
            b += 1
        row = tops[a:b + 1]
        if len(row) >= SWINGS and np.mean(up[row]) > limit:
            out.append({"kind": "count", "from": float(times[row[0]]), "to": float(times[row[-1]]), "strength": float(np.mean(up[row])), "swings": len(row)})
            used[max(0, row[0] - 2):row[-1] + 3] = True
        a = b + 1
    second = np.convolve(np.pad(up, 1, "edge"), np.ones(3) / 3, "valid") if len(up) else up
    second = np.where(used, -np.inf, second)
    while len(second) and second.max() > limit:
        i = int(second.argmax())
        near = np.abs(times - times[i]) < TOGETHER
        held = near & (second > limit)
        out.append({"kind": "signal", "from": float(times[held][0]), "to": float(times[held][-1]), "strength": float(second[i]), "swings": 0})
        second = np.where(near, -np.inf, second)
    return sorted(out, key=lambda e: e["from"])


def striped(shirt):
    """Vertical light and dark lines without colour. Prints on white shirts change as much downwards as across."""
    g = cv2.resize(shirt, (48, 48), interpolation=cv2.INTER_AREA if min(shirt.shape[:2]) > 48 else cv2.INTER_LINEAR)
    g = cv2.GaussianBlur(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 0.8)
    across, down = np.abs(np.diff(g, axis=1)).mean(), np.abs(np.diff(g, axis=0)).mean()
    if across < 9 or across < 1.3 * (down + 1):
        return False
    waves = g - cv2.GaussianBlur(g, (9, 1), 3)
    return bool(np.median([(np.diff(np.sign(r[np.abs(r) >= 4])) != 0).sum() for r in waves]) >= 8)


def yellow(shirt):
    """The colour of the head referee. In a dark hall it is the one that volunteers wear elsewhere, see ALONE."""
    h, s, v = cv2.split(cv2.cvtColor(shirt, cv2.COLOR_BGR2HSV))
    return bool(((h >= 14) & (h <= 33) & (s > 100) & (v > 40)).mean() > 0.3)


def dress(panel, box):
    """"stripes", "yellow" or "" of the person in the box (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    w, h = x1 - x0, y1 - y0
    if h < SMALL or w < 12:
        return ""
    shirt = panel[y0 + int(0.18 * h):y0 + int(0.5 * h), x0 + int(0.22 * w):x0 + int(0.78 * w)]
    if min(shirt.shape[:2]) <= 5:
        return ""
    return "stripes" if striped(shirt) else "yellow" if h >= 110 and yellow(shirt) else ""


class Person:
    """One person through the pictures: where they were found, whether they looked like an official, and their arms."""

    def __init__(self, n, box, dressed):
        self.found, self.dressed, self.missed = [(n, box)], [dressed], 0
        self.frames, self.boxes, self.kinds, self.up = [], [], [], []

    def wears(self):
        """"stripes", "yellow" or "" in the last seconds. Not in the last picture alone: a raised arm makes the box taller and the shirt
        is not where it was. And not since the start: an official who walks up to a spectator can take over their place here."""
        lately = self.dressed[-LATELY:]
        return next((k for k in ("stripes", "yellow") if lately.count(k) >= WORN * len(lately)), "")

    def far(self, box):
        """How far a box is from their last one, in their own sizes. Above 1 it is somebody else."""
        a = self.found[-1][1]
        wide, tall = max(a[2] - a[0], 40), a[3] - a[1]
        return max(abs((box[0] + box[2] - a[0] - a[2]) / 2) / (0.9 * wide), abs(box[1] - a[1]) / (0.5 * tall + 20))


class Watch:
    """Follows the officials in a thread of its own, so that the engine only waits for it when it is far behind."""

    def __init__(self, camera):
        from ultralytics import YOLO

        from web.device import best_device

        from .referee_net import Referees

        self.area, self.device = camera.crop_region, best_device()
        self.finder, self.net = YOLO(PEOPLE), Referees()
        self.people, self.done, self.held, self.cuts, self.golden, self.error = [], [], [], [], [], None
        self.queue = Queue(maxsize=12)
        self.thread = Thread(target=self.work, name="referees", daemon=True)
        self.thread.start()

    def tap(self, index, frame, image):
        if index % LOOK == 0 and self.error is None:
            x, y, w, h = self.area
            self.queue.put((index // LOOK, frame, image[y:y + h, x:x + w].copy()))

    def work(self):
        while (item := self.queue.get()) is not None:
            if self.error is None:
                try:
                    self.see(*item)
                except Exception as e:  # noqa: BLE001 - an extra must never cost a match. ``finish`` tells
                    self.error = e

    def see(self, n, frame, panel):
        self.held.append((n, frame, panel))
        if n % FIND:
            return
        got = self.finder.predict(panel, imgsz=1280, conf=FAINT, classes=[0], device=self.device, verbose=False)[0].boxes
        seen = [(tuple(map(float, b)), float(c)) for b, c in zip(got.xyxy.cpu().numpy(), got.conf.cpu().numpy(), strict=True) if b[3] - b[1] >= SMALL]
        boxes = [b for b, _ in seen]
        pairs = sorted((p.far(b), i, k) for i, p in enumerate(self.people) for k, b in enumerate(boxes) if p.far(b) < 1)
        mine, taken = {}, set()
        for _, i, k in pairs:
            if i not in mine and k not in taken:
                mine[i] = k
                taken.add(k)
        for i, p in enumerate(self.people):
            if i in mine:
                box = boxes[mine[i]]
                p.dressed.append(dress(panel, box))
                if p.wears():
                    self.cut(p, n, box)
                p.found.append((n, box))
                p.missed = 0
            else:
                p.missed += 1
                if p.wears() and p.missed < GONE:
                    self.cut(p, n, p.found[-1][1])
                    p.found.append((n, p.found[-1][1]))
        self.done += [p for p in self.people if p.missed >= GONE and p.frames]
        self.people = [p for p in self.people if p.missed < GONE] + [Person(n, b, dress(panel, b)) for k, (b, sure) in enumerate(seen) if k not in taken and sure >= SURE]
        self.golden.append(sum(not p.missed and p.wears() == "yellow" for p in self.people))
        self.held = [h for h in self.held if h[0] > n - GONE * FIND]
        if len(self.cuts) >= 128:
            self.judge()

    def cut(self, person, n, box):
        """Their pictures since they were last found."""
        from .referee_net import SIZE, window

        (a, old), held = person.found[-1], {h[0]: h for h in self.held}
        for m in range(a + 1 if person.frames and person.frames[-1] == held.get(a, (0, None))[1] else a, n + 1):
            if m not in held:
                continue
            share = (m - a) / (n - a)
            here = tuple(p + share * (q - p) for p, q in zip(old, box, strict=True))
            left, top, side = window(here)
            turn = np.float32([[1, 0, -int(left)], [0, 1, -int(top)]])
            picture = cv2.warpAffine(held[m][2], turn, (int(side), int(side)))
            self.cuts.append((person, cv2.resize(picture, (SIZE, SIZE), interpolation=cv2.INTER_AREA)))
            person.frames.append(held[m][1])
            person.boxes.append(here)
            person.kinds.append(person.wears())

    def judge(self):
        for (person, _), up in zip(self.cuts, self.net.look(np.stack([c for _, c in self.cuts])), strict=True):
            person.up.append(float(up))
        self.cuts = []

    def finish(self, fps, span=None):
        """[{kind, from, to, strength, swings, box}] in seconds of the recording, weak ones too. ``span``: the match's first and last second."""
        self.queue.put(None)
        self.thread.join()
        if self.error is not None:
            raise self.error
        if self.cuts:
            self.judge()
        out, (x, y, *_), self.seconds = [], self.area, 0.0
        golden = [k for k in self.golden if k]
        known = ["stripes"] if golden and np.mean(golden) > ALONE else ["stripes", "yellow"]
        for p in self.done + self.people:
            use = [i for i, k in enumerate(p.kinds) if k in known]
            for i in np.split(use, np.flatnonzero(np.diff([p.frames[k] for k in use]) > fps) + 1) if use else ():  # a row of pictures without a gap
                if len(i) < 4:
                    continue
                times = np.array([p.frames[k] for k in i]) / fps
                self.seconds += float(times[-1] - times[0])
                for e in read(times, [p.up[k] for k in i], limit=WEAK):
                    if span is None or span[0] <= e["from"] <= span[1] + 5:
                        a, b, c, d = p.boxes[i[int(np.abs(times - (e["from"] + e["to"]) / 2).argmin())]]
                        out.append({**e, "box": [round(a + x), round(b + y), round(c + x), round(d + y)]})
        return sorted(out, key=lambda e: e["from"])

    def close(self):
        """Ends the thread when the pass was stopped."""
        if self.thread.is_alive():
            self.error = self.error or RuntimeError("stopped")
            self.queue.put(None)
