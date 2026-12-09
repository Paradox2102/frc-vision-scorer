"""Peak fire rate: the most balls a robot launches inside a short window.

The attribution's ``estimated_fire_rate_bps`` is credited points per shooting
second over whole volleys (aim pauses, misses and shared credit included), so
it reads far below what a shooter can do. The peak rate counts the 60 Hz ball
tracker's launches (``ball_tracking.events[*].t_launch``) in a sliding window:

* per match, ``top_windows`` picks the best non-overlapping windows of one
  robot, best first (a ball is in at most one window);
* per team, ``sustained_peak`` over every match's windows is the rate the team
  reached at least ``PEAK_MIN_HITS`` times in the event (Nick, Dec 6 2026: "the
  max firerate they've hit within a 1 second window, at least 5 times in all
  event matches"), so one fluke window (two robots' streams credited to one)
  cannot set it.

Counted: shots and gate-verified passes credited to one robot (not ambiguous).

The same greedy windows at ``BURST_WINDOW_S`` (0.25 s) measure a robot's
BURST: how many balls it puts in the air at once (a drum shooter dumps a
handful together, a turret feeds them single file). The loader stores them as
``ball_tracking.burst_windows_by_robot`` beside the 1 s windows.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Optional

import numpy as np

PEAK_WINDOW_S = 1.0
BURST_WINDOW_S = 0.25
PEAK_MIN_HITS = 5
PEAK_KEEP = 8            # windows kept per robot per match (>= any sensible min-hits)
_KINDS = ("shooting", "passing")


def top_windows(times: Iterable[float], weights: Optional[Iterable[float]] = None,
                window_s: float = PEAK_WINDOW_S, keep: int = PEAK_KEEP) -> list[int]:
    """Ball counts of the best non-overlapping ``window_s`` windows, best first.

    Greedy: the fullest window [t, t + window_s) starting at a launch is taken,
    its balls are removed, and the search repeats on what is left. A later
    window never reaches into a taken one."""
    ts = np.asarray(list(times), dtype=np.float64)
    if ts.size == 0 or keep <= 0:
        return []
    w = np.ones(ts.size) if weights is None else np.asarray(list(weights), dtype=np.float64)
    order = np.argsort(ts, kind="stable")
    ts, w = ts[order], w[order]
    csum = np.concatenate([[0.0], np.cumsum(w)])
    ends = np.searchsorted(ts, ts + float(window_s), side="left")     # first launch outside each window
    used = np.zeros(ts.size, dtype=bool)
    out: list[int] = []
    while len(out) < keep:
        best, span = 0.0, None
        for i in range(ts.size):
            if used[i]:
                continue
            j = int(ends[i])
            taken = np.flatnonzero(used[i:j])
            if taken.size:
                j = i + int(taken[0])
            c = csum[j] - csum[i]
            if c > best:
                best, span = c, (i, j)
        if span is None:
            break
        used[span[0]:span[1]] = True
        out.append(int(round(best)))
    return out


def peak_windows_by_robot(events: Iterable[dict], window_s: float = PEAK_WINDOW_S,
                          keep: int = PEAK_KEEP) -> dict[str, list[int]]:
    """{robot key: top window ball counts} from a match's airborne ball events."""
    per: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for e in events or ():
        if e.get("kind") not in _KINDS or e.get("ambiguous"):
            continue
        rk, t = e.get("robot"), e.get("t_launch")
        if rk is None or t is None:
            continue
        per[str(rk)].append((float(t), float(e.get("mult") or 1)))
    return {rk: top_windows([t for t, _ in l], [m for _, m in l], window_s, keep)
            for rk, l in per.items()}


def sustained_peak(counts: Iterable[int], min_hits: int = PEAK_MIN_HITS) -> Optional[int]:
    """The ``min_hits``-th largest window count (None with fewer windows)."""
    c = sorted((int(x) for x in counts if x), reverse=True)
    return c[min_hits - 1] if len(c) >= max(1, int(min_hits)) else None
