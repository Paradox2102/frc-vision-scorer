"""When did each coral go on? One moment per branch that explains the whole match: empty before it, coral after it."""

import numpy as np

LIMIT = 3.0  # one picture can only say so much: an arm in front must not outvote ten seconds of clear view
LEAD = 0.15  # seconds the network calls a coral while the robot still lowers it (36 real corals timed by two people)
EXACT = 3.0  # a gap in the view longer than this leaves the moment open: say so, never guess
START = 8.0  # evidence a coral needs before it is believed
LEVELS = ("L2", "L3", "L4")
BRANCHES = "ABCDEFGHIJKL"


def fill(logit, rate=10.0):
    """(first tick with coral or None, confidence) for one branch. ``logit`` [ticks], NaN where nobody saw it.

    Neighbouring pictures repeat each other, so their evidence counts per half second, not per picture."""
    x = np.clip(np.nan_to_num(logit), -LIMIT, LIMIT) / max(1.0, rate / 2)
    after = np.cumsum(x[::-1])[::-1]  # believing in coral from here on
    before = np.r_[0, np.cumsum(x)[:-1]]
    score = after - before
    t = int(np.flatnonzero(score >= score.max() - 1e-6)[-1])  # unseen moments all fit equally well: take the first that was seen
    never = -x.sum()
    if score[t] - never < START / 2.5 or x[t:].sum() <= 0:
        return None, float(max(0.0, never - score[t]))
    return t, float(score[t] - never)


def scored(logits, times, rate=10.0):
    """[{t, level, branch, confidence, window, exact}] in order of time, from [ticks, 36] coral logits of one reef.

    ``window`` is (last time the place was clearly empty, first time the coral was clearly there). A place nobody saw empty was
    empty when the match began. ``exact`` is False when no camera showed the place around the moment: the coral then went on
    somewhere inside the window, and ``t`` is only when it was first seen."""
    out = []
    for i in range(36):
        t, sure = fill(logits[:, i], rate)
        if t is None:
            continue
        x = logits[:, i]
        clear = np.flatnonzero(x[:t] < -1.5)
        there = np.flatnonzero(x[t:] > 1.5)
        window = (float(times[clear[-1]] if len(clear) else times[0]), float(times[t + there[0]] if len(there) else times[-1]))
        seen = np.flatnonzero(np.isfinite(x))
        dark = float(times[t] - times[seen[seen < t][-1]]) if (seen < t).any() else float(times[t] - times[0])
        out.append({"t": round(float(times[t]) + LEAD, 2), "level": LEVELS[i // 12], "branch": BRANCHES[i % 12], "confidence": round(sure, 1),
                    "window": window, "exact": dark <= EXACT})
    return sorted(out, key=lambda e: e["t"])
