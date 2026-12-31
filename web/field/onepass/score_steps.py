"""What each step of a 2025 scoreboard stands for: a coral on some level, an algae in the net or the processor, or neither.

The counter and the score change in the same picture, so the size of the step names the piece. How far to trust it depends on who counts:

- The processor has a sensor. Its steps are facts.
- Corals are entered by a scorekeeper. Against the reef cameras (570 corals, 18 matches) the entry comes 0.9 s late in the middle, 3 to
  20 s late for one in four, and names another level for one in 20. It may hint that something was missed. It never sets the time, the
  branch or the robot of a coral, and never adds or removes one.
- Nothing suggests a sensor on the net, so net algae count as entered by hand too.

Steps that two different pairs of pieces explain equally well are returned with every reading.
"""

from collections import Counter
from itertools import combinations_with_replacement

import numpy as np

TELEOP = {"L1": 2, "L2": 3, "L3": 4, "L4": 5}
AUTO = {"L1": 3, "L2": 4, "L3": 6, "L4": 7, "leave": 3}  # leaving the line counts as much as a coral in the trough
ALGAE = {"net": 4, "processor": 6}
SENSOR = {"processor"}
LATE = (-0.5, 12.0)  # seconds an entry made by hand trails the real moment: 1 in 20 is outside


def steady(reads, hold=3):
    """[ticks] the score with single misread pictures removed, held through gaps. A new value must stay for ``hold`` reads."""
    known = [(i, v) for i, v in enumerate(reads) if v is not None]
    out, now = np.zeros(len(reads), int), 0
    for n, (i, v) in enumerate(known):
        if v != now:
            later = [w for _, w in known[n + 1:n + hold]]
            if v < now and any(w >= now for w in later):
                continue
            if v > now and any(w < v for w in later):
                continue
            out[i:], now = v, v
    return out


def readings(step, algae, auto, most=3):
    """Every way to make ``step`` points from exactly ``algae`` algae and as few corals as possible: [(names...)]."""
    corals = AUTO if auto else TELEOP
    for pieces in range(most + 1):
        found = [tuple(a) + tuple(c) for a in combinations_with_replacement(ALGAE, algae) for c in combinations_with_replacement(corals, pieces)
                 if sum(ALGAE[x] for x in a) + sum(corals[x] for x in c) == step]
        if found:
            return found
    return []


def explain(algae, score, auto_end, near=2):
    """[{tick, points, algae, readings, sensor}] for one alliance from settled counts per tick. ``auto_end`` is the tick when auto is over.

    An algae belongs to the score step in the same picture, or to one at most ``near`` ticks away that nothing else claims."""
    more, step = np.diff(algae, prepend=algae[:1]), np.diff(score, prepend=score[:1])
    owner = Counter()
    for i in np.flatnonzero(more > 0):
        spots = sorted((j for j in range(max(0, i - near), min(len(step), i + near + 1)) if step[j] > 0), key=lambda j: abs(j - i))
        owner[spots[0] if spots else int(i)] += int(more[i])
    out = []
    for i in sorted(set(np.flatnonzero(step).tolist()) | set(owner)):
        ways = readings(int(step[i]), owner[i], i <= auto_end)
        out.append({"tick": int(i), "points": int(step[i]), "algae": owner[i], "readings": ways, "sensor": bool(ways) and all(SENSOR & set(w) for w in ways)})
    return out
