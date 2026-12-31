"""Corals in the trough at the foot of the 2025 reef (level 1).

No camera counts them yet: they lie in a heap behind the rim. That one was scored comes from the scoreboard, so from a scorekeeper, and is
marked ``hint``. Who did it comes from the paths: the robot of that alliance that stood at the reef shortly before and left no coral on a
branch meanwhile.
"""

import numpy as np

from web.field import algae_geometry as G

AT_REEF = 1.75  # metres from the middle of the reef to a robot working at it
BEFORE = (-7.0, 0.3)  # seconds around the entry in which the robot was there


def scored(steps, corals, robots, field, end):
    """[{t, side, by, maybe, hint}] from score steps ({side: rows with second}) and the credited branch corals ({side: [...]})."""
    middles, out = G.reef_centers(field), []
    for side, rows in steps.items():
        placed = [(c["t"] + end, c.get("by")) for c in corals.get(side, ()) if c.get("exact")]
        used = []
        for q in rows:
            if len(q["readings"]) != 1:  # another pair of pieces explains the step as well
                continue
            for _ in range(q["readings"][0].count("L1")):
                t, near = q["second"], []
                for (team, colour), v in robots.path.items():
                    m = (v[:, 0] >= t + BEFORE[0]) & (v[:, 0] <= t + BEFORE[1])
                    if colour != side or not m.any():
                        continue
                    far = np.hypot(*(v[m, 1:] - middles[side]).T)
                    slow = np.r_[9.0, np.hypot(*np.diff(v[m, 1:], axis=0).T) / np.maximum(np.diff(v[m, 0]), 0.03)]
                    there = (far < AT_REEF) & (slow < 1.0)
                    if there.sum() < 3:
                        continue
                    left = float(v[m, 0][there][-1])
                    # A branch coral of the same robot in that visit explains why it was there.
                    busy = any(who == team and left - 3.0 < s < left + 1.0 for s, who in placed)
                    again = any(who == team and abs(s - left) < 1.0 for s, who in used)
                    near.append((abs(t - left - 1.0) * 0.3 + 2.0 * busy + 1.0 * again, team, left))
                near.sort()
                sure = bool(near) and near[0][0] < 1.6 and (len(near) < 2 or near[1][0] > near[0][0] + 0.5)
                if sure:
                    used.append((near[0][2], near[0][1]))
                out.append({"t": round((near[0][2] if sure else t) - end, 2), "side": side, "level": "L1", "by": near[0][1] if sure else None, "maybe": [n[1] for n in near[:2]],
                            "entered": round(t - end, 2), "hint": True})
    return sorted(out, key=lambda e: e["t"])
