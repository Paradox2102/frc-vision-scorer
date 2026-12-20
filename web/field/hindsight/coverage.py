"""Conservative position recovery from a second, tracker-aligned panel scan."""

from collections import defaultdict
from math import dist

from .whole_match import observations, recover_corners


def same_view(a, b):
    return a["view"] == b["view"] and a.get("epoch") == b.get("epoch")


def nearby(t, start, end, radius):
    return range(max(start, t - radius), min(end, t + radius) + 1)


def supported_bumper(row, t, period, fps, numbered):
    """Require two other source frames. These votes never supply a new name."""
    if row["color"] not in ("red", "blue"):
        return False
    votes = defaultdict(set)
    for u in nearby(t, *period, int(0.55 * fps)):
        if u == t:
            continue
        for q in numbered.get(u, ()):
            if (
                q["team"]
                and same_view(row, q)
                and q["color"] == row["color"]
                and dist(row["xy"], q["xy"]) < 0.32 + 3 * abs(t - u) / fps
            ):
                votes[q["team"]].add(u)
    return len(votes) == 1 and len(next(iter(votes.values()))) >= 2


def overlap(a, b):
    x, y, X, Y = a
    l, top, r, bottom = b
    area = max(0, min(X, r) - max(x, l)) * max(0, min(Y, bottom) - max(y, top))
    return area / ((X - x) * (Y - y) + (r - l) * (bottom - top) - area)


def body_chains(times, bodies, fps):
    """Associate consecutive overlapping robot boxes in one uninterrupted period."""
    active = []
    for t in times:
        for chain in active:
            if t - chain[-1][0] >= 0.5 * fps:
                yield chain
        active = [c for c in active if t - c[-1][0] < 0.5 * fps]
        local = []
        for row in sorted(bodies.get(t, ()), key=lambda q: -q["confidence"]):
            if not any(
                same_view(row, q) and dist(row["xy"], q["xy"]) < 0.6 for q in local
            ):
                local.append(row)
        pairs = []
        for i, chain in enumerate(active):
            u, last = chain[-1]
            dt = (t - u) / fps
            for j, row in enumerate(local):
                if (
                    not same_view(last, row)
                    or dist(last["xy"], row["xy"]) > 0.34 + 4 * dt
                ):
                    continue
                iou = overlap(last["body"], row["body"])
                if iou > 0.3:
                    pairs.append((iou - 0.5 * dt, i, j))
        used, paired = set(), set()
        for _, i, j in sorted(pairs, reverse=True):
            if i not in used and j not in paired:
                active[i].append((t, local[j]))
                used.add(i)
                paired.add(j)
        active.extend([(t, q)] for j, q in enumerate(local) if j not in paired)
    yield from active


def anchor(chain, numbered, period, fps):
    """A robot can lose its bumper at the edge of a panel. Check the approach too."""
    if len(chain) < 3 or max(q["confidence"] for _, q in chain) < 0.35:
        return None
    votes = defaultdict(set)

    def check(row, u, radius):
        for read in numbered.get(u, ()):
            if (
                read["exact"]
                and same_view(read, row)
                and dist(read["xy"], row["xy"]) < radius
            ):
                votes[read["team"]].add(u)

    for t, row in chain:
        check(row, t, 0.75)
    if not votes:
        for t, row in (chain[0], chain[-1]):
            for u in nearby(t, *period, int(0.4 * fps)):
                check(row, u, 0.55 + 1.6 * abs(u - t) / fps)
    if len(votes) == 1:
        team, frames = next(iter(votes.items()))
        if len(frames) >= 2:
            return team
    return None


def recover_coverage(meta, trace, roster, fps, native, extra, offset):
    """Keep accepted observations first. Fill empty locations without recycling votes."""
    summary = meta["summary"]
    periods = summary["processing_ranges"]
    frames = meta["frames"]
    times = [f["frame_num"] for f in frames]
    bumpers, bodies = defaultdict(list), defaultdict(list)
    for t, rows in extra.items():
        for r in rows:
            dest = bodies if "body" in r else bumpers
            dest[t].append(dict(r, ref=offset + r["ref"]))
    # A second scale can confirm digits, but a duplicate in the same view cannot vote twice.
    combined = {t: list(native.get(t, ())) + bumpers[t] for t in times}
    numbered = recover_corners(combined, offset, fps, periods)
    positions = defaultdict(list)
    for period in periods:
        start, end = period
        current = [t for t in times if start <= t <= end]
        for chain in body_chains(current, bodies, fps):
            team = anchor(chain, numbered, period, fps)
            if team:
                for t, row in chain:
                    # Even a corroborated non-exact read already accounts for this
                    # robot. A displaced second projection can steal a teammate's path.
                    if not any(r["team"] == team for r in numbered[t]):
                        positions[t].append(dict(row, color=roster[team]))

    out = {}
    for f, update in zip(frames, trace, strict=True):
        t = f["frame_num"]
        period = next(p for p in periods if p[0] <= t <= p[1])
        kept = out[t] = numbered[t].copy()
        occupied = [
            n.xy for n in observations(f, update, summary["output_center_push"], kept)
        ]
        for row in sorted(bumpers[t], key=lambda q: -q["confidence"]):
            if any(dist(row["xy"], p) < 0.67 for p in occupied):
                continue
            if supported_bumper(row, t, period, fps, numbered):
                kept.append(dict(row, team=None, exact=False))
                occupied.append(row["xy"])
        for row in sorted(
            positions[t], key=lambda q: (q["view"] != "main", -q["confidence"])
        ):
            if not any(dist(row["xy"], p) < 0.72 for p in occupied):
                kept.append(row)
                occupied.append(row["xy"])
    return out
