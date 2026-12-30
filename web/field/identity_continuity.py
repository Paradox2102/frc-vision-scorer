"""Conservative, offline recovery at the edges of digit-labelled tracks."""

import math
from collections import Counter, defaultdict


def recover(frames, labels, fps, *, bridge_occlusions=False):
    """Propose from the original observations in both directions, then arbitrate.

    Stay within a visible slot. A one-frame position spike can be crossed
    if the next position is reachable, but the spike itself gets no vote.
    Only an unconfirmed, coasting prediction can yield its existing label.
    """
    from web.field.window_labels import RANK_CONTINUITY, RANK_DIGITS

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Missing source frame rate")
    rows = {}
    times = []
    owners = defaultdict(list)
    nearby = set()
    duplicates = set()
    positions = []
    for i, frame in enumerate(frames):
        times.append(frame["frame_num"] / fps)
        robots = frame.get("robots") or []
        slots = Counter(r.get("slot") for r in robots)
        locations = []
        positions.append(locations)
        for row in robots:
            slot = row.get("slot")
            if not slot or slots[slot] != 1:
                duplicates.add((i, slot))
                continue
            key = (i, slot)
            rows[key] = row
            xy = row.get("field_pos")
            if (
                xy
                and len(xy) >= 2
                and all(v is not None and math.isfinite(v) for v in xy[:2])
            ):
                locations.append((key, xy[:2]))
        for key, xy in locations:
            if any(k != key and math.dist(xy, other) < 1.25 for k, other in locations):
                nearby.add(key)
    for key, entry in labels.items():
        if entry:
            owners[key[0], entry[0]].append(key)

    def pos(key):
        row = rows.get(key)
        if not row or row.get("state") != "visible" or key in nearby:
            return None
        point = row.get("field_pos")
        if (
            point
            and len(point) >= 2
            and all(x is not None and math.isfinite(x) for x in point[:2])
        ):
            return point[:2]
        return None

    def reachable(a, b):
        dt = abs(times[a[0]] - times[b[0]])
        return 0 < dt <= 0.26 and math.dist(pos(a), pos(b)) <= min(
            0.85, 0.25 + 5.5 * dt
        )

    def clear_gap(a, b, step, team):
        """Require a short, isolated path with two visible samples on re-entry."""
        dt = (times[b[0]] - times[a[0]]) * step
        after = (b[0] + step, b[1])
        if (
            not 0 < dt <= 0.65
            or math.dist(pos(a), pos(b)) > min(1.35, 0.25 + 4 * dt)
            or not pos(after)
            or not reachable(b, after)
            or (labels.get(after) and labels[after][0] != team)
        ):
            return False
        for j in range(a[0] + step, b[0], step):
            k = (j, a[1])
            if k in duplicates or rows.get(k, {}).get("state") not in (
                None,
                "coasting",
            ):
                return False
            if (labels.get(k) and labels[k][0] != team) or any(
                owner != k for owner in owners.get((j, team), ())
            ):
                return False
            frac = step * (times[j] - times[a[0]]) / dt
            if not 0 < frac < 1:
                return False
            expected = [x + frac * (y - x) for x, y in zip(pos(a), pos(b))]
            if any(
                math.dist(expected, xy) < 1.25
                for other, xy in positions[j]
                if other != k
            ):
                return False
        return True

    proposals = defaultdict(set)
    bridged = set()
    for anchor, entry in labels.items():
        if not entry or entry[1] != RANK_DIGITS or not pos(anchor):
            continue
        i, slot = anchor
        team = entry[0]
        for step in (-1, 1):
            inside = (i - step, slot)
            other = labels.get(inside)
            if (
                not other
                or other[:2] != entry[:2]
                or not pos(inside)
                or not reachable(inside, anchor)
            ):
                continue
            prev = anchor
            skipped = False
            gap = crossed = False
            for j in range(i + step, len(frames) if step > 0 else -1, step):
                key = (j, slot)
                if abs(times[i] - times[j]) > 1.5:
                    break
                if not pos(key):
                    if (
                        bridge_occlusions
                        and not crossed
                        and not skipped
                        and (key not in rows or rows[key].get("state") == "coasting")
                    ):
                        gap = True
                        continue
                    break
                if labels.get(key):
                    break
                if gap:
                    if not clear_gap(prev, key, step, team):
                        break
                    crossed, gap = True, False
                elif not reachable(prev, key):
                    if skipped:
                        break
                    skipped = True
                    continue
                if crossed:
                    bridged.add(key)
                proposals[key].add(team)
                prev = key
    # Ambiguous proposals stay unnamed. Do not let a fill seed another.
    counts = Counter((i, t) for (i, _), teams in proposals.items() for t in teams)
    filled = displaced = conflicts = reentries = 0
    for key, teams in proposals.items():
        if len(teams) != 1:
            conflicts += 1
            continue
        team = next(iter(teams))
        pair = key[0], team
        previous = owners[pair]
        if counts[pair] != 1 or any(
            labels[k][1] == RANK_DIGITS or rows.get(k, {}).get("state") != "coasting"
            for k in previous
        ):
            conflicts += 1
            continue
        for k in previous:
            labels[k] = None
            displaced += 1
        labels[key] = (team, RANK_CONTINUITY, 0.0, 1)
        filled += 1
        reentries += key in bridged
    return {
        "recovered": filled,
        "coasting_replaced": displaced,
        "conflicts": conflicts,
        "after_occlusion": reentries,
    }
