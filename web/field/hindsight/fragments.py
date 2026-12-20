"""Freeze only continuous runs. Motion uses source seconds, including across clock pauses."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace
from itertools import combinations, pairwise
from math import dist
from statistics import median

from .evidence import Fragment, Link, reachable


def build(rows, boundaries, epochs, cfg):
    frames, cuts = defaultdict(list), defaultdict(list)
    for row in rows:
        frames[row.sample.index].append(row)
    for b in boundaries:
        cuts[b.slot].append(b)
    runs, active = [], {}
    reasons = []
    prior_ambiguity = {}
    indices = sorted(frames)
    cadence = median(
        [frames[j][0].sample.seconds - frames[i][0].sample.seconds for i, j in pairwise(indices)] or [0]
    )
    for index in indices:
        current = sorted(frames[index], key=lambda r: r.key)
        if len({r.key for r in current}) != len(current):
            raise ValueError("duplicate observation key")
        # Two nearly coincident rows cannot be distinct robot centers.
        # Isolate just this sample so discarding it cannot erase a long run.
        duplicates = defaultdict(list)
        for a, b in combinations(current, 2):
            if dist(a.xy, b.xy) <= cfg.duplicate_m:
                group = f"duplicate/{a.key}/{b.key}"
                duplicates[a.key].append(group)
                duplicates[b.key].append(group)
        current = [
            replace(r, raw=r.raw + tuple(duplicates[r.key])) if r.key in duplicates else r
            for r in current
        ]
        by_slot = defaultdict(list)
        why = defaultdict(set)
        for r in current:
            by_slot[r.slot].append(r)
            old = active.get(r.slot)
            if old is None:
                why[r.key].add("appearance")
                continue
            p = runs[old][-1]
            start, end = p.sample.frame, r.sample.frame
            if index != p.sample.index + 1 or r.sample.seconds - p.sample.seconds > 1.5 * cadence:
                why[r.key].add("gap")
            if dist(p.xy, r.xy) > cfg.step_m or not reachable(p, r, cfg):
                why[r.key].add("motion")
            if p.view != r.view or any(start < t <= end for t in epochs):
                why[r.key].add("camera")
            for b in cuts[r.slot]:
                if start < b.frame <= end:
                    why[r.key].add(("exact:" if b.exact else "reconstructed:") + b.reason)
        # Cut entry, exit and changes of contenders. Bound the middle. Never
        # assume that a slot retaining its name survived a crossing.
        previous = frames.get(index - 1, ())
        ambiguity = defaultdict(set)
        for a, b in combinations(previous, 2):
            for c, d in combinations(current, 2):
                if min(dist(a.xy, b.xy), dist(c.xy, d.xy)) > cfg.encounter_m:
                    continue
                if all(reachable(x, y, cfg) for x in (a, b) for y in (c, d)):
                    for x in (c, d):
                        ambiguity[x.slot].update((a.slot, b.slot, c.slot, d.slot))
        for r in current:
            now, before = ambiguity.get(r.slot), prior_ambiguity.get(r.slot)
            part = active.get(r.slot)
            if now != before or (
                now
                and part is not None
                and r.sample.seconds - runs[part][0].sample.seconds >= cfg.middle_s
            ):
                why[r.key].add("encounter")
        prior_ambiguity = ambiguity
        new = {}
        for r in current:
            repeat = len(by_slot[r.slot]) > 1
            if r.key in duplicates:
                why[r.key].add("duplicate_position")
            if repeat:
                why[r.key].add("duplicate_slot")
            if why[r.key]:
                part = len(runs)
                runs.append([])
                reasons.append(tuple(sorted(why[r.key])))
            else:
                part = active[r.slot]
            runs[part].append(r)
            if not repeat and r.key not in duplicates:
                new[r.slot] = part
        active = new
    return [Fragment(i, tuple(rs), reasons[i]) for i, rs in enumerate(runs)]


def _predict(f, dt, cfg):
    series = f.rows if dt < 0 else reversed(f.rows)
    series = iter(series)
    end = p = next(series)
    for row in series:
        if abs(end.sample.seconds - row.sample.seconds) > cfg.velocity_span:
            break
        p = row
    if p is end:
        return end.xy
    scale = dt / (end.sample.seconds - p.sample.seconds)
    return tuple(x + (x - y) * scale for x, y in zip(end.xy, p.xy))


def graph(fragments, cfg):
    """Prune delayed alternatives only after considering every slot in a time slice."""
    order = sorted(fragments, key=lambda f: (f.first.sample.seconds, f.id))
    starts = [f.first.sample.seconds for f in order]
    incoming, outgoing, candidates = {}, {}, []
    for a in order:
        t = a.last.sample.seconds
        for j in range(bisect_right(starts, t), bisect_right(starts, t + cfg.max_gap)):
            b = order[j]
            if not reachable(a.last, b.first, cfg):
                continue
            dt = starts[j] - t
            error = (
                dist(_predict(a, dt, cfg), b.first.xy) + dist(_predict(b, -dt, cfg), a.last.xy)
            ) / 2
            coast = sum(r.state == "coasting" for r in (a.last, b.first)) / 2
            cost = (
                cfg.motion * min(1, error / (cfg.slack + dt * cfg.max_speed))
                + cfg.gap * dt / cfg.max_gap
                + cfg.coast * coast
            )
            outgoing.setdefault(a.id, dt)
            incoming[b.id] = min(dt, incoming.get(b.id, dt))
            candidates.append((dt, Link(a.id, b.id, round(cost, 6))))
    return [e for dt, e in candidates if dt <= min(outgoing[e.left], incoming[e.right]) + cfg.max_wait]


def reopen(parts, factors, cfg, cuts):
    """Break frozen runs at epoch changes, abrupt turns and conflicting crop anchors."""
    reads = defaultdict(set)
    for item in factors:
        if len(item["ids"]) == 1:
            reads[item["ids"][0]].add(item["team"])
    result = []
    for part in parts:
        rows, names, reasons = [], set(), part.reasons
        for row in part.rows:
            current = reads[row.slot]
            reason = None
            if rows and row.sample.frame in cuts:
                reason = "epoch"
            elif rows and names and current and names.isdisjoint(current):
                reason = "contradictory crops"
            elif len(rows) >= 2:
                dt = row.sample.seconds - rows[-1].sample.seconds
                if dist(_predict(Fragment(0,tuple(rows[-3:]),()),dt,cfg),row.xy) > cfg.slack*1.5:
                    reason = "motion innovation"
            if reason:
                result.append(Fragment(len(result),tuple(rows),reasons))
                rows, names, reasons = [], set(), (reason,)
            rows.append(row)
            names.update(current)
        result.append(Fragment(len(result),tuple(rows),reasons))
    return result
