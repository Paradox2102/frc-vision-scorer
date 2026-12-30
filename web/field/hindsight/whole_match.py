"""Offline team paths over pre-assignment detections. No access to evaluation labels."""

import itertools
from collections import Counter
from dataclasses import dataclass, field
from math import dist

import numpy as np

from web.field.output_push import push_xy
from web.field.track_evidence import slot_label_to_id

from . import weighted
from .panels import protected
from .participation import MAX_BRIDGE_S, assess

RESTART = 4.0


@dataclass
class Observation:
    xy: tuple
    source: str
    color: str
    team: str | None = None
    confirmed: bool = False
    reads: list = field(default_factory=list)


def recover_corners(projected, standard_count, fps, ranges):
    """Keep native reads first. A weak box needs exact digits or a local consensus."""

    def repeated(r, t, start, end):
        # Count distinct source frames, never two boxes in the same image.
        radius = int(0.4 * fps)
        votes = 0
        for u in range(max(start, t - radius), min(end, t + radius) + 1):
            if u != t and any(
                q["view"] == r["view"]
                and q.get("epoch") == r.get("epoch")
                and q["team"] == r["team"]
                and dist(q["xy"], r["xy"]) < 0.5 + 3.5 * abs(u - t) / fps
                for q in projected.get(u, ())
            ):
                votes += 1
                if votes == 2:
                    return True
        return False

    out = {}
    for t, rows in projected.items():
        start, end = next((a, b) for a, b in ranges if a <= t <= b)
        keep = [r for r in rows if r["ref"] < standard_count]
        extra = [r for r in rows if r["ref"] >= standard_count and r["team"]]
        for r in sorted(extra, key=lambda r: (not r["exact"], -r["confidence"])):
            if not r["exact"] and not repeated(r, t, start, end):
                continue
            if any(
                q["view"] == r["view"] and dist(q["xy"], r["xy"]) < 0.67 for q in keep
            ):
                continue
            keep.append(r)
        out[t] = keep
    return out


def observations(frame, update, push, reads):
    """Only borrow a slot label if the correspondence is unambiguous."""
    fn = frame["frame_num"]
    camera = next(
        (
            s["camera_xy"]
            for s in push.get("segments", [])
            if s["from_frame"] <= fn <= s["until_frame"]
        ),
        None,
    )
    rows = frame["robots"]
    if any(protected(r) for r in rows):
        raise ValueError("Expected unreviewed machine output")
    mapping = update["det_to_slot"]
    counts = Counter(mapping.values())
    slots = {slot_label_to_id(r["slot"]): r for r in rows}
    used = Counter(str(r["team_number"]) for r in rows)
    nodes = []
    for j, d in enumerate(update["fused"]):
        sid = mapping.get(str(j))
        main = d.get("has_main_box")
        xy = d["pos"]
        if main and camera:
            xy = push_xy(xy, camera, push["m"])
        node = Observation(tuple(xy), f"fused/{j}", d["color"])
        if sid in slots and counts[sid] == 1 and len(slots) == len(rows):
            r = slots[sid]
            if (
                r.get("state") == "visible"
                and r.get("field_pos")
                and dist(xy, r["field_pos"]) < 0.9
            ):
                if node.color not in ("red", "blue"):
                    node.color = r["alliance"]
                if r.get("team_number") and used[str(r["team_number"])] == 1:
                    node.team = str(r["team_number"])
                    node.confirmed = bool(r.get("confirmed"))
        nodes.append(node)
    # One bumper detection contributes once. Main camera positions take priority.
    for r in sorted(
        reads, key=lambda r: (not r["exact"], r["view"] != "main", -r["confidence"])
    ):
        xy = tuple(r["xy"])
        nearest = min(nodes, key=lambda n: dist(n.xy, xy), default=None)
        if nearest is None or dist(nearest.xy, xy) > 0.67:
            nearest = Observation(xy, f"panel/{r['ref']}", r["color"])
            nodes.append(nearest)
        nearest.reads.append(r)
    return nodes


def gallery(nodes, times, indices, vectors, teams, direct):
    """Compare with independent, confirmed examples in three distant time bins."""
    result = np.zeros((len(nodes), len(teams)))
    t = times[indices]
    for j in range(len(teams)):
        refs = np.flatnonzero(direct[indices, j])
        _, starts = np.unique(np.floor(t[refs]), return_index=True)
        if len(starts) < 3:
            continue
        for a in range(0, len(indices), 1024):
            q = slice(a, a + 1024)
            sim = vectors[q] @ vectors[refs].T
            sim[abs(t[q, None] - t[refs]) < 1] = -1
            peaks = np.maximum.reduceat(sim, starts, axis=1)
            result[indices[q], j] = np.partition(peaks, -3, axis=1)[:, -3:].mean(1)
    best = result.max(axis=1, keepdims=True)
    # A poor crop should have little influence. Missing galleries give no vote.
    return np.where(
        result > 0,
        np.clip((result - best + 0.09) * 6, -1.45, 0.54)
        * np.clip((best - 0.42) / 0.25, 0, 1),
        0,
    )


def rewards(nodes, roster):
    out = np.empty((len(nodes), len(roster)))
    for i, n in enumerate(nodes):
        for k, (team, side) in enumerate(roster.items()):
            value = 0.48 if n.source.startswith("fused") else 0.12
            if n.color in ("red", "blue"):
                value += 0.18 if side == n.color else -0.65
            for read in n.reads:
                if read["team"]:
                    value += (
                        (3 if read["exact"] else 1.2) if read["team"] == team else -1.8
                    )
                elif read["color"] in ("blue", "red"):
                    value += 0.14 if read["color"] == side else -0.65
            out[i, k] = value
    return out


def graph(times, xy, offsets):
    """Sparse-in-time DAG. Edges skip missing measurements, never go sideways."""
    links = []
    for a, b in itertools.pairwise(offsets):
        if a == b:
            continue
        lo = np.searchsorted(times, times[a] - 1.5)
        dt = times[a] - times[lo:a]
        d = np.linalg.norm(xy[lo:a, None, :] - xy[None, a:b, :], axis=2)
        cost = 0.24 * (d / (0.22 + 2.6 * dt[:, None])) ** 2 + 0.33 * np.maximum(
            dt[:, None] - 0.11, 0
        )
        cost[d > 0.52 + 5.6 * dt[:, None]] = np.inf
        links.append((lo, a, b, cost))
    return links


def best_paths(links, scores):
    """Exact per-team max-sum DP. A restart has a fixed cost and no motion edge."""
    total = np.empty_like(scores)
    parent = np.empty(scores.shape, dtype=int)
    best = np.zeros(scores.shape[1])
    end = np.full(len(best), -1)
    for lo, a, b, cost in links:
        values = total[lo:a, None, :] - cost[:, :, None]
        total[a:b] = best - RESTART
        parent[a:b] = end
        if a > lo:
            local = values.max(axis=0)
            better = local > total[a:b]
            total[a:b][better] = local[better]
            parent[a:b][better] = (values.argmax(axis=0) + lo)[better]
        total[a:b] += scores[a:b]
        local = total[a:b].max(axis=0)
        better = local > best
        end[better] = (a + total[a:b].argmax(axis=0))[better]
        best[better] = local[better]
    chosen = np.zeros(scores.shape, dtype=bool)
    for k, i in enumerate(end):
        while i >= 0:
            chosen[i, k] = True
            i = parent[i, k]
    return chosen, total


def optimize(times, xy, offsets, scores):
    """Resolve contested measurements by comparing whole-path alternatives."""
    links = graph(times, xy, offsets)
    allowed = scores.copy()
    while True:
        chosen, total = best_paths(links, allowed)
        clashes = np.flatnonzero(chosen.sum(axis=1) > 1)
        if not len(clashes):
            return chosen
        # Best suffix after each detection, excluding the detection itself.
        suffix = np.zeros_like(total)
        future = np.zeros(scores.shape[1])
        for lo, a, b, cost in reversed(links):
            suffix[a:b] = np.maximum(suffix[a:b], future - RESTART)
            tail = suffix[a:b] + allowed[a:b]
            future = np.maximum(future, tail.max(axis=0))
            if a > lo:
                suffix[lo:a] = np.maximum(
                    suffix[lo:a], (tail[None, :, :] - cost[:, :, None]).max(axis=1)
                )
        # Compare the cost of yielding each contested node. Each suffix
        # can follow a different observation or a restart. This is a local
        # bound, not an exact joint solve across all six paths.
        through = total + suffix
        for i in clashes:
            j = offsets.searchsorted(i, side="right") - 1
            bidders = np.flatnonzero(chosen[i])
            alt = through[offsets[j] : offsets[j + 1], bidders].copy()
            alt[i - offsets[j]] = -np.inf
            loss = np.minimum(
                through[i, bidders] - alt.max(axis=0), allowed[i, bidders] + RESTART
            )
            winner = bidders[np.argmax(loss + allowed[i, bidders])]
            allowed[i, :] = -np.inf
            allowed[i, winner] = scores[i, winner]


def solve(
    meta, trace, roster, fps, packed=None, panels=None, *, gap=2, mode="conservative"
):
    """Return detached tracks, never a finalized replay or scoring evidence."""
    if mode not in ("weighted", "conservative"):
        raise ValueError("Unknown participation mode")
    summary = meta["summary"]
    frames = meta["frames"]
    fn = np.array([r["frame_num"] for r in frames])
    if (
        fps <= 0
        or not len(fn)
        or np.any(np.diff(fn) <= 0)
        or list(fn) != [u["frame"] for u in trace]
    ):
        raise ValueError("Expected matching source clocks")
    teams = sorted(roster)
    if Counter(roster.values()) != {"blue": 3, "red": 3}:
        raise ValueError("Expected six roster teams")
    roster = {t: roster[t] for t in teams}
    ranges = summary["processing_ranges"]
    if any(a > b for a, b in ranges) or any(
        a[1] >= b[0] for a, b in itertools.pairwise(ranges)
    ):
        raise ValueError("Expected ordered disjoint processing ranges")
    if not all(any(a <= t <= b for a, b in ranges) for t in fn):
        raise ValueError("Unprocessed frames in trace")
    result = [{"frame_num": int(t), "robots": []} for t in fn]
    nodes = []
    offsets = [0]
    for frame, update in zip(frames, trace, strict=True):
        current = observations(
            frame,
            update,
            summary["output_center_push"],
            (panels or {}).get(update["frame"], []),
        )
        nodes.extend(current)
        offsets.append(len(nodes))
    offsets = np.asarray(offsets)
    ix = np.repeat(np.arange(len(fn)), np.diff(offsets))
    xy = np.asarray([n.xy for n in nodes])
    times = fn[ix] / fps
    eligible, direct, segments, participation = assess(
        nodes, offsets, fn, fps, ranges, roster
    )
    scores = rewards(nodes, roster)
    scores[~eligible] = -np.inf
    # Gallery evidence spans periods, motion edges never do.
    appearance = np.zeros_like(scores)
    if packed is not None:
        keys = packed["keys"]
        vectors = packed["vectors"]
        indices = []
        row = {t: i for i, t in enumerate(fn)}
        for t, j in keys:
            if t not in row or not 0 <= j < len(trace[row[t]]["fused"]):
                raise ValueError("Unknown embedding reference")
            indices.append(offsets[row[t]] + j)
        if (
            len(indices) != len(vectors)
            or not indices
            or np.any(np.diff(indices) <= 0)
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("Invalid or unordered appearance evidence")
        appearance = gallery(nodes, times, np.array(indices), vectors, teams, direct)
        scores += appearance
    for start, end in ranges:
        a, b = np.searchsorted(fn, [start, end + 1])
        sl = slice(offsets[a], offsets[b])
        if sl.start == sl.stop:
            continue
        chosen = optimize(times[sl], xy[sl], offsets[a : b + 1] - sl.start, scores[sl])
        for k, team in enumerate(teams):
            path = np.flatnonzero(chosen[:, k]) + sl.start
            append_path(
                result,
                fn,
                team,
                roster[team],
                nodes,
                ix,
                xy,
                times,
                path,
                min(gap, MAX_BRIDGE_S),
                segments[:, k],
                direct[:, k],
            )
    if panels:
        for frame in result:
            remove_overlapping_estimates(frame, panels.get(frame["frame_num"], ()))
    if mode == "weighted":
        weighted.recover(
            result, nodes, offsets, fn, fps, ranges, roster, appearance, participation
        )
    counts = Counter(
        (r["team_number"], r["state"]) for f in result for r in f["robots"]
    )
    for team, stats in participation["teams"].items():
        stats.update(
            measured=counts[team, "visible"], estimated=counts[team, "estimated"]
        )
    return {
        "participation": participation,
        "frames": result,
        "summary": {k: summary[k] for k in ("periods", "processing_ranges", "fps")},
    }


def remove_overlapping_estimates(frame, reads):
    """Yield to a supported measurement and suppress both colliding estimates."""
    rows = frame["robots"]
    if not any(r["state"] == "estimated" for r in rows):
        return
    verified = [
        r["field_pos"]
        for r in rows
        if r["state"] == "visible"
        and (
            "support" in r
            or any(
                q["exact"]
                and q["team"] == r["team_number"]
                and dist(q["xy"], r["field_pos"]) < 0.5
                for q in reads
            )
        )
    ]
    frame["robots"] = [
        r
        for r in rows
        if r["state"] != "estimated"
        or (
            all(dist(r["field_pos"], xy) > 0.45 for xy in verified)
            and all(
                q is r
                or q["state"] != "estimated"
                or dist(q["field_pos"], r["field_pos"]) > 0.45
                for q in rows
            )
        )
    ]


def append_path(
    result, fn, team, side, nodes, ix, xy, times, path, gap, segments, direct
):
    """Split unreachable jumps. Never let an estimate seed another estimate."""
    segment = int(fn[ix[path[0]]]) if len(path) else 0

    def emit(i, pos, source, anchored=False):
        result[i]["robots"].append(
            {
                "slot": f"path/{team}/{segment}",
                "alliance": side,
                "field_pos": list(pos),
                "team_number": team,
                "state": "visible" if source else "estimated",
                "source": source,
                "support": int(segments[i]),
                "direct": bool(anchored),
            }
        )

    last = None
    for n, j in enumerate(path):
        i = ix[j]
        if last is not None:
            dt = times[j] - times[last]
            if (
                dt > gap + 1e-8
                or dist(xy[j], xy[last]) > 0.45 + 5 * dt
                or np.any(segments[ix[last] : i + 1] != segments[i])
            ):
                segment = int(fn[i])
            else:
                for h in range(ix[last] + 1, i):
                    f = (fn[h] - fn[ix[last]]) / (fn[i] - fn[ix[last]])
                    emit(h, (1 - f) * xy[last] + f * xy[j], None)
        # Dampen camera jitter only between consecutive, reachable measurements.
        pos = xy[j]
        if 0 < n < len(path) - 1:
            nxt = path[n + 1]
            if (
                ix[last] + 1 == i == ix[nxt] - 1
                and segments[i - 1] == segments[i] == segments[i + 1]
                and not direct[j]
                and max(dist(pos, xy[last]), dist(pos, xy[nxt])) < 0.92
            ):
                pos = 0.5 * pos + 0.25 * (xy[last] + xy[nxt])
        emit(i, pos, nodes[j].source, direct[j])
        last = j
