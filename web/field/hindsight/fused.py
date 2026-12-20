"""Offline B. No imports from the scorer, annotation files or replay database."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
from math import dist
from time import monotonic

from web.field import output_push

from .capture import slot
from .evidence import Config, Fragment, Link, Observation, Read, Sample, reachable
from .fragments import graph
from .solver import Model, Problem


@dataclass(frozen=True)
class FusedConfig(Config):
    version: str = "fused-1"
    discard: float = 1.15
    max_gap: float = 0.8
    unique_m: float = 0.32
    mask_bonus: float = 0.32
    color_cost: float = 0.35
    min_p: float = 0.65
    lineup_p: float = 0.90
    read_radius: float = 0.80
    link_margin: float = 0.025
    team_margin: float = 0.12

    def can_freeze(self, a, b):
        return True


@dataclass(frozen=True)
class RevisitFastLinks(FusedConfig):
    """Keep transitions that need measurement slack open for the global solve."""

    version: str = "fused-1-revisit-fast"

    def can_freeze(self, a, b):
        dt = (b.sample.frame - a.sample.frame) / a.sample.fps
        return dist(a.xy, b.xy) <= self.max_speed * dt


@dataclass(frozen=True)
class RevisitEncounters(RevisitFastLinks):
    version: str = "fused-2-encounters"


def position(summary, fn, xy):
    """Delivered frames are already adjusted. Only call this on unadjusted points."""
    record = summary.get(output_push.SUMMARY_KEY) or {}
    cam = output_push._cam_for(record.get("segments", []), fn)
    if cam is None:
        return list(xy)
    return [round(v, 4) for v in output_push.push_xy(xy, cam, record["m"])]


def measured(rec):
    # Tracker inserts assignments in update order. A later measurement
    # supersedes an earlier one to the same slot. A duplicate reaped before
    # emission is not a delivered measurement. Keep all inputs for free B.
    visible = {r["slot"] for r in rec["tracks"] if r["state"] == "visible"}
    last = {sid: int(i) for i, sid in rec["assigned"].items() if sid in visible}
    return {i: sid for sid, i in last.items()}


def observations(records, fps, cfg):
    samples, by_id, paths, groups = [], {}, {}, []
    live = {}
    for rec in records:
        frame = rec["frame"]
        for event in rec["events"]:
            if event["event"] in ("expire", "seed", "dup_reaped"):
                live.pop(event["slot_id"], None)
        links = measured(rec)
        if rec["early"]:
            continue
        sample = Sample(frame, fps, len(samples), None)
        samples.append(sample)
        raw = {d["id"] for d in rec["raw"]}
        fusion = {d["id"]: d["parents"] for d in rec["fusion"]}
        used, group = set(), []
        for i, d in enumerate(rec["dets"]):
            oid = d["id"]
            masks = tuple(x for p in d["parents"] for x in fusion[p])
            if (
                oid in by_id
                or not masks
                or not set(masks) <= raw
                or used.intersection(masks)
                or len(set(masks)) != len(masks)
            ):
                raise ValueError("invalid or repeated observation lineage")
            used.update(masks)
            if i in links:
                s = links[i]
                paths[oid] = live.setdefault(s, f"forward/{frame}/{s}")
            by_id[oid] = d
            group.append(
                Observation(sample, i, oid, tuple(d["pos"]), "observed", masks)
            )
        groups.append(group)
    return samples, groups, by_id, paths


def discount(a, b, by_id, cfg):
    x, y = by_id[a.slot], by_id[b.slot]
    same = x["track_id"] is not None and x["track_id"] == y["track_id"]
    conflict = {x["color"], y["color"]} == {"red", "blue"}
    return cfg.color_cost * conflict - cfg.mask_bonus * same


def fragments(groups, by_id, cfg):
    """Freeze reciprocal, separated minima only. A close four-way fork remains open."""
    parts, owners = [], {}
    prev = []
    for rows in groups:
        incoming, outgoing = defaultdict(list), defaultdict(list)
        ambiguous = set()
        duplicates = defaultdict(list)
        for a, b in combinations(rows, 2):
            if dist(a.xy, b.xy) < cfg.duplicate_m:
                ambiguous.update((a, b))
                token = f"duplicate/{a.sample.frame}/{a.ordinal}/{b.ordinal}"
                duplicates[a].append(token)
                duplicates[b].append(token)
        for a in prev:
            for b in rows:
                if b.sample.seconds - a.sample.seconds > cfg.max_gap or not reachable(
                    a, b, cfg
                ):
                    continue
                cost = dist(a.xy, b.xy) + discount(a, b, by_id, cfg)
                outgoing[a].append((cost, b))
                incoming[b].append((cost, a))
        for a, b in combinations(prev, 2):
            if dist(a.xy, b.xy) > cfg.encounter_m:
                continue
            both = {r for _, r in outgoing[a]} & {r for _, r in outgoing[b]}
            for c, d in combinations(both, 2):
                if dist(c.xy, d.xy) <= cfg.encounter_m:
                    ambiguous.update((c, d))

        def unique(options):
            order = sorted(options, key=lambda t: t[0])
            if order and (len(order) == 1 or order[1][0] - order[0][0] > cfg.unique_m):
                return order[0][1]

        for b in rows:
            a = unique(incoming[b])
            if (
                b not in ambiguous
                and a
                and unique(outgoing[a]) is b
                and cfg.can_freeze(a, b)
            ):
                part = owners[a]
            else:
                part = len(parts)
                parts.append([])
            owners[b] = part
            # Shared resources make near-duplicate choices mutually exclusive.
            parts[part].append(replace(b, raw=b.raw + tuple(duplicates[b])))
        prev = rows
    return [Fragment(i, tuple(rows), ("mutual",)) for i, rows in enumerate(parts)]


def forward_fragments(groups, paths):
    by_path = defaultdict(list)
    for rows in groups:
        for r in rows:
            if r.slot in paths:
                by_path[paths[r.slot]].append(r)
    return [
        Fragment(i, tuple(rs), ("forward",)) for i, rs in enumerate(by_path.values())
    ]


def evidence(bundle, by_id, roster, parts, paths, cfg, hidden=()):
    """Use identical factors for both solvers. A grid must survive BOTH partitions."""
    factors, counts = [], Counter()
    seen = set()
    owner = {r.slot: f.id for f in parts for r in f.rows}
    widths = {d["wid"]: d for d in bundle["digits"]}
    coords = {
        (f["frame_num"], r["slot"]): r["field_pos"]
        for f in bundle["provisional"][0]
        for r in f["robots"]
    }
    crops = {(row["wid"], row["k"]): row["alternatives"] for row in bundle["student"]}

    def factor(wid, samples, probs, ref, kind):
        if not probs:
            counts["missing"] += 1
            return
        ids = [x["obs"] for x in samples]
        if not ids or any(i not in paths for i in ids):
            counts["unbound"] += 1
            return
        if len({(paths[i], owner[i]) for i in ids}) != 1:
            counts["mixed_grid"] += 1
            return
        for x in samples:
            target = coords.get((x["frame"], widths[wid]["slot"]))
            if not target or dist(by_id[x["obs"]]["pos"], target) > cfg.read_radius:
                counts["displaced"] += 1
                return
        t = max(probs, key=probs.get)
        p = float(probs[t])
        lineup = kind == "lineup"
        if t not in roster or p < (cfg.lineup_p if lineup else cfg.min_p):
            counts["abstain"] += 1
            return
        if ref in seen or ref in hidden:
            counts["hidden" if ref in hidden else "duplicate"] += 1
            return
        seen.add(ref)
        start, end = samples[0]["frame"], samples[-1]["frame"]
        weight = p * (cfg.lineup if lineup else cfg.digits)
        factors.append(
            {
                "ids": ids,
                "team": t,
                "weight": weight,
                "ref": ref,
                "start": start,
                "end": end,
                "source": kind,
                "burst": f"window/{wid}",
            }
        )
        counts[kind] += 1

    for wid, w in widths.items():
        samples = w["samples"]
        for x, probs in zip(samples, w["s1"]):
            choices = crops.get((wid, x["k"]), [])
            ref = next(
                (
                    c["fingerprint"]
                    for c in choices
                    if c["response"].get("team") is not None
                ),
                x["tile"],
            )
            factor(wid, [x], probs, ref, "s1")
        if w["source"] == "jev":
            for i, probs in enumerate(w["calls"]):
                grid = i == 2 * len(samples)
                selected = samples if grid else [samples[i // 2]]
                ref = (
                    w["grid"]
                    if grid
                    else selected[0]["tile"] + ("/zoom" if i % 2 else "/wide")
                )
                factor(wid, selected, probs, ref, "digits")
    for card in bundle["lineup"]:
        for row in card["answers"]:
            wid = row["wid"]
            scores = {
                card["letters"].get(k, k): p for k, p in (row["scores"] or {}).items()
            }
            factor(wid, widths[wid]["samples"], scores, row["fingerprint"], "lineup")
    return factors, counts


def problem(parts, links, factors, roster, cfg, *, fixed=False):
    owner = {r.slot: f.id for f in parts for r in f.rows}
    reads = []
    for item in factors:
        ids = {owner[i] for i in item["ids"]}
        if len(ids) != 1:
            raise ValueError("mixed read")
        reads.append(Read(ids.pop(), **{k: v for k, v in item.items() if k != "ids"}))
    if not reads:
        raise ValueError("missing usable reader evidence")
    return Problem(parts, links, reads, tuple(roster), cfg, fixed=fixed)


def associations(p, deadline):
    """Batch sensitivity certificate. An unchanged penalized optimum proves every
    surviving decision beats its own threshold. Conservatively withhold any
    decisions changed by a joint challenge (even if individually defensible)."""
    model = Model(p, deadline=deadline)
    best = model.solve()
    chosen = [k for k, i in model.index.items() if best[i]]
    proposed = {k[1]: k[2] for k in chosen if k[0] == "team"}
    active = {
        k[:3] if k[0] == "link" else k
        for k in chosen
        if k[0] == "link" or (k[0] == "team" and k[2] is not None)
    }
    groups = defaultdict(list)
    for k, i in model.index.items():
        test = k[:3] if k[0] == "link" else k
        if test in active:
            groups[test].append(i)
    trace = []
    while active:
        penalty = model.cost.copy()
        for key in sorted(active):
            margin = p.cfg.link_margin if key[0] == "link" else p.cfg.team_margin
            penalty[groups[key]] += margin + 1e-5
        alt = model.solve(objective=penalty)
        changed = {k for k in active if not alt[groups[k]].any()}
        if not changed:
            break
        trace.append(
            {
                "changed": sorted(changed),
                "gap": float(model.cost @ (alt - best)),
                "alternative": [
                    k for k, i in model.index.items() if alt[i] and not best[i]
                ],
            }
        )
        active -= changed
    parent = {k[2]: k[1] for k in active if k[0] == "link"}
    roots = {}
    for f in p.fragments:
        if f.id in proposed:
            roots[f.id] = roots[parent[f.id]] if f.id in parent else f.id
    support = defaultdict(list)
    for r in p.reads:
        if proposed.get(r.fragment) == r.team:
            support[roots[r.fragment], r.team].append(r.ref)
    names = {}
    for i, team in proposed.items():
        names[i] = (
            team if ("team", i, team) in active and support[roots[i], team] else None
        )
    return {
        "roots": roots,
        "names": names,
        "links": sorted(parent.items()),
        "proposed": proposed,
        "cost": float(model.cost @ best),
        "calls": model.calls,
        "trace": trace,
        "status": "optimal",
        "n_fragments": len(p.fragments),
        "n_links": len(p.links),
    }


def project(samples, parts, summary, owners, names):
    frames = [{"frame_num": s.frame, "robots": []} for s in samples]
    for f in parts:
        if f.id not in owners:
            continue
        for r in f.rows:
            i = r.sample.index
            frames[i]["robots"].append(
                {
                    "slot": str(owners[f.id]),
                    "obs": r.slot,
                    "observed": r.xy,
                    "field_pos": position(summary, r.sample.frame, r.xy),
                    "team_number": names[r.slot],
                }
            )
    return {"frames": frames, "summary": summary}


def solve(meta, bundle, cfg, hidden=()):
    start = monotonic()
    samples, groups, by_id, paths = observations(bundle["update"], meta["fps"], cfg)
    free = fragments(groups, by_id, cfg)
    restricted = forward_fragments(groups, paths)
    factors, counts = evidence(bundle, by_id, meta["roster"], free, paths, cfg, hidden)
    cuts = set()
    if isinstance(cfg, RevisitEncounters):
        from .fragments import reopen
        from .recovery import boundaries
        cuts = boundaries(meta, bundle["update"])
        free = reopen(free, factors, cfg, cuts)
        # Revalidate multi-crop grids against the finer partition.
        factors, counts = evidence(bundle, by_id, meta["roster"], free, paths, cfg, hidden)
    edges = []
    for edge in graph(free, cfg):
        a, b = free[edge.left].last, free[edge.right].first
        if any(a.sample.frame < cut <= b.sample.frame for cut in cuts):
            continue
        edges.append(
            Link(
                edge.left, edge.right, max(0.0, edge.cost + discount(a, b, by_id, cfg))
            )
        )
    result, arms = {}, {}
    for label, parts, links in (("restricted", restricted, []), ("free", free, edges)):
        p = problem(
            parts, links, factors, meta["roster"], cfg, fixed=label == "restricted"
        )
        out = associations(p, start + cfg.budget_s)
        result[label] = out
        names = {r.slot: out["names"].get(f.id) for f in parts for r in f.rows}
        if label == "restricted":
            owners = {f.id: paths[f.first.slot] for f in parts}
        else:
            owners = {i: f"free/{root}" for i, root in out["roots"].items()}
        arms[label] = project(samples, parts, meta["summary"], owners, names)
    # Evaluation only. No delivered name, position or inferred alliance enters either MILP.
    delivered = bundle["delivered"][0]
    baseline = {
        (f["frame_num"], r["slot"]): r.get("team_number")
        for f in delivered
        for r in f["robots"]
    }
    old = {
        rec["dets"][int(i)]["id"]: baseline.get((rec["frame"], slot(s)))
        for rec in bundle["update"]
        if not rec["early"]
        for i, s in rec["assigned"].items()
    }
    arms["forward"] = project(
        samples,
        restricted,
        meta["summary"],
        {f.id: paths[f.first.slot] for f in restricted},
        old,
    )
    arms["delivered"] = {"frames": delivered, "summary": meta["summary"]}
    return {
        "arms": arms,
        "solutions": result,
        "factors": factors,
        "counts": counts,
        "fragments": [[r.slot for r in f.rows] for f in free],
        "detections": len(by_id),
        "rejected": sum(
            len(r["unassigned"]) for r in bundle["update"] if not r["early"]
        ),
        "unselected_forward": len(by_id) - len(paths),
        "solve_s": monotonic() - start,
    }
