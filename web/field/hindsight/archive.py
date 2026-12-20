"""Read only the archived decisions for which we can verify attribution."""

import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing

from web.field.identity_segments import (
    SegmentParams,
    boundary_rows_from_rejects,
    is_cut,
)
from web.scouting.clock import MatchClock

from .evidence import Assignment, Boundary, Observation, Read, Sample

SLOTS = ("B1", "B2", "B3", "R1", "R2", "R3")


def segments(db, job):
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        rows = con.execute(
            "SELECT slot_label,start_frame,end_frame,team_number,source "
            "FROM match_robot_identity_segment WHERE job_id=? ORDER BY slot,start_frame,id",
            (job,),
        )
        return [Assignment(*row) for row in rows]


def boundaries(path, cfg):
    exact, rejects = [], []
    if path.exists():
        with path.open() as lines:
            for line in lines:
                if '"slot_boundary"' in line or '"identity_reject"' in line:
                    row = json.loads(line)
                    if row.get("type") == "slot_boundary":
                        exact.append(row)
                    elif row.get("type") == "identity_reject":
                        rejects.append(row)
    params = SegmentParams(step_m=cfg.step_m, birth_dist_m=cfg.birth_dist_m)
    cuts = []
    for row in exact or boundary_rows_from_rejects(rejects):
        kinds = set(row["kinds"])
        if kinds & {"birth", "expire"} or is_cut(row, params):
            cuts.append(
                Boundary(row["frame"], SLOTS[row["slot_id"]], "+".join(sorted(kinds)), bool(exact))
            )
    return cuts, "exact" if exact else "reconstructed" if rejects else "missing"


def observations(meta, fps):
    clock = MatchClock(meta["summary"]["periods"])
    rows, samples = [], []
    for i, f in enumerate(meta["frames"]):
        frame = f["frame_num"]
        if f.get("i", i) != i or (samples and samples[-1].frame >= frame):
            raise ValueError("invalid processed index or source time")
        sample = Sample(frame, fps, i, clock.at(frame))
        samples.append(sample)
        for ordinal, r in enumerate(f["robots"]):
            pos = r.get("field_pos")
            if pos is None:
                continue  # Preserved in the scoring arm without a path or label.
            if not pos or len(pos) != 2 or not all(map(math.isfinite, pos)):
                raise ValueError("invalid position")
            rows.append(
                Observation(
                    sample,
                    ordinal,
                    r["slot"],
                    tuple(pos),
                    r.get("state"),
                    tuple(r.get("raw_ids", ())),
                    r.get("view"),
                )
            )
    return samples, rows


def retained(meta, fragments, assignments, roster, cfg):
    """An interval is one vote, even if it summarizes many requests."""
    counts, by_slot = Counter(), defaultdict(list)
    for f in fragments:
        for r in f.rows:
            saved = meta["frames"][r.sample.index]["robots"][r.ordinal]
            by_slot[r.slot].append((r.sample.frame, f.id, saved.get("team_number")))
    reads, previous = [], {}
    for a in sorted(assignments, key=lambda a: (a.slot, a.start, a.end)):
        if a.source not in ("window_digits", "window_lineup"):
            counts["excluded:" + str(a.source)] += 1
            continue
        rows = [(t, i, team) for t, i, team in by_slot[a.slot] if a.start <= t <= a.end]
        if not rows or min(t for t, _, _ in rows) != a.start or max(t for t, _, _ in rows) != a.end:
            counts["missing_bounds"] += 1
        elif len({t for t, _, _ in rows}) != len(rows):
            counts["duplicate_slot"] += 1
        elif a.team not in roster or any(team != a.team for _, _, team in rows):
            counts["conflict"] += 1
        elif len({i for _, i, _ in rows}) > 1:
            counts["ambiguous_cut"] += 1
        else:
            i = rows[0][1]
            ref = f"{a.slot}/{a.start}-{a.end}/{a.source}"
            old = previous.get(a.slot)
            fps = fragments[i].first.sample.fps
            burst = old.burst if old and a.start - old.end <= cfg.burst_s * fps else ref
            weight = cfg.digits if a.source == "window_digits" else cfg.lineup
            read = Read(i, a.team, weight, ref, burst, a.start, a.end, a.source)
            previous[a.slot] = read
            reads.append(read)
            counts["kept:" + a.source] += 1
    return reads, dict(counts)
