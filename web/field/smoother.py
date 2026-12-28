"""Offline RTS smoother over FieldTracker measurement history.

The live tracker (web/field/tracker.py) is a causal constant-velocity Kalman
filter with display-oriented coasting hacks (velocity decay while missed).
Match jobs are offline, so exported 2D paths can do better: re-run an exact
forward CV-KF over each recorded track segment — same F/Q/R as the live _KF,
same per-measurement r_scale (corner-only inflation, over-speed downweight),
but no decay — then a Rauch-Tung-Striebel backward pass. Occlusion gaps become
two-sided interpolations instead of coast-and-stall. The causal estimates
still drive the live HUD and every tracking decision; this module only feeds
the exported path rewrite (apply_smoothed_paths), gated on the rts_smooth
knob."""
from __future__ import annotations

from web import native

Q_ACCEL = 2.0   # matches _KF q
R_MEAS = 0.05   # matches _KF r


def rts_smooth_segment(records, q=Q_ACCEL, r=R_MEAS):
    """Forward filter + RTS backward over one track segment.

    Output covers the seed through the LAST measured record; trailing
    coast-only records are dropped (no future measurement to smooth against —
    the causal path already covers that display case)."""
    if not records:
        return []
    measured = [i for i, rec in enumerate(records) if rec["z"] is not None]
    if not measured:
        # Defensive: producer invariant guarantees the seed record carries z,
        # but an all-coast segment has nothing to smooth against.
        return []
    last = measured[-1]
    values = [q, r]
    for i, rec in enumerate(records[:last+1]):
        scale = rec.get("r_scale")
        z = rec["z"]
        values.extend([rec["dt"] if i else 0, z is not None, *(z if z is not None else (0, 0)),
                       1 if scale is None else scale])
    result = native.call("smooth", values, 4 * (last + 1))
    return [{
        "frame_num": rec["frame_num"],
        "pos": tuple(result[4*i:4*i+2]),
        "vel": tuple(result[4*i+2:4*i+4]),
        "measured": rec["z"] is not None,
        "corner_only": bool(rec.get("corner_only", False)),
    } for i, rec in enumerate(records[:last+1])]


def smooth_history(history, q=Q_ACCEL, r=R_MEAS):
    """slot_id -> {frame_num -> {pos, measured, corner_only}} over all segments."""
    out: dict[int, dict[int, dict]] = {}
    for slot_id, segments in (history or {}).items():
        frames = out.setdefault(slot_id, {})
        for seg in segments:
            for o in rts_smooth_segment(seg, q=q, r=r):
                if o["frame_num"] is None:
                    continue
                frames[int(o["frame_num"])] = {
                    "pos": o["pos"],
                    "measured": o["measured"],
                    "corner_only": o["corner_only"],
                }
    return out


def apply_smoothed_paths(paths, smoothed, label_for_slot, fps):
    """Rewrite exported autonomous_paths in place with smoothed positions.

    Existing samples get their field_pos replaced; smoothed frames strictly
    inside a label's existing frame range that have no sample (occlusion /
    corner-only stretches, which the export loop skips) are inserted as
    synthetic samples flagged interpolated=True with tracker_prob / det_conf
    None, so
    downstream consumers can tell inference from measurement. Returns
    {label: (n_replaced, n_inserted)} for the job log."""
    stats: dict[str, tuple[int, int]] = {}
    fps = float(fps) if fps else 1.0
    for slot_id, frames in (smoothed or {}).items():
        label = label_for_slot(slot_id)
        samples = paths.get(label)
        if not samples:
            continue
        by_frame = {s["frame_num"]: s for s in samples}
        fmin, fmax = min(by_frame), max(by_frame)
        replaced = inserted = 0
        for fn, info in frames.items():
            px = round(float(info["pos"][0]), 4)
            py = round(float(info["pos"][1]), 4)
            s = by_frame.get(fn)
            if s is not None:
                s["field_pos"] = [px, py]
                replaced += 1
            elif fmin < fn < fmax:
                samples.append({
                    "frame_num": fn,
                    "timestamp": round(fn / fps, 4),
                    "field_pos": [px, py],
                    "corner_only": bool(info["corner_only"]),
                    "occluded": None,
                    "tracker_prob": None,
                    "det_conf": None,
                    "interpolated": True,
                })
                inserted += 1
        samples.sort(key=lambda s: s["frame_num"])
        stats[label] = (replaced, inserted)
    return stats
