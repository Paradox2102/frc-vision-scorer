"""Replay one fixed fusion trace with and without third-robot slot recovery.

Positions here are the tracker's live, unshifted outputs. Final identity and
position scores require a real job. Occlusion flags come from the logged run.
"""

import argparse
import json
from pathlib import Path

from scripts import replay_field_tracker as replay
from web.field.ground_truth import list_gt
from web.field.gt_scoring import replay_from_meta, score_match


def paired(trace, meta, docs, match, fingerprint, recorded):
    cfg = replay.trace_tracker_cfg(trace)
    if (
        not cfg
        or not docs
        or any(d["video"]["fingerprint"] != fingerprint for d in docs)
    ):
        raise ValueError("Need recorded tracker settings and matching annotations")
    if cfg["alliance_by_territory"]:
        raise ValueError("Recovery applies to territory-free tracking only")
    result = {}
    for key, enabled in [("off", False), ("on", True)]:
        tracker = replay.make_tracker(**{**cfg, "color_slot_recovery": enabled})
        frames = replay.replay(trace, tracker, replay.occlusion_traced(trace))
        if key == recorded:
            result["fidelity"] = replay.fidelity(trace, frames)
        raw = {
            "summary": meta["summary"],
            "frames": [
                {
                    "frame_num": r.frame,
                    "robots": [
                        {"slot": replay.LABELS[t.slot_id], "field_pos": t.pos}
                        for t in r.tracks
                    ],
                }
                for r in frames
            ],
        }
        rt = replay_from_meta(
            raw, src_fps=docs[0]["video"]["fps"], fingerprint=fingerprint
        )
        scored = score_match(
            docs,
            rt,
            match_key=match,
            details=True,
            match_radius_m=1.0,
            eval_step_s=0.25,
        )
        counts = {}
        for robot in scored["robots"]:
            samples = [
                s
                for s in robot["samples"]
                if s["processed"] and s["state"] == "visible"
            ]
            counts[robot["team"]] = [
                sum(s["slot"] is not None for s in samples),
                len(samples),
            ]
        h = scored["headline"]
        if sum(v[1] for v in counts.values()) != h["n_processed"]:
            raise ValueError("Scoring denominator mismatch")
        events = [
            (r.frame, e["slot_id"])
            for r in frames
            for e in r.slot_events
            if e["event"] == "color_recovery"
        ]
        result[key] = {
            "tracked": h["coverage"],
            "samples": h["n_processed"],
            "counts": counts,
            "events": events,
        }
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "run",
        type=Path,
        help="Folder with trace.json, input.json and meta.json from the same job",
    )
    ap.add_argument(
        "--reference", type=Path, help="Override ground truth root for MantaSim"
    )
    ap.add_argument(
        "--recorded",
        choices=["off", "on"],
        help="Override for isolated builds without a recorded flag",
    )
    args = ap.parse_args()
    trace = replay.load_trace(args.run / "trace.json")
    cfg = replay.trace_tracker_cfg(trace)
    recorded = args.recorded or ("on" if cfg.get("color_slot_recovery") else "off")
    inp = json.loads((args.run / "input.json").read_text())
    meta = json.loads((args.run / "meta.json").read_text())
    match = inp["match"]
    refs = list_gt(match, args.reference) if args.reference else list_gt(match)
    docs = [d for d in refs if d.get("keyframes")]
    print(json.dumps(paired(trace, meta, docs, match, inp["fingerprint"], recorded)))


if __name__ == "__main__":
    main()
