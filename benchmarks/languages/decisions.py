"""Replay recorded S1 output in both implementations without another model call."""

from collections import Counter
from dataclasses import asdict
from math import dist

from web.field import window_labels

from .reference import original


def compare_positions(frames):
    def by_slot(frame):
        slots, seen = {}, Counter()
        for r in frame["robots"]:
            # Use occurrence numbers as in gt_scoring.replay_from_meta.
            if not r.get("field_pos"):
                continue
            seen[r["slot"]] += 1
            slots[r["slot"], seen[r["slot"]]] = r["field_pos"]
        return slots

    distances = []
    unpaired = 0
    for pair in zip(*frames, strict=True):
        a, b = map(by_slot, pair)
        for key in a.keys() | b.keys():
            if a.get(key) and b.get(key):
                distances.append(dist(a[key], b[key]))
            elif a.get(key) or b.get(key):
                unpaired += 1
    return {
        "pairs": len(distances),
        "unpaired": unpaired,
        "max_delta_m": max(distances, default=None),
    }


def check_reader(a, b, fps, roster):
    """Check saved votes and final coordinates independently.

    The scorer edits positions after window labelling. A new window cut from
    those positions need not have the same samples as a live digit request.
    """
    reference = original("window_labels")
    cache = a["summary"]["window_labels_digit_calls"]
    if cache != b["summary"]["window_labels_digit_calls"]:
        return {"same_digit_cache": False}
    if set(cache["roster"]) != set(roster) or set(cache["sources"].values()) != {"s1"}:
        raise ValueError("Expected local S1 samples against the event roster")
    calls = cache["calls"]
    if not calls or len(calls) != a["summary"]["window_labels"]["windows"]:
        raise ValueError("Missing live digit calls")
    names = {}
    for wid, votes in calls.items():
        ref = reference.digit_decision(votes, cache["roster"])
        actual = window_labels.digit_decision(votes, cache["roster"])
        if actual != ref:
            raise AssertionError(f"Different digit decision for window {wid}")
        if actual:
            names[wid] = actual
    # Verify the downstream deterministic code on both saved tracks with
    # identical simulated lineup decisions including deliberate team conflicts.
    for run in (a, b):
        frames = run["frames"]
        ref = reference.build_windows(frames, fps)
        test = window_labels.build_windows(frames, fps)
        if list(map(asdict, ref)) != list(map(asdict, test)):
            raise AssertionError("Different windows from the same final positions")
        evidence = {
            w.wid: (cache["roster"][w.wid % 6], window_labels.RANK_LINEUP, 0.91)
            for w in ref
            if w.wid % 5 in (1, 3)
        }
        x, xc = reference.assemble_labels(ref, evidence)
        y, yc = window_labels.assemble_labels(test, evidence)
        if x != y or xc != yc:
            raise AssertionError("Different assignment for fixed evidence")
        fx = reference.fill_runs(frames, ref, x, fps)
        fy = window_labels.fill_runs(frames, test, y, fps)
        if fx != fy or x != y:
            raise AssertionError("Different propagation for fixed evidence")
    return {
        "same_digit_cache": True,
        "live_windows": len(calls),
        "same_digit_decisions": True,
        "named": len(names),
        "synthetic_lineup_on_saved_tracks_matched": True,
    }
