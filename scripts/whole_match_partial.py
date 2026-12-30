"""Offline, roster-blind alignment of partial PARSeq strings on continuous detections."""

from collections import Counter
from itertools import combinations

import numpy as np


def aligned(samples, stats):
    """Unique shortest order-preserving alignment. No digits inserted from a roster."""
    if len(samples) < 3 or len({f for f, _, _ in samples}) != len(samples):
        return None
    texts = {s for _, s, _ in samples}
    if len(texts) < 2 or min(map(len, texts)) < 2 or max(map(len, texts)) > 5:
        return None
    stats["partial_windows"] += 1

    # Each extension consumes a currently observed digit. Bounds keep the search tiny.
    def extend(suffixes, prefix):
        if not suffixes:
            yield prefix
        elif len(prefix) + max(map(len, suffixes)) <= 5:
            for ch in sorted({s[0] for s in suffixes}):
                yield from extend(
                    {s.removeprefix(ch) for s in suffixes} - {""}, prefix + ch
                )

    candidates = sorted(extend(texts, ""), key=len)
    if not candidates or (
        len(candidates) > 1 and len(candidates[0]) == len(candidates[1])
    ):
        stats["incompatible_or_tied"] += 1
        return None
    number = candidates[0]
    if len(number) < 3 or number.startswith("0"):
        return None
    # A repeated digit with ambiguous placement cannot count in two columns.
    votes = [[] for _ in number]
    for _, s, p in samples:
        if p[len(s), 0] < 0.5:
            stats["weak_end"] += 1
            return None
        ways = [
            idx
            for idx in combinations(range(len(number)), len(s))
            if "".join(number[j] for j in idx) == s
        ]
        for i, col in enumerate(zip(*ways, strict=True)):
            if len(set(col)) == 1:
                prob = float(p[i, int(s[i]) + 1])
                if prob >= 0.70:
                    votes[col[0]].append(prob)
    if min(map(len, votes)) < 2:
        stats["missing_independent_digits"] += 1
        return None
    stats["supported_strings"] += 1
    return number, round(min(float(np.mean(v)) for v in votes), 5)


def run(base, meta, trace, roster, fps, projected, packet, tokens):
    from scripts import whole_match_digits as digits

    stats = Counter()
    result = digits.recover(
        base,
        meta,
        trace,
        roster,
        fps,
        projected,
        packet,
        tokens,
        decoder=lambda samples: aligned(samples, stats),
    )
    result["partial"] = dict(result["digits"], **stats)
    result["digits"] = base["digits"]
    result["partial_candidates"] = result.pop("digit_candidates")
    result["digit_candidates"] = base["digit_candidates"]
    for t, info in result["participation"]["teams"].items():
        info["partial_measurements"] = info["digit_measurements"]
        info["digit_measurements"] = base["participation"]["teams"][t][
            "digit_measurements"
        ]
    return result
