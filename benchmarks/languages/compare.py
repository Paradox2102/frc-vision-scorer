"""Check one native bumper-read policy against the unmodified Python scorer."""

import argparse
import ctypes as c
import itertools
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from .reference import original

_reference = original("identity_confidence")
ConfidenceConfig = _reference.ConfidenceConfig
ReadDecision = _reference.ReadDecision
decide_vlm_read = _reference.decide_vlm_read

# A zero return must never silently mean "not due".
REASONS = {
    1: "immediate_read_requested",
    2: "backed_off",
    3: "no_new_view",
    4: "audit_due",
    5: "audit_not_due",
    6: "unconfirmed_retry",
    7: "unconfirmed_not_due",
}


class Query(c.Structure):
    _fields_ = [
        (key, c.c_double)
        for key in [
            "now",
            "last",
            "success",
            "until",
            "confidence",
            "audit",
            "wait",
            "fast",
            "medium",
            "slow",
        ]
    ] + [
        (key, c.c_uint32)
        for key in ["confirmed", "immediate", "failed", "moved", "gate", "count"]
    ]


class Decision(c.Structure):
    _fields_ = [
        ("priority", c.c_double),
        ("reason", c.c_uint32),
        ("due", c.c_uint32),
        ("audit", c.c_uint32),
    ]


def bind(path):
    library = c.CDLL(str(path.resolve()))
    native = library.read_decision
    native.argtypes = [c.POINTER(Query)]
    native.restype = Decision
    trap = getattr(library, "blood_last_trap_code", None)
    if trap is not None:
        trap.argtypes = []
        trap.restype = c.c_int32

    def decide(
        confirmed,
        confidence,
        last,
        success,
        until,
        immediate,
        now,
        count,
        cfg,
        failed,
        moved,
    ):
        q = Query(
            now,
            last,
            success,
            until,
            confidence,
            cfg.audit_floor_seconds,
            cfg.novelty_skip_max_sec,
            cfg.unconfirmed_fast_interval_sec,
            cfg.unconfirmed_med_interval_sec,
            cfg.unconfirmed_slow_interval_sec,
            confirmed,
            immediate,
            failed,
            moved,
            cfg.novelty_gate_enabled,
            count,
        )
        result = native(c.byref(q))
        if trap is not None and (code := trap()):
            raise RuntimeError(f"Blood trap {code}")
        if result.due > 1 or result.audit > 1:
            raise ValueError("Invalid decision flags")
        return ReadDecision(
            bool(result.due),
            REASONS[result.reason],
            result.priority,
            bool(result.audit),
        )

    return decide


def cases():
    # Fix all inputs used by the policy, including environment-derived defaults.
    for gate, intervals in itertools.product(
        [False, True], [(30, 8, 0.75, 1.25, 2), (15, 4, 0.5, 1, 1.5)]
    ):
        audit, wait, fast, medium, slow = intervals
        cfg = ConfidenceConfig(
            novelty_gate_enabled=gate,
            audit_floor_seconds=audit,
            novelty_skip_max_sec=wait,
            unconfirmed_fast_interval_sec=fast,
            unconfirmed_med_interval_sec=medium,
            unconfirmed_slow_interval_sec=slow,
        )
        # Quarter seconds make equality at each deadline exact in binary64.
        ages = sorted({t + offset for t in intervals for offset in (-0.25, 0, 0.25)})
        for (
            confirmed,
            immediate,
            failed,
            moved,
        ), confidence, count, age, backoff in itertools.product(
            itertools.product([False, True], repeat=4),
            [0.0, 0.399, 0.4, 0.699, 0.7, 1.0],
            [0, 1, 2, 3, 4, 6],
            ages,
            [-0.25, 0, 0.25],
        ):
            # A failed read can be more recent than the last successful one.
            now = 100.0
            last = now - age
            success = last - (2.0 if failed else 0.0)
            yield (
                confirmed,
                confidence,
                last,
                success,
                now + backoff,
                immediate,
                now,
                count,
                cfg,
                failed,
                moved,
            )


def compare(native, inputs):
    counts = Counter()
    for args in inputs:
        expected, actual = decide_vlm_read(*args), native(*args)
        if (
            actual.due != expected.due
            or actual.reason != expected.reason
            or actual.is_audit != expected.is_audit
            or not isclose(actual.priority, expected.priority, rel_tol=0, abs_tol=1e-12)
        ):
            raise AssertionError(f"{args!r}\nPython {expected!r}\nNative {actual!r}")
        counts[expected.reason] += 1
    if set(counts) != set(REASONS.values()):
        raise AssertionError(f"Incomplete branch coverage {counts}")
    print(f"Matched {counts.total():,} cases across {len(counts)} reasons.")


def time_calls(native, inputs):
    # Prebuilt Python arguments. Include packing and returning a ReadDecision.
    times = {"Python": [], "Native via ctypes": []}
    methods = [("Python", decide_vlm_read), ("Native via ctypes", native)]
    for _ in range(8):
        for name, decide in methods:
            start = perf_counter_ns()
            for args in inputs:
                decide(*args)
            times[name].append((perf_counter_ns() - start) / len(inputs) / 1000)
        methods.reverse()
    for name, values in times.items():
        print(
            f"{name} median {median(values):.3f} us/call, "
            f"range {min(values):.3f} to {max(values):.3f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument(
        "--time", action="store_true", help="also time scalar Python calls"
    )
    options = parser.parse_args()
    policy, inputs = bind(options.library), list(cases())
    compare(policy, inputs)
    if options.time:
        time_calls(policy, inputs)
