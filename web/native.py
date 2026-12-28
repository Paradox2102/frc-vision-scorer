"""Blood scorer ABI. This branch requires the native scorer. Use the original branch for Python."""

import ctypes as c
import os
import hashlib
from collections import Counter
from contextvars import ContextVar
from functools import cache
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[1] / ".parallax-dev/blood/scorer.so"
ENGINE = "blood"
if os.getenv("PARALLAX_ENGINE", ENGINE) != ENGINE:
    raise ValueError("The Blood branch requires PARALLAX_ENGINE=blood")
_calls = ContextVar("blood_calls", default=None)


def begin():
    _calls.set(Counter())


def report():
    return {"name": ENGINE, "sha256": _digest, "calls": dict(_calls.get() or {})}


def _record(name, ok):
    trap = _lib.blood_last_trap_code()
    calls = _calls.get()
    if calls is not None:
        calls["errors" if trap or ok != 1 else name] += 1
    if trap or ok != 1:
        raise RuntimeError(f"Blood {name}: status={ok} trap={trap}")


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


if not LIBRARY.is_file():
    raise RuntimeError(
        "Run bash web/blood/build.sh before starting with PARALLAX_ENGINE=blood"
    )
_digest = hashlib.sha256(LIBRARY.read_bytes()).hexdigest()
_lib = c.CDLL(str(LIBRARY))
_lib.blood_last_trap_code.argtypes = []
_lib.blood_last_trap_code.restype = c.c_int32
_lib.read_decision.argtypes = [c.POINTER(Query)]
_lib.read_decision.restype = Decision
_slice = [c.c_void_p, c.c_size_t]
_lib.px_solve.argtypes = (
    _slice * 3 + [c.c_double, c.c_uint64, c.c_uint32, c.c_double] + _slice * 2
)
_lib.px_solve.restype = c.c_uint32


@cache
def _bind(name):
    fn = getattr(_lib, "px_" + name)
    fn.argtypes = [c.POINTER(c.c_double), c.c_size_t] * 2
    fn.restype = c.c_uint32
    return fn


def call(name, values, size=1):
    data = (c.c_double * len(values))(*values)
    out = (c.c_double * size)()
    ok = _bind(name)(data, len(data), out, size)
    _record(name, ok)
    return out[:]


def read(
    now,
    last,
    success,
    until,
    confidence,
    cfg,
    confirmed,
    immediate,
    failed,
    moved,
    count,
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
    result = _lib.read_decision(c.byref(q))
    _record("read_decision", result.reason in REASONS)
    return bool(result.due), REASONS[result.reason], result.priority, bool(result.audit)


def paths(links, scores, restart, *, resolve=False):
    import numpy as np

    if not links:
        if len(scores):
            raise ValueError("Missing observation windows")
        return np.zeros(scores.shape, bool), np.zeros(scores.shape, float)
    windows = np.array([(lo, b) for lo, a, b, cost in links], dtype=np.uint64)
    costs = np.concatenate([cost.ravel() for lo, a, b, cost in links], dtype=np.float64)
    scores = np.require(scores, dtype=np.float64, requirements=["C", "A"])
    chosen = np.zeros(scores.shape, np.uint8)
    total = np.zeros(scores.shape, np.float64)
    ok = _lib.px_solve(
        windows.ctypes.data,
        windows.size,
        costs.ctypes.data,
        costs.size,
        scores.ctypes.data,
        scores.size,
        restart,
        scores.shape[1],
        resolve,
        -np.inf,
        chosen.ctypes.data,
        chosen.size,
        total.ctypes.data,
        total.size,
    )
    _record("optimize" if resolve else "best_paths", ok)
    return chosen.view(np.bool_), total


def schedule(ranges, stride):
    if not ranges:
        return []
    n = sum(len(range(lo, hi + 1, stride)) for lo, hi in ranges)
    return list(
        map(int, call("schedule", [stride, *(x for pair in ranges for x in pair)], n))
    )


def finalization(confirm, trace):
    return list(map(int, call("finalize", [bool(confirm), bool(trace)], 7)))


def job_action(job, command=0, *, acquired=True, connected=True):
    """Poll or update a single job. The ASGI thread retains ownership of I/O."""
    terminal = job.status in ("completed", "error")
    stopped = bool(getattr(job, "_stopped", False))
    paused = bool(getattr(job, "_paused", False))
    action, stopped, paused = call(
        "job", [command, terminal, stopped, paused, acquired, connected], 3
    )
    if command and action != 5:
        job._stopped, job._paused = bool(stopped), bool(paused)
    return int(action)
