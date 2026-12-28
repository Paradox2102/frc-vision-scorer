"""Batch one scouting calculation over a whole track. No model runtime required."""

import ctypes
from functools import cache
from pathlib import Path

import numpy as np

LIBRARY = Path(__file__).resolve().parents[2] / ".parallax-dev/blood/scouting.so"


@cache
def _library():
    if not LIBRARY.is_file():
        raise RuntimeError("Build the scouting library with bash web/blood/build.sh")
    lib = ctypes.CDLL(str(LIBRARY))
    lib.blood_last_trap_code.argtypes = []
    lib.blood_last_trap_code.restype = ctypes.c_int32
    return lib


@cache
def _function(name):
    fn = getattr(_library(), "px_" + name)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t] * 2
    fn.restype = ctypes.c_uint32
    return fn


def batch(name, settings, columns, count):
    rows = np.column_stack(columns)
    data = np.empty(len(settings) + rows.size, dtype=np.float64)
    data[: len(settings)] = settings
    data[len(settings) :] = rows.ravel()
    out = np.zeros(count, dtype=np.float64)
    ok = _function(name)(data.ctypes.data, data.size, out.ctypes.data, out.size)
    trap = _library().blood_last_trap_code()
    if trap or ok != 1:
        raise RuntimeError(f"Blood scouting {name}: status={ok} trap={trap}")
    return out
