"""Pure Blood policies over JSON records. The caller owns both buffers."""

import ctypes as c
import json
from functools import cache
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[1] / ".parallax-dev/blood/domain.so"


@cache
def _library():
    if not LIBRARY.is_file():
        raise RuntimeError("Build the Blood libraries with bash web/blood/build.sh")
    lib = c.CDLL(str(LIBRARY))
    lib.blood_last_trap_code.argtypes = []
    lib.blood_last_trap_code.restype = c.c_int32
    return lib


@cache
def _function(name):
    fn = getattr(_library(), "px_" + name)
    fn.argtypes = [c.c_void_p, c.c_size_t] * 2
    fn.restype = c.c_uint64
    return fn


def call(name, record):
    """JSON payloads are length-delimited. Native calls cannot retain Python objects."""
    fn = _function(name)
    data = json.dumps(
        record, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()
    size = max(512, len(data))
    for _ in range(2):
        buf = c.create_string_buffer(size)
        n = fn(data, len(data), buf, size)
        trap = _library().blood_last_trap_code()
        if trap or n == 0:
            raise ValueError(f"Blood policy {name} rejected input (trap {trap})")
        if n <= size:
            return json.loads(buf[:n])
        size = n
    raise RuntimeError(f"Blood policy {name} changed response size during retry")
