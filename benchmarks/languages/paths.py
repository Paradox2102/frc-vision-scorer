"""Compare one six-team whole-match path pass on generated graphs."""

import argparse
import ctypes as c
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from .reference import original

_reference = original("hindsight.whole_match")
RESTART, best_paths, graph = _reference.RESTART, _reference.best_paths, _reference.graph


def fixture(seed, frames):
    rng = np.random.default_rng(seed)
    # Six moving robots sampled at 10 Hz. Drop some observations and
    # occasionally a whole stretch. The score distribution is synthetic.
    steps = rng.normal(0, 0.14, (frames, 6, 2))
    xy = steps.cumsum(axis=0) + rng.uniform([0, 0], [16, 8], (6, 2))
    visible = rng.random((frames, 6)) > 0.15
    visible[0, :] = True
    visible[30:48, :] = False
    times = np.nonzero(visible)[0] / 10
    offsets = np.r_[0, visible.sum(axis=1).cumsum()]
    links = graph(times, xy[visible], offsets)
    scores = rng.normal(0.25, 1.5, (len(times), 6))
    scores[rng.random(scores.shape) < 0.2] = -np.inf
    return links, scores


def bind(path):
    lib = c.CDLL(str(path.resolve()))
    run = lib.best_paths
    pair = [c.c_void_p, c.c_size_t]
    run.argtypes = pair * 3 + [c.c_double] + pair * 2
    run.restype = c.c_uint32
    trap = getattr(lib, "blood_last_trap_code", None)
    if trap is not None:
        trap.argtypes = []
        trap.restype = c.c_int32

    def native(links, scores):
        # Match the arrays from graph() and best_paths(). Flatten once per
        # pass, including this packing cost and both output allocations.
        if scores.ndim != 2 or scores.shape[1] != 6 or not links:
            raise ValueError("Expected non-empty six-team graph")
        windows = np.array([(lo, b) for lo, a, b, cost in links], dtype=np.uint64)
        costs = np.concatenate(
            [cost.ravel() for lo, a, b, cost in links], dtype=np.float64
        )
        scores = np.require(scores, dtype=np.float64, requirements=["C", "A"])
        chosen = np.zeros(scores.shape, np.uint8)
        total = np.zeros(scores.shape, np.float64)
        ok = run(
            windows.ctypes.data,
            windows.size,
            costs.ctypes.data,
            costs.size,
            scores.ctypes.data,
            scores.size,
            RESTART,
            chosen.ctypes.data,
            chosen.size,
            total.ctypes.data,
            total.size,
        )
        if trap is not None and (code := trap()):
            raise RuntimeError(f"Blood trap {code}")
        if ok != 1:
            raise ValueError("Native pass rejected graph")
        return chosen.view(np.bool_), total

    return native


def check(native, links, scores):
    expected = best_paths(links, scores)
    actual = native(links, scores)
    for reference, candidate in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(candidate, reference, strict=True)


def compare(native):
    for seed in range(40):
        check(native, *fixture(seed, [1, 2, 16, 65, 100][seed % 5]))
    # Force equal predecessor costs, no positive paths and unreachable teams.
    links = graph(np.repeat(np.arange(4) / 10, 2), np.zeros((8, 2)), np.arange(0, 9, 2))
    for value in (8.0, 0.0, -np.inf):
        check(native, links, np.full((8, 6), value))
    example = fixture(2102, 600)
    check(native, *example)
    print("Matched chosen paths and all scores on 44 synthetic cases.")
    return example


def time_passes(native, links, scores):
    print(
        f"600 frames, {scores.shape[0]} detections, {sum(x[3].size for x in links)} edge costs"
    )
    methods = [("NumPy", best_paths), ("Native via ctypes", native)]
    times = {key: [] for key, _ in methods}
    for _ in range(20):
        for name, solve in methods:
            start = perf_counter_ns()
            solve(links, scores)
            times[name].append((perf_counter_ns() - start) / 1e6)
        methods.reverse()
    for name, values in times.items():
        print(
            f"{name} median {median(values):.3f} ms/pass, "
            f"range {min(values):.3f} to {max(values):.3f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument(
        "--time", action="store_true", help="also time a 600-frame pass"
    )
    options = parser.parse_args()
    native = bind(options.library)
    example = compare(native)
    if options.time:
        time_passes(native, *example)
