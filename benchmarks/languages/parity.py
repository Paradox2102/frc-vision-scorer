"""Compare the complete assignment optimizer, volley extraction and smoothing with the base revision."""

import numpy as np

from web import native
from web.field import fuel_launch, smoother
from web.field.hindsight import whole_match

from .reference import original


def check_optimizer(rng):
    old = original("hindsight.whole_match")
    for _ in range(40):
        frames = rng.integers(1, 6, size=45)
        times = np.repeat(np.arange(len(frames)), frames) * 0.1
        xy = rng.uniform(0, 4, size=(len(times), 2))
        offsets = np.r_[0, frames.cumsum()]
        reward = rng.normal(0.15, 1, (len(times), rng.integers(2, 7)))
        args = times, xy, offsets, reward
        np.testing.assert_array_equal(old.optimize(*args), whole_match.optimize(*args))
    print("Matched 40 optimizations including conflict resolution.")


def check_volleys(rng):
    old = original("fuel_launch")
    for trial in range(100):
        timeline = []
        for i in range(150):
            row = {
                "action": rng.choice(
                    ["shooting", "passing", "idle"], p=[0.7, 0.2, 0.1]
                ),
                "alliance": "red",
                "x": rng.uniform(0, 15),
                "y": rng.uniform(0, 8),
                "target": [3.8, 5, 2],
                "t_lag_s": rng.uniform(0, 0.5),
                "shoot_score": rng.uniform(),
                "pass_score": rng.uniform(),
            }
            timeline.append((i / 10, {"red": row}))
        if old.extract_volleys(timeline) != fuel_launch.extract_volleys(timeline):
            raise AssertionError(f"Volley mismatch on sequence {trial}")
    print("Matched 100 volley sequences.")


def check_smoothing(rng):
    old = original("smoother")

    def run(module, rows):
        return [r["pos"] + r["vel"] for r in module.rts_smooth_segment(rows)]

    for _ in range(100):
        rows = [
            {
                "frame_num": i,
                "dt": rng.uniform(0.05, 0.4),
                "z": rng.uniform(0, 8, 2) if not i or rng.random() > 0.4 else None,
                "r_scale": rng.uniform(0.1, 4),
            }
            for i in range(80)
        ]
        np.testing.assert_allclose(
            run(old, rows), run(smoother, rows), atol=1e-9, rtol=0
        )
    print("Matched positions and velocities in 100 smoothing sequences to 1e-9.")


if __name__ == "__main__":
    native.begin()
    rng = np.random.default_rng(3)
    check_optimizer(rng)
    check_volleys(rng)
    check_smoothing(rng)
    if native.report()["calls"] != {"optimize": 40, "volleys": 100, "smooth": 100}:
        raise AssertionError("Expected one Blood call per input sequence")
