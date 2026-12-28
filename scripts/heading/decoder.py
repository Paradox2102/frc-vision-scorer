"""Circular inference for a batch of tracks at 10 Hz. Angles are in radians."""

import numpy as np


def error(estimate, truth, order=1):
    return np.abs(np.angle(np.exp(1j * order * (estimate - truth)))) / order


def nearest_front(axis, direction):
    """Choose the representative of axis mod pi/2 nearest a directed observation."""
    return direction + np.angle(np.exp(4j * (axis - direction))) / 4


def anchored(axis, start):
    """Dead reckon through a sequence of square axes, with one initial front cue."""
    path = np.unwrap(4 * axis) / 4
    return path - path[0] + nearest_front(path[0], start)


def smooth(moments):
    """Infer field yaw offline. Shape (time, robots, 3), orders 1, 2 and 4.

    A symmetric Markov prior allows small steps, fast turns, and rare resets.
    Missing observations have all three moments zero, hence flat likelihood.
    Return a local mean around the strongest mode and a concentration score.
    """
    grid = np.arange(72) * np.pi / 36
    delta = error(grid[:, None], grid)
    narrow = np.exp(-0.5 * (delta / np.deg2rad(3)) ** 2)
    broad = np.exp(-0.5 * (delta / np.deg2rad(22)) ** 2)
    kernel = (
        0.60 * narrow / narrow.sum(0) + 0.39 * broad / broad.sum(0) + 0.01 / len(grid)
    )
    basis = np.exp(-1j * np.outer([1, 2, 4], grid))
    # The fourth moment localizes four equal peaks. Only the first can
    # distinguish opposite sides. Limit the weight of an overconfident crop.
    obs = moments / np.maximum(1, np.abs(moments))
    likelihood = np.exp(((obs * [2.0, 1.5, 4.0]) @ basis).real)
    posterior = np.empty_like(likelihood)
    state = np.ones_like(likelihood[0])
    for t, like in enumerate(likelihood):
        state = like * (state @ kernel)
        state /= state.sum(-1, keepdims=True)
        posterior[t] = state
    state = np.ones_like(state)
    for t in reversed(range(len(likelihood))):
        posterior[t] *= state
        state = (state * likelihood[t]) @ kernel
        state /= state.sum(-1, keepdims=True)
    posterior /= posterior.sum(-1, keepdims=True)
    mode = posterior.argmax(-1)
    local = posterior * (delta[mode] < np.pi / 4)
    estimate = np.angle(local @ np.exp(1j * grid))
    strength = np.abs(posterior @ np.exp(1j * grid))
    return estimate, strength
