"""Which robot scored each ball: match the balls on the scoreboard to the balls that left the robots.

Every scored ball needs a launched one some seconds before it, and a launched ball pays for one point only. So no robot can
score more than it shot. Points without a ball behind them stay uncredited. Fouls and climbs also raise the score, in
jumps of 5 to 30, and are taken out first (four fouls gave blue 60 points in 2026cur qualification 84).
"""

from math import lgamma

import numpy as np

FOULS = {5: 0.004, 15: 0.01}  # points that are no balls, and how often a gain hides one. 15 is a climb in auto too
CLIMBS = {10: 0.004, 20: 0.002, 30: 0.002}  # only at the end of the match
USUAL = 26  # ticks from leaving the robot to showing on a real broadcast's scoreboard
WIDTH = 6.0  # ticks, one standard deviation around it
ACCURACY = 0.8  # before a robot has shown its own
WEIGHT = 15  # shots that belief counts for


def kernel(delay):
    """Chance that a ball launched now shows on the scoreboard k ticks later."""
    k = np.arange(80)
    p = np.exp(-0.5 * ((k - delay) / WIDTH) ** 2) + 0.01 * (k <= 60)
    return p / p.sum()


def later(x, k):
    """What was launched, seen through the delay."""
    return np.convolve(x, k)[:len(x)]


def sooner(x, k):
    """The other way round: for every launch, what the scoreboard showed after it."""
    return np.convolve(x[::-1], k)[:len(x)][::-1]


def find_delay(shots, gains):
    """The delay in ticks that fits this recording best. ``shots`` and ``gains`` are [sides, ticks]."""
    if shots.sum() < 60 or gains.sum() < 40:
        return USUAL
    small = np.minimum(gains, 12)  # one foul must not decide
    best, found = -1.0, USUAL
    for delay in range(6, 46):
        seen = np.stack([later(s, kernel(delay)) for s in shots])
        a, b = seen - seen.mean(1, keepdims=True), small - small.mean(1, keepdims=True)
        fit = float((a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum() + 1e-9))
        if fit > best:
            best, found = fit, delay
    return found


def _log_chance(n, mean):
    """Log probability of n balls where ``mean`` were expected, with room for the estimate being off."""
    r = 1 / (0.45 ** 2 + 1 / (mean + 0.5))  # negative binomial
    m = mean + 0.3
    return lgamma(n + r) - lgamma(r) - lgamma(n + 1) + r * np.log(r / (r + m)) + n * np.log(m / (r + m))


def balls_only(gain, expected, ending=None):
    """(gains without fouls and climbs, [(tick, points)] taken out). ``expected`` is the balls that should arrive per tick,
    ``ending`` [ticks] whether robots can be climbing."""
    gain, out, since = gain.astype(float).copy(), [], 0
    run = np.cumsum(np.r_[0, expected])
    for i in np.flatnonzero(gain > 0):
        fresh = max(since, i - 14)  # balls due earlier would mostly have shown by now, unless the score was unreadable
        mean = run[i + 1] - run[fresh] + 0.3 * (run[fresh] - run[since])
        since = i + 1
        n = int(round(gain[i]))
        jumps = {**FOULS, **CLIMBS} if ending is not None and ending[i] else FOULS
        choice = max(((_log_chance(n - j, mean) + np.log(p), j) for j, p in jumps.items() if j <= n), default=(-np.inf, 0))
        if choice[0] > _log_chance(n, mean):
            gain[i] -= choice[1]
            out.append((int(i), choice[1]))
    return gain, out


def match(shots, gain, k, rounds=30):
    """[robots, ticks of the scoreboard] balls credited. ``shots`` [robots, ticks] launched, ``gain`` [ticks] scored."""
    share = np.full(len(shots), ACCURACY)
    total = shots.sum(1)
    for _ in range(4):  # a robot that explains more of the points is the better shooter
        left = np.ones_like(shots)
        for _ in range(rounds):
            ready = np.stack([later(a * v * s, k) for a, v, s in zip(share, left, shots, strict=True)])
            wanted = np.where(ready.sum(0) > 1e-6, gain / np.maximum(ready.sum(0), 1e-6), 0)
            used = share[:, None] * sooner(wanted, k)  # balls paid out per ball launched
            left = np.minimum(1.0, 1 / np.maximum(used, 1e-9))
        ready = np.stack([later(a * v * s, k) for a, v, s in zip(share, left, shots, strict=True)])
        # Where the launched balls do not suffice, the scoreboard keeps the rest uncredited.
        used = share[:, None] * left * sooner(wanted, k)
        over = np.maximum(1.0, used.max(0))
        wanted = wanted / np.maximum(1.0, later(over - 1, k) + 1)
        given = ready * wanted
        given *= np.minimum(1, gain / np.maximum(given.sum(0), 1e-9))
        given *= np.minimum(1, total / np.maximum(given.sum(1), 1e-9))[:, None]
        share = np.clip((given.sum(1) + WEIGHT * ACCURACY) / (total + WEIGHT), 0.05, 1.0)
    return given


def open_hubs(left, gains):
    """{side: [ticks] whether its hub counted balls}, or None when the score does not show the 2026 pattern.

    After the first ten seconds of teleop the hubs take turns for four shifts of 25 seconds, until the last 30 seconds.
    ``left`` is the seconds left in teleop per tick, NaN outside it. Who starts shows in the points."""
    left = np.asarray(left, float)
    shift = np.where((left <= 130) & (left > 30), (130 - left) // 25, -1)
    late = np.where(shift >= 0, (130 - left) % 25, 0)  # balls thrown before the change still arrive for a while
    options = []
    for first, second in (("red", "blue"), ("blue", "red")):
        closed = {first: shift % 2 == 1, second: (shift >= 0) & (shift % 2 == 0)}
        wrong = sum(float(np.minimum(gains[s], 12)[c & (late > 6)].sum()) for s, c in closed.items())
        options.append((wrong, closed))
    options.sort(key=lambda o: o[0])
    if (shift >= 0).sum() < 300 or options[1][0] < 30 or options[0][0] > 0.25 * options[1][0]:
        return None
    return {s: ~c | (late < 3) for s, c in options[0][1].items()}


def credit(rates, scores, roster, left=None, balls=None):
    """Share an alliance's points among its robots. ``left``: see ``open_hubs``. ``balls`` [{red, blue}] is the ball
    counter of the picture. With it nothing has to be guessed about fouls and climbs.

    ``rates`` {team: [ticks] balls launched at the own hub}, ``scores`` [{red, blue}] per tick. Returns {side: {teams,
    given [robots, ticks], gain, other [(tick, points)], uncredited}} and the delay in ticks."""
    teams = {side: [t for t in rates if roster[t] == side] for side in ("red", "blue")}
    shots = {side: np.stack([np.nan_to_num(rates[t]) for t in teams[side]]) if teams[side] else np.zeros((0, len(scores))) for side in teams}
    gains = {}
    for side in teams:
        score = np.maximum.accumulate(np.array([s.get(side) or 0 for s in (balls or scores)], float))
        gains[side] = np.diff(score, prepend=score[:1])
    hubs = open_hubs(left, gains) if left is not None else None
    if hubs is not None:  # a ball into a closed hub scores nothing
        shots = {side: shots[side] * hubs[side] for side in teams}
    delay = find_delay(np.stack([shots[s].sum(0) for s in teams]), np.stack([gains[s] for s in teams]))
    k, out, ending = kernel(delay), {}, None
    if left is not None:
        left = np.asarray(left, float)
        ending = left < 35
        if ending.any():
            ending |= np.arange(len(left)) > np.flatnonzero(ending)[0]  # and after the buzzer
    for side in teams:
        expected = ACCURACY * later(shots[side].sum(0), k)
        gain, other = (gains[side], []) if balls else balls_only(gains[side], expected, ending)
        given = match(shots[side], gain, k) if len(shots[side]) else np.zeros((0, len(gain)))
        out[side] = {"teams": teams[side], "given": given, "gain": gain, "other": other, "uncredited": float(gain.sum() - given.sum())}
    return out, delay
