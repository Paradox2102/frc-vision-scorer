"""Differential checks for attribution, obstruction and season-specific routing."""

from random import Random

import numpy as np

from web.field import score_attribution, zones
from web.scouting import field_rules

from .reference import original


def check_scores(rng, trials):
    old = original("score_attribution")
    old.match13 = original("match13")
    rosters = {"red": ["12", "13", "14"], "blue": ["21", "22", "23"]}
    methods = set()
    for trial in range(trials):
        score = {"red": 0, "blue": 0}
        scores = [(0, dict(score), "auto", None)]
        timeline, events, air = [], [], []
        for i in range(100):
            t = i / 4
            states = {}
            for side, roster in rosters.items():
                for team in [*roster, "unknown_" + side]:
                    if rng.random() < 0.83:
                        continue
                    state = {
                        "alliance": side,
                        "action": rng.choice(["idle"] * 6 + ["passing", "shooting"]),
                        "shoot_score": rng.choice([0, 0, 0, 0.16, 0.36]),
                        "t_lag_s": rng.random(),
                        "x": rng.uniform(1, 15),
                        "y": rng.uniform(1, 7),
                    }
                    if trial % 3:
                        state["has_box"] = rng.random() > 0.42
                    states[team] = state
                if i % 8 == 0:
                    score[side] += rng.randrange(14)
                if trial % 4 and rng.random() < 0.14:
                    events.append(
                        {
                            "t_launch": t,
                            "alliance": side,
                            "hub_bound": True,
                            "kind": "shooting",
                            "mult": rng.choice([1, 2, 4]),
                            "ambiguous": rng.random() < 0.2,
                            "robot": rng.choice([None, *roster]),
                        }
                    )
            if trial % 5:
                air.append((t, {rng.choice(["blue", "red"]): rng.randrange(4)}))
            timeline.append((t, states))
            scores.append(
                (t, dict(score), "auto" if i < 30 else "teleop", 145 - i * 1.3)
            )

        xp = (
            {
                "12": {"auto_xp": 7, "teleop_xp": 35},
                "13": {"teleop_xp": 14},
                "21": {"total_xp": 8},
            }
            if trial % 2
            else {}
        )
        official = [
            None,
            {"red": {"shift2Count": 220, "autoCount": 34}},
            {"blue": {"auto": 27, "teleopCount": 90}},
        ][trial % 3]
        opts = {
            "ball_events": events,
            "air_samples": air,
            "tba_hub_scores": official,
            "match13_xp": xp,
            "alliances": rosters if trial % 7 else None,
        }
        expected = old.attribute_match_points(timeline, scores, **opts)
        actual = score_attribution.attribute_match_points(timeline, scores, **opts)
        for key in expected.keys() | actual.keys():
            if expected.get(key) != actual.get(key):
                raise AssertionError((trial, key, expected.get(key), actual.get(key)))
        methods.update(actual["method_totals"])
        args = "blue", 22, 3, timeline
        kwargs = {"match13_xp": xp}
        a, x = old.attribute_live_increment(*args, **kwargs)
        b, y = score_attribution.attribute_live_increment(*args, **kwargs)
        assert a.keys() == b.keys() and x == y
        np.testing.assert_allclose(
            list(a.values()), [b[k] for k in a], atol=1e-12, rtol=0
        )
    print(
        f"Matched {trials} complete synthetic match reports and live claims across {len(methods)} methods."
    )


def check_routes(rng, trials):
    old = original("field_rules")
    zone_ref = original("zones")
    for trial in range(trials):
        rules = field_rules.auto_rules(2026)
        assert rules is not None
        points = [
            (i * 0.5, rng.uniform(-1, 18), rng.uniform(-1, 9))
            for i in range(trial % 12)
        ]
        a, i, r = old.constrain_auto_path_indexed(points, rules)
        b, j, s = field_rules.constrain_auto_path_indexed(points, rules)
        assert (i, r) == (j, s), (trial, i, r, j, s)
        assert [v[3] for v in a] == [v[3] for v in b]
        np.testing.assert_allclose(
            [v[:3] for v in a], [v[:3] for v in b], atol=1e-9, rtol=0
        )
        for _, x, y in points:
            args = (x, y), rules.obstacles
            assert zone_ref.point_in_zones(*args) == zones.point_in_zones(*args)
    print(
        f"Matched {trials} constrained paths, including detours, source indices and start checks."
    )


if __name__ == "__main__":
    check_scores(Random(42), 100)
    check_routes(Random(70), 100)
