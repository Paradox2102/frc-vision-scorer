from types import SimpleNamespace

import numpy as np
import pytest

from scripts.lineup.matched import crab_track, outcomes, summarize, vision_track


def base():
    return SimpleNamespace(
        src_fps=60, ranges=[(0, 60)], auto=(0, 60), fingerprint="test"
    )


def test_external_frames_keep_video_clock_and_missing_positions():
    rows = [
        {
            "frame": n,
            "video_t_s": n / 60,
            "track_id": 0,
            "pos_source": source,
            "x_m": 1,
            "y_m": 2,
            "team": 14,
        }
        for n, source in [(0, 0), (6, 1), (12, 2)]
    ]
    rt = crab_track(rows, base(), True)
    assert rt.frame_nums.tolist() == [0, 6, 12]
    assert np.isnan(rt.xy[1:]).all()
    assert rt.teams[:, 0].tolist() == ["14", None, None]
    assert np.isfinite(crab_track(rows, base(), False).xy).all()
    with pytest.raises(ValueError, match="duplicate"):
        crab_track(rows + rows, base(), False)
    rows[1]["video_t_s"] += 1
    with pytest.raises(ValueError, match="video time"):
        crab_track(rows, base(), False)


def test_vision_source_rate_grades_and_gap_limit():
    states = "dcv-" + "c" * 31
    n = len(states)
    m = {"robots": {"r": {"team": "45"}}}
    f = {
        "tracks_f0": 3,
        "tracks_f1": n + 2,
        "tracks": {
            "r": {
                "x": [1] * n,
                "y": [3] * n,
                "pos_state": states,
                "id_state": "CPU" + "C" * (n - 3),
            }
        },
    }
    paths = vision_track(m, f, base(), False)
    assert paths.frame_nums[:3].tolist() == [6, 8, 10]
    assert paths.teams[:3, 0].tolist() == ["45", "45", None]
    assert np.isfinite(paths.xy[:3]).all()
    assert np.isnan(paths.xy[3:]).all()
    obs = vision_track(m, f, base(), True)
    assert np.isnan(obs.xy[1]).all() and np.isfinite(obs.xy[2]).all()


def test_measure_wrong_intervals_separately_from_blanks_and_misses():
    rows = [
        {"frame": n, "state": "visible", "processed": True, "slot": s, "team": t}
        for n, s, t in [
            (0, "x", "3"),
            (15, "x", "3"),
            (30, "x", None),
            (45, None, None),
            (60, "x", "3"),
            (75, "y", "1"),
        ]
    ]
    samples = outcomes({"robots": [{"team": "1", "samples": rows}]})
    result = summarize(samples, samples, 60)
    assert result["counts"] == [1, 3, 1, 1]
    assert result["wrong"] == [["1", "3", 0, 15, 2], ["1", "3", 60, 60, 1]]
    with pytest.raises(ValueError, match="grids"):
        summarize(samples, {}, 60)


def test_query_audit_separates_missed_positive_mixed_and_unknown(monkeypatch):
    from scripts.lineup import matched

    trial = {
        "queries": {
            "1": ["R1", [0], "none", 0.91, True, None],
            "2": ["B1", [0, 6], "2", 0.91, True, "2"],
            "3": ["R2", [0], "none", 0.92, True, None],
        },
        "observations": [[0, [["R1", [1, 1]], ["B1", [2, 2]]]], [6, [["B1", [3, 3]]]]],
    }

    def fake_score(docs, rt, **kwargs):
        assert rt.teams.tolist() == [["1", "2"], [None, "2"]]

        def hit(n, slot, wid):
            return {
                "frame": n,
                "state": "visible",
                "processed": True,
                "slot": slot,
                "team": wid,
            }

        return {
            "robots": [
                {"team": "1", "samples": [hit(0, "R1", "1"), hit(6, "B1", "2")]},
                {"team": "2", "samples": [hit(0, "B1", "2")]},
            ]
        }

    monkeypatch.setattr(matched, "score_match", fake_score)
    out = matched.audit_queries(trial, [], base(), "2026test_qm1", ["1", "2"])
    assert out["counts"] == {
        "none_missed_positive": 1,
        "name_mixed": 1,
        "none_unscored": 1,
    }
