import pytest

from scripts import hindsight as h
from scripts import whole_match_batch as batch
from scripts.whole_match_optimizer import exceptions, stage, summarize, validate
from scripts.whole_match_regression import bindings, compare, compile_reviews, index


def row(team="11", source="fused/0"):
    return {
        "team_number": team,
        "state": "visible",
        "source": source,
        "alliance": "blue",
        "field_pos": [1.0, 2.0],
    }


def test_closed_review():
    item = {
        "match": "m",
        "team": "11",
        "frame": 1,
        "frames": [1, 2],
        "marks": {"1": [0, 0, 10, 10], "2": [0, 0, 11, 11]},
    }
    packet = {"id": "p", "items": [item]}
    answer = dict(packet, labels={"0": "same"})
    a, b = bindings(packet, answer)
    assert compare(a, row(), [0, 0, 10, 10]) is None
    assert compare(b, row(), [30, 30, 40, 40])
    assert compare(a, None)
    assert compare(dict(a, label="unsure"), None) is None
    assert compare(dict(a, label="different"), row(), [0, 0, 10, 10])
    for bad in [
        dict(answer, id="q"),
        dict(answer, labels={}),
        dict(answer, items=[dict(item, team="22")]),
        dict(answer, items=[dict(item, frames=[1])]),
    ]:
        with pytest.raises(ValueError):
            list(bindings(packet, bad))


def test_location():
    case = {"label": "B", "target": [[1, 1], [32, 32]]}
    assert compare(case, row(), pixel=[31, 30]) is None
    assert compare(case, row(), pixel=[1, 1])
    assert compare(case, row(), pixel=[100, 100])
    assert compare(dict(case, label="neither"), row(), pixel=[32, 32])


def test_integrity():
    for rows in [
        [row(), row("12")],
        [row(), row(source="fused/1")],
        [dict(row(), field_pos=[float("nan"), 0])],
    ]:
        with pytest.raises(ValueError):
            index({"frames": [{"frame_num": 3, "robots": rows}]})


def test_episodes():
    obj = {"frames": [{"frame_num": f, "robots": [row()]} for f in (6, 12, 18, 500)]}
    votes = {
        "12": {
            i: {"frame": f, "p": 0.99, "origin": 0} for i, f in enumerate([6, 6, 500])
        }
    }
    assert not exceptions(obj, votes, 60)
    for i in (12, 18):
        votes["12"][i] = {"frame": i, "p": 0.96, "origin": 0}
    assert exceptions(obj, votes, 60)[0]["frames"] == [6, 12, 18]
    obj["participation"] = {"teams": {"11": {"state": "unknown"}}}
    with pytest.raises(ValueError, match="Unsupported"):
        summarize(obj, obj, votes, {"roster": {"11": "blue"}, "fps": 60}, [])


def test_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "HOME", tmp_path)

    def save(d):
        h.save(d / "a.json", [1])

    a = stage(tmp_path, "once", "key", save)
    assert stage(tmp_path, "once", "key", None) == a
    with pytest.raises(ValueError):
        stage(tmp_path, "once", "other", None)
    (tmp_path / "once/a.json").write_text("[]")
    with pytest.raises(ValueError):
        stage(tmp_path, "once", "key", None)
    with pytest.raises(RuntimeError):
        stage(tmp_path, "fail", "key", lambda _: (_ for _ in ()).throw(RuntimeError()))
    assert not (tmp_path / "fail").exists()


def test_holdout_events():
    a = {"match": "2026new_qm4", "split": "holdout"}
    cfg = {"matches": {"2026old_qm1": []}}
    validate([a], cfg)
    for bad in [[], [a, a], [dict(a, match="2026old_qm2")], [dict(a, split="train")]]:
        with pytest.raises(ValueError):
            validate(bad, cfg)


def test_private_regression_if_present():
    suite = h.HOME / "subsequences/regression.json"
    if not suite.exists():
        pytest.skip("No local pilot review archive")
    cfg = batch.read(h.HOME / "subsequences/subsequences-v1.json")
    data = batch.read(suite)
    assert data == compile_reviews(h.HOME, cfg)
    assert (
        len(
            {
                (c["match"], c["frame"], c["team"])
                for c in data["cases"]
                if c["label"] != "unsure"
            }
        )
        == 410
    )
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from scripts.whole_match_optimizer import check_pilot

    with TemporaryDirectory(dir=h.HOME) as tmp:
        report = check_pilot(h.HOME, cfg, Path(tmp).resolve(), data)
    assert report["exceptions"] == []
    assert report["totals"] == {"visible": 17059, "estimated": 57}
    assert not any(
        t == "6479"
        for _, t in index(
            batch.read(Path(cfg["reference"]) / "2026azfg_qm32/paths.json")
        )
    )


def test_unrelated_commit_does_not_invalidate_verified_inputs():
    from scripts.whole_match_optimizer import validated_inputs

    def stamp(commit, source="a", model="m"):
        return {
            "inputs": {
                "provenance": {"revision": {"commit": commit, "source": source}}
            },
            "models": [model],
        }

    assert validated_inputs(stamp("new"), stamp("old")) == stamp("old")["inputs"]
    for changed in (stamp("new", source="b"), stamp("new", model="n")):
        with pytest.raises(ValueError):
            validated_inputs(changed, stamp("old"))
