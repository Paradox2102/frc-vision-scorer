"""The announcer step of the one-pass pipeline: finding calls, checking them against the cameras, handing them on."""

import json

import numpy as np

from web import announcer
from web.field.onepass import calls, layers

ROSTER = announcer.build_roster(["3128", "2839", "10625"], ["2984", "8891", "9615"],
                                {"3128": "The Aluminum Narwhals", "2839": "Daedalus", "8891": "Wild Raccoons", "2984": "Vikings Robotics", "9615": "Rōnin Robotics"})


def spoken(*lines):
    """Words with times from (start second, sentence) pairs, three words a second."""
    return [[t + i / 3, t + (i + 1) / 3, w] for t, text in lines for i, w in enumerate(text.split())]


def frames(paths, seconds=60):
    """Ten frames a second of 30 pictures a second. ``paths``: {team: function of the second -> (x, y) or None}."""
    out = []
    for i in range(seconds * 10):
        robots = [{"team_number": t, "field_pos": p, "state": "visible"} for t, f in paths.items() if (p := f(i / 10)) is not None]
        out.append({"frame_num": i * 3, "robots": robots})
    return out


def test_names_are_found_as_the_transcript_spells_them():
    assert calls.mentioned("Ronin Robotics on defense against the narwhals and 2839", ROSTER) == ["9615", "3128", "2839"]
    assert calls.mentioned("a great match for everybody", ROSTER) == []


def test_only_what_the_model_confirms_becomes_a_call():
    words = spoken((10, "Aluminum Narwhals stuck on top of some fuel."), (20, "Daedalus stuck it in the hub again."), (30, "They almost got stuck there."))
    asked = []

    def post(url, body, timeout):
        asked.append(body["prompt"])
        yes = "stuck on top" in body["prompt"].split("Look at the words")[-1] and "is stuck" in body["prompt"]
        return {"text": "Yes." if yes else "H" if "Answer with the letter" in body["prompt"] else "No."}

    heard = calls.hear("x.mp4", ROSTER, 2026, base="http://judge", post=post, words=words)
    assert [(c["team"], c["type"], round(c["t0"])) for c in heard["calls"]] == [("3128", "stuck", 10)]
    assert not any('Look at the words "They almost got stuck' in q for q in asked)  # a near miss is not even asked about


def test_a_clear_call_is_not_lost_to_a_vague_one():
    row = {"team": "2839", "side": "red", "t1": 80.0, "type": "broken", "line": 0}
    said = [{**row, "t0": 75.0, "quote": "Daedalus picking up fuel but their intake may have broken.", "weak": True}, {**row, "t0": 78.0, "quote": "their intake may have broken ."}]
    kept = calls.checked(said, ROSTER, [{"text": "a"}], lambda q, n: "Yes")
    assert len(kept) == 1 and not kept[0].get("weak")


def test_nobody_moves_again_who_was_not_stuck():
    row = {"side": "blue", "t1": 0, "quote": "Raccoons get free", "line": 0}
    said = [{**row, "team": "8891", "type": "stuck", "t0": 5.0}, {**row, "team": "8891", "type": "freed", "t0": 20.0, "line": 1}, {**row, "team": "2984", "type": "freed", "t0": 22.0, "line": 2}]
    kept = calls.checked(said, ROSTER, [{"text": "a"}] * 3, lambda q, n: "Yes")
    assert [(c["team"], c["type"]) for c in kept] == [("8891", "stuck"), ("8891", "freed")]


def test_cameras_say_since_when_a_robot_stood():
    rocks = lambda t: (5 + 0.1 * np.sin(6 * t), 4.0) if 20 <= t < 45 else (5 + 1.5 * np.sin(t), 4.0)  # noqa: E731
    drives = lambda t: (8 + 3 * np.sin(t), 2.0)  # noqa: E731
    seen = calls.Seen(frames({"8891": rocks, "3128": drives, "2984": lambda t: None}), 30.0, {"8891": "blue", "3128": "red", "2984": "blue"})
    call = {"t0": 30.0, "t1": 32.0, "type": "dead", "quote": "", "side": None}
    a, b, c = calls.join([{**call, "team": t} for t in ("8891", "3128", "2984")], seen)
    assert a["verdict"] == "agree" and abs(a["at"] - 20) < 1.5 and abs(a["until"] - 45) < 1.5
    assert (b["verdict"], b["why"]) == ("against", "was driving")
    assert (c["verdict"], c["why"]) == ("open", "out of sight")


def test_calls_are_handed_to_scouting_and_to_the_page(tmp_path):
    words = spoken((10, "Aluminum Narwhals stuck on top of some fuel. They keep going and going and going and going and going for it."))
    heard = {"words": words, "sentences": announcer.sentences_from_words(words), "seconds": {"listen": 8.0, "read": 2.0}, "roster": ROSTER,
             "calls": [{"t0": 10.0, "t1": 12.0, "team": "3128", "side": "red", "type": "defends", "quote": "q", "line": 0}]}
    out = calls.save(tmp_path, heard, frames({"3128": lambda t: (12.0, 4.0)}), 30.0, {"3128": "red"})
    assert json.loads((tmp_path / calls.FILENAME).read_text())["calls"] == out["calls"]
    doc = calls.sidecar(out, "2026casnd", "2026casnd_qm14", "x.mp4")
    assert doc["events"][0]["type"] == "defense_played" and doc["events"][0]["matched"] and doc["events"][0]["cameras"]["verdict"] == out["calls"][0]["verdict"]
    assert doc["events"][0]["type"] in announcer.EVENT_TYPES
    page = layers.said(out, ["2984", "3128"])
    assert page["calls"][0][2] == 1 and all(len(text.split()) <= 12 for *_, text in page["said"])


def test_the_announcer_adds_tries_the_climb_camera_missed():
    rows = [{"team": t, "answer": a, "since": None} for t, a in (("1", "no try seen"), ("2", "never tried"), ("3", "climbed"), ("4", "ran out of time"))]
    said = [{"team": t, "type": "climbing", "t0": 150.0, "quote": f"{t} going for the climb"} for t in ("1", "2", "3")]
    told = calls.told_climbs(rows, said, 160.0)
    assert [r["answer"] for r in told] == ["tried and failed", "never tried", "climbed", "ran out of time"]
    lined = calls.told_climbs(rows, [{**said[0], "quote": "1 lining up with the cage"}], 160.0)
    assert lined[0]["answer"] == "ran out of time"  # team rule: lined up without touching is never a failed try
    assert told[0]["since"] == -10.0 and told[0]["heard"].startswith("1 going") and "heard" not in told[1]


def test_long_sentences_are_shown_around_the_call():
    text = "Eagle Robotics scoring some fuel up and in there , but here comes a stiff defense from 7415 and 3128 , lots of damage being done here by these two robots tonight"
    shown = calls.shown({"line": 0, "quote": "but here comes a stiff defense from 7415"}, [{"text": text}])
    assert shown.startswith("… ") and shown.endswith(" …") and "stiff defense from 7415" in shown and " ," not in shown
