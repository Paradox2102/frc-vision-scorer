"""The announcer step of the one-pass pipeline: finding calls, checking them against the cameras, handing them on."""

import json

import numpy as np
import pytest

from scripts.onepass import calls_train
from web import announcer
from web.field.onepass import calls, ear, layers, reader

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


class Fake:
    """A reader that has its answers from words in the sentence."""

    limits = {k: [0.8, 0.3] for k in calls.KINDS}

    def __init__(self, *sure):
        self.sure = sure

    def known(self, roster):
        return reader.names(roster, lambda w: False)

    def chances(self, sentences, roster):
        asked, out = [], []
        for n, s in enumerate(sentences):
            for team in dict.fromkeys(t for *_, t in reader.spans(s["text"], roster, self.known(roster)) if t):
                row = [0.0] * len(calls.KINDS)
                for word, kind, chance in self.sure:
                    if word in s["text"]:
                        row[calls.KINDS.index(kind)] = chance
                asked.append((n, team))
                out.append(row)
        return asked, np.array(out)


def heard(words, *sure):
    return calls.hear("x.mp4", ROSTER, 2026, reader=Fake(*sure), words=words)["calls"]


def teams(text, roster=ROSTER, rare=lambda w: False):
    return [(text[a:b], t) for a, b, t in reader.spans(text, roster, reader.names(roster, rare)) if t]


def test_names_are_found_as_the_transcript_spells_them():
    assert teams("Ronin Robotics on defense against the narwhals and 2839's intake") == [("Ronin Robotics", "9615"), ("narwhals", "3128"), ("2839's", "2839")]
    assert teams("a great match for everybody") == []
    long = announcer.build_roster(["5199", "7777", "10011"], ["870", "5987", "7157"], {"5199": "Robot Dolphins From Outer Space", "870": "TEAM R. I. C. E. 870", "7777": "Septobots", "10011": "Gridrunners", "5987": "Galaxia in memory of David Zohar", "7157": "μBotics"})
    got = teams("Robot Dolphins, Rice, quad 7, 10 -0 -11, Galaxia and MuBotics", long, lambda w: w == "galaxia")
    assert [t for _, t in got] == ["5199", "870", "7777", "10011", "5987", "7157"]


def test_names_are_found_in_other_languages_and_alphabets():
    world = announcer.build_roster(["4586", "4723", "1538"], ["3075", "6366", "2984"], {"4586": "PRIMO", "4723": "EARTH", "3075": "Ha-Dream Team", "2984": "Vikings Robotics", "6366": "Vulcan"})

    def who(text):
        return [t for _, t in teams(text, world)]

    assert who("ה-1538 משחק הגנה נגד פרימו ו-וולקן") == ["1538", "4586", "6366"]
    assert who("נתקעו על כדורים") == []  # balls, not the Dream Team
    assert who("同时，2984去防守了，4586卡住了") == ["2984", "4586"]
    assert who("6366'yı uzak tutuyor, Vikings Robotics’in robotu") == ["6366", "2984"]
    assert who("l'EARTH est coincé") == ["4723"]


def test_chinese_is_glued_and_cut_without_spaces():
    words = [[0, 1, "2984"], [1, 2, "去"], [2, 3, "防守。"], [3, 4, "他"], [4, 5, "卡住"], [5, 6, "了"]]
    assert [(s["text"], s["first"], s["last"]) for s in calls.sentences_of(words)] == [("2984 去防守。", 0, 3), ("他卡住了", 3, 6)]


def test_english_sentences_are_those_of_the_announcer_module():
    words = spoken((1, 'They said "go!" and'), (5, "2839 scores. Is it 98.6? Yes"), (40, "and on"))
    assert [{k: s[k] for k in ("t0", "t1", "text")} for s in calls.sentences_of(words)] == announcer.sentences_from_words(words)


def test_only_events_in_the_us_are_sure_to_be_in_english():
    assert not any(map(calls.abroad, ("Houston, TX", "Honolulu, HI", "Houston, TX, USA")))
    assert all(map(calls.abroad, ("Osasco, SP, Brazil", "Florianópolis, SC, Brazil", "Dorval, QC, Canada", "Istanbul, 34, Türkiye", "", None)))


def test_a_robot_named_before_is_asked_about_too():
    read = [[([], "3128")], [([7], None)], [([], "2984"), ([8], None)], [([9], None)]]
    assert reader.candidates(read) == [(0, "3128"), (1, "3128"), (2, "2984"), (2, "3128"), (3, "2984")]


def test_only_what_the_reader_is_sure_of_is_clear():
    words = spoken((10, "Aluminum Narwhals stuck on top of some fuel."), (20, "Daedalus maybe in trouble there."), (30, "Wild Raccoons scoring."))
    got = heard(words, ("stuck", "stuck", 0.9), ("maybe", "broken", 0.5), ("scoring", "dead", 0.1))
    assert [(c["team"], c["type"], round(c["t0"]), bool(c.get("weak"))) for c in got] == [("3128", "stuck", 10, False), ("2839", "broken", 20, True)]


def test_of_two_that_exclude_each_other_the_likelier_one_counts():
    got = heard(spoken((10, "Daedalus pushing hard")), ("pushing", "defends", 0.9), ("pushing", "defended", 0.85))
    assert [c["type"] for c in got] == ["defends"]


def test_nobody_moves_again_who_was_not_stuck():
    words = spoken((5, "Raccoons stuck there."), (20, "Raccoons get free."), (30, "Vikings Robotics get free."))
    assert [(c["team"], c["type"]) for c in heard(words, ("stuck", "stuck", 0.9), ("free", "freed", 0.9))] == [("8891", "stuck"), ("8891", "freed")]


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
    words = [[i, i + 0.2, w] for i, w in enumerate(text.split())]
    shown = calls.shown({"line": 0, "first": 10, "last": 18}, [{"text": text, "first": 0, "last": len(words)}], words)
    assert shown.startswith("… ") and shown.endswith(" …") and "stiff defense from 7415" in shown and " ," not in shown


@pytest.fixture(scope="module")
def shipped():
    if not reader.MODEL.exists() or reader.MODEL.stat().st_size < 10_000:
        pytest.skip("model weights are not downloaded (git lfs pull)")
    return reader.Reader(device="cpu")


@pytest.mark.parametrize(("text", "team", "kind"), [
    ("Wild Raccoons cannot get off of that ball.", "8891", "stuck"), ("No lights on Daedalus, they have not moved.", "2839", "dead"),
    ("The intake of 3128 is lying on the carpet.", "3128", "broken"), ("Ronin Robotics has tipped over!", "9615", "tipped"),
    ("Narwhals keeping the Raccoons out of their zone.", "3128", "defends"), ("Narwhals keeping the Raccoons out of their zone.", "8891", "defended"),
    ("Vikings Robotics scoops fuel up off the floor.", "2984", None), ("Daedalus almost tips over but they save it.", "2839", None)])
def test_the_shipped_reader_understands_plain_sentences(shipped, text, team, kind):
    asked, chances = shipped.chances([{"text": text}], ROSTER)
    row = chances[asked.index((0, team))]
    if kind is None:
        assert row.max() < 0.3
    else:
        assert calls.KINDS[int(row.argmax())] == kind and row.max() > shipped.limits[kind][1]


@pytest.fixture(scope="module")
def world():
    if not reader.WORLD.exists() or reader.WORLD.stat().st_size < 10_000:
        pytest.skip("model weights are not downloaded (git lfs pull)")
    return reader.Reader(reader.WORLD, device="cpu")


@pytest.mark.parametrize(("text", "kind"), [
    ("Wild Raccoons cannot get off of that ball.", "stuck"), ("8891 está atascado encima de una pelota.", "stuck"), ("8891 está preso em cima de uma bola.", "stuck"),
    ("8891 est coincé sur un ballon.", "stuck"), ("8891 תקועים על כדור.", "stuck"), ("8891 topun üstünde sıkıştı.", "stuck"), ("8891卡在球上了。", "stuck"),
    ("8891 está jugando defensa contra 3128.", "defends"), ("8891 משחקים הגנה על 3128.", "defends"), ("8891 anota otra vez.", None), ("8891 marque encore.", None)])
def test_the_reader_for_the_world_understands_seven_languages(world, text, kind):
    asked, chances = world.chances([{"text": text}], ROSTER)
    row = chances[asked.index((0, "8891"))]
    if kind is None:
        assert row.max() < 0.3
    else:
        assert calls.KINDS[int(row.argmax())] == kind and row.max() > world.limits[kind][1]


def test_words_that_speech_to_text_broke_are_joined():
    words = [[i, i + 1, w] for i, w in enumerate(["l", "'équipe", "45", "-84,", "ג", "'וקרס", "ל", "-Red", "87", ".95", "fin.", "Va"])]
    assert [w[2] for w in calls.joined_up(words)] == ["l'équipe", "45-84,", "ג'וקרס", "ל-Red", "87.95", "fin.", "Va"]


def test_every_kind_has_two_limits_in_order(shipped, world):
    for limits in (shipped.limits, world.limits):
        assert set(limits) == set(calls.KINDS) and all(low <= high for high, low in limits.values())


@pytest.mark.parametrize(("abroad", "model", "language"), [(False, "MODEL", "en"), (True, "WORLD", None)])
def test_the_place_decides_who_listens(monkeypatch, abroad, model, language):
    used = {}

    class Ear:
        def listen(self, path, hint, spoken):
            used["asked for"] = spoken
            return spoken_words, spoken or "es"

    spoken_words = spoken((10, "Aluminum Narwhals stuck there."))
    monkeypatch.setattr(reader, "Reader", lambda path: used.update(model=path) or Fake(("stuck", "stuck", 0.9)))
    got = calls.hear("x.mp4", ROSTER, 2026, world=abroad, ear=Ear())
    assert used == {"asked for": language, "model": getattr(reader, model)} and got["language"] == (language or "es") and len(got["calls"]) == 1


def test_times_of_words_have_no_gaps_and_never_run_backwards():
    got = ear.ordered([{"text": " one", "timestamp": (1.0, None)}, {"text": " ", "timestamp": (1.1, 1.2)}, {"text": " two", "timestamp": (2.0, 2.4)}, {"text": " three", "timestamp": (None, 1.0)}])
    assert got == [[1.0, 2.0, "one"], [2.0, 2.4, "two"], [2.4, 2.4, "three"]]


def test_it_listens_beside_the_engine_only_with_room_to_spare(monkeypatch):
    monkeypatch.setattr(ear.torch.cuda, "mem_get_info", lambda: (3.5 * 2**30, 4 * 2**30))
    assert not ear.room("cuda") and not ear.room("cpu") and not ear.room("mps")
    monkeypatch.setattr(ear.torch.cuda, "mem_get_info", lambda: (20 * 2**30, 24 * 2**30))
    assert ear.room("cuda")


def test_hand_written_examples_can_be_read():
    data = calls_train.written()
    assert {k.rstrip("?") for d in data for _, _, k in d["labels"]} <= set(calls.KINDS)
    assert all(d["only"] in " ".join(s["text"] for s in d["sentences"]) for d in data)
