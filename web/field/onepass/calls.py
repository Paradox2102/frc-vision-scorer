"""What the announcer says about the robots, checked against what the cameras saw.

A separate step beside the engine, not a part of its networks. ``hear`` turns the recording's sound into calls ("8891, not moving"):
``ear.py`` writes the words down, ``reader.py`` says what they mean for a robot. ``join`` looks every call up in the match the cameras saw: who it was, when it
really started, and whether the pictures agree. An announcer talks about one robot at a time, a few seconds late, and is sometimes
wrong. So a call never overrules the cameras. It adds what they cannot see: why a robot stood still, a broken part, a try to climb.
"""

import difflib
import json
import re
import time
import unicodedata
from bisect import bisect_right
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from web import announcer

from . import lights as station_lights

FILENAME = "calls.json"
KINDS = ("dead", "stuck", "freed", "broken", "tipped", "defends", "defended", "climbing", "climbed")
TELLING = {"dead": r"(?:not|isn't|yet to|hasn't)(?: \w+)? mov\w*|stall\w*|up and moving|wak\w* up|still not|dead|disabled|(?:no|lost|lose|losing|out of) power|power(?:ed)? (?:off|down|back)|reboot|reset|back up|on their feet|come back|no lights?|sitting",
           "stuck": r"stuck|beach\w*|on top of|caught|tangled|hung up|high.cent\w*|wedged|trapped|get (?:\w+ )?off|pinned",
           "freed": r"(?:are|is|get|gets|got|able to get|getting|finally) (?:\w+ )?(?:off|free|loose|out)|break free|breaks? free|back (?:up and running|on|in action)|wak\w* up|now moving|seeing some daylight|moving again",
           "broken": r"jam\w*|brok\w*|break(?:s|ing)?\b(?! free)|fall(?:s|ing|en)? (?:down|off|apart)|fell|lost|losing|loose|damage\w*|parts? flying|drag\w*|bumper",
           "tipped": r"tip\w*|flipp?\w*|on (?:its|their) side|roll\w* over|fell over",
           "defends": r"defen[sc]e|defend\w*|block\w*|slow\w*(?: \w+){0,4} down|hold(?:s|ing)\b|push\w*|bump(?:s|ing) into|getting between|keep\w*(?: \w+){0,3} out|stop(?:ping)?\b|nuisance|not allowing|prevent\w*|at bay|harass\w*|in the way|make sure",
           "defended": r"defen[sc]e|defended|block\w*|slow\w*(?: \w+){0,4} down|hold(?:s|ing)\b|struggl\w*|getting around|not allowing|prevent\w*|can't get|push\w*|pinned|break free|chased",
           "climbing": r"climb\w*|cage|hang\w*|off the (?:ground|floor|carpet)|swing\w*|get up",
           "climbed": r"climb\w*|hang\w*|off the (?:ground|floor|carpet)|swing\w*|dangl\w*"}  # the words of a long sentence that a call is about
ON_THE_WAY = re.compile(r"lin(?:e|es|ed|ing) up|making (?:their|its) way|head(?:s|ed|ing)|get(?:s|ting)? ready|into position|over to", re.I)
UP = re.compile(r"off the (?:ground|floor|carpet)|hang|swing|dangl|done", re.I)
TERMS = {  # words the transcript should spell right
    2025: ("coral", "algae", "reef", "processor", "barge", "net", "deep cage", "shallow cage", "climb", "L4", "autonomous", "human player", "defense"),
    2026: ("alliance", "hub", "fuel", "bump", "trench", "autonomous", "teleop", "endgame", "ranking point", "defense")}
CHINESE = re.compile(r"[\u3000-\u30ff\u3400-\u9fff\uff00-\uffef]")
STATES = "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY"
EARLY, LATE = 8.0, 3.0  # seconds before and after the words in which the thing itself may have happened
DRIVES, HELD = 0.9, 0.5  # metres a second, and for how many seconds, that a stuck robot never makes: it rocks, it does not drive
IDLE = 5.0  # seconds without driving that back a robot called stuck
CLIMB_TIME = 45.0  # seconds before the end in which robots climb
AFTER = 10.0  # seconds he may still talk about the match when it is over
TOUCH = 1.35  # metres between the middles of two robots that push each other


def plain(text):
    """Lower-case words without accents: the transcript writes Ronin for Rōnin."""
    return " ".join(announcer._norm_tokens("".join(c for c in unicodedata.normalize("NFKD", (text or "").replace("µ", "mu").replace("μ", "mu").replace("ı", "i")) if not unicodedata.combining(c))))


def alike(got, want):
    """How close some words are to a name, 0 to 1, as speech-to-text may have misheard it. 0 if too far off."""
    if len(want) < 6 or abs(len(got) - len(want)) > 2:
        return 0.0
    near = difflib.SequenceMatcher(None, got, want).ratio()
    return near if near > (0.87 if len(want) < 9 or got[0] != want[0] else 0.8) else 0.0


def glued(words):
    """(text, where each word starts in it). Chinese is written without spaces."""
    text, starts = "", []
    for w in words:
        if text and not (CHINESE.match(text[-1]) and CHINESE.match(w[2][0])):
            text += " "
        starts.append(len(text))
        text += w[2]
    return text, starts


def joined_up(words):
    """Speech-to-text in other languages breaks words at every apostrophe, dash and point: "l 'équipe", "45 -84". Together again."""
    out = []
    for w in words:
        if out and re.match(r"['’\-־][^\W_]|[.,:]\d|[,.!?;:]+$", w[2]) and re.search(r"[^\W_]$", out[-1][2]) and (w[2][0] not in ".,:" or not w[2][1:2].isdigit() or out[-1][2][-1].isdigit()):
            out[-1] = [out[-1][0], w[1], out[-1][2] + w[2]]
        else:
            out.append(list(w))
    return out


def sentences_of(words):
    """[{"t0", "t1", "text", "first", "last"}]: the words in sentences, as web/announcer.py cuts them, in any of our languages."""
    out, first = [], 0
    for i, w in enumerate(words):
        if i > first and w[1] - words[first][0] > announcer.SENTENCE_MAX_S:
            out.append((first, i))
            first = i
        if w[2].rstrip("\"')]}”’」").endswith((".", "!", "?", "。", "！", "？")):
            out.append((first, i + 1))
            first = i + 1
    out += [(first, len(words))] if first < len(words) else []
    return [{"t0": round(float(words[a][0]), 2), "t1": round(float(words[b - 1][1]), 2), "text": glued(words[a:b])[0], "first": a, "last": b} for a, b in out]


def tidy(text):
    """Speech-to-text leaves gaps: "get off , start", "106 -67"."""
    return re.sub(r"\s+([,.;:!?])", r"\1", re.sub(r"(\w) -(\w)", r"\1-\2", text)).strip()


def shown(call, sentences, words, around=5):
    """The words to show for a call: its sentence, or in a long one the part it is about and some words around it."""
    s = sentences[call["line"]]
    if s["last"] - s["first"] <= 24:
        return tidy(s["text"])
    a, b = max(s["first"], call["first"] - around), min(s["last"], call["last"] + around)
    return ("… " if a > s["first"] else "") + tidy(glued(words[a:b])[0]) + (" …" if b < s["last"] else "")


def once(calls):
    """One call for one thing: "stuck" and "not moving" said in the same breath are the same."""
    out = []
    for c in calls:
        twin = next((o for o in out if o["team"] == c["team"] and abs(o["t0"] - c["t0"]) < 4 and (o["type"] == c["type"] or {o["type"], c["type"]} <= {"dead", "stuck"} or {o["type"], c["type"]} <= {"climbing", "climbed"})), None)
        if twin is None:
            out.append(c)
        elif twin.get("weak") and not c.get("weak"):
            out[out.index(twin)] = c
    return out


SAME = (("dead", "stuck"), ("freed",), ("broken",), ("tipped",), ("defends", "defended"), ("climbing", "climbed"))  # of each only the likelier one


def said(roster, sentences, words, reader):
    """Calls by the small reader: every robot in every sentence, with the chance of each kind. Above the kind's upper limit a call is clear,
    above the lower one "weak": ``join`` keeps it only with the cameras' support."""
    from web.field.onepass.reader import spans

    out, known = [], reader.known(roster)
    asked, chances = reader.chances(sentences, roster)
    for (n, team), row in zip(asked, chances, strict=True):
        for kinds in SAME:
            kind = max(kinds, key=lambda k: row[KINDS.index(k)])
            sure, chance = reader.limits[kind], float(row[KINDS.index(kind)])
            if chance >= sure[1]:
                s = sentences[n]
                a, b = part(kind, team, *glued(words[s["first"]:s["last"]]), lambda text: spans(text, roster, known))
                a, b = s["first"] + a, s["first"] + b
                out.append({"t0": round(float(words[a][0]), 2), "t1": round(float(words[b - 1][1]), 2), "team": team, "side": roster[team]["alliance"], "type": kind,
                            "quote": glued(words[a:b])[0], "line": n, "first": a, "last": b, "chance": round(chance, 3), **({} if chance >= sure[0] else {"weak": True})})
    out.sort(key=lambda c: c["t0"])
    return [c for c in out if c["type"] != "freed" or any(o["type"] in ("dead", "stuck", "tipped") and o["team"] == c["team"] and 0 <= c["t0"] - o["t0"] < 90 for o in out)]


def part(kind, team, text, starts, spans, most=16):
    """(first, last) of the words of a sentence that a call is about. In a long one those around a telling word, else from the robot's name on."""
    if len(starts) <= most:
        return 0, len(starts)
    if hit := re.search(TELLING[kind], text, re.I):
        return max(0, bisect_right(starts, hit.start()) - 6), min(len(starts), bisect_right(starts, hit.end() - 1) + 4)
    place = next((a for a, _, who in spans(text) if who == team), 0)
    i = max(0, bisect_right(starts, place) - 3)
    return i, min(len(starts), i + most)


def abroad(location):
    """Is this event outside the United States? There the announcer may speak anything. An event without a known place counts as abroad:
    the reader for the world understands English too."""
    last = (location or "").split(",")[-1].strip()
    return last not in ("USA", *STATES.split())


def hear(video, roster, year, *, world=False, ear=None, reader=None, words=None):
    """{"words", "sentences", "calls", "language", "seconds"}. ``world``: find out the language and use the reader that knows more than English.
    Loads the two models if they are not given, and lets them go again. ``words`` skips the listening, for a transcript that is already there."""
    start, language = time.perf_counter(), "en"
    if words is None:
        from web.field.onepass.ear import Ear

        ear = ear or Ear()
        names = ", ".join(f"{t} {i['nickname']}" if i.get("nickname") else t for t, i in roster.items())
        hint = f"FIRST Robotics Competition match commentary. Teams: {names}." + ("" if world else f" Terms: {', '.join(TERMS[year])}.")
        words, language = ear.listen(video, hint[:announcer.WHISPER_PROMPT_MAX_CHARS], None if world else "en")
        words, _ = announcer.collapse_repeats(announcer._clean_words(words))
        words = words if language == "en" else joined_up(words)
    heard, sentences = time.perf_counter(), sentences_of(words)
    if reader is None:
        from web.field.onepass import reader as readers

        reader = readers.Reader(readers.WORLD if world else readers.MODEL)
    calls = [{**c, "quote": shown(c, sentences, words)} for c in once(said(roster, sentences, words, reader))]
    return {"words": words, "sentences": sentences, "calls": calls, "language": language,
            "seconds": {"listen": round(heard - start, 1), "read": round(time.perf_counter() - heard, 1)}}


class Seen:
    """The match as the cameras saw it, in seconds of the recording.

    ``ends``: {team: climb verdict} of 2025. ``end``: the second of the buzzer, if it is known better than the last frame."""

    def __init__(self, frames, fps, roster, ends=None, length=16.54, end=None):
        self.t = np.array([f["frame_num"] for f in frames]) / fps
        self.side, self.ends, self.length = dict(roster), ends or {}, length
        self.end = float(self.t[-1]) if end is None else end
        self.xy = {team: np.full((len(frames), 2), np.nan) for team in roster}
        for i, f in enumerate(frames):
            for r in f["robots"]:
                if r["state"] == "visible" and str(r["team_number"]) in self.xy:
                    self.xy[str(r["team_number"])][i] = r["field_pos"][:2]
        self.drives = {team: self._drives(team) for team in roster}

    def _drives(self, team):
        """[(start, end)] of the times it really drove."""
        ok = np.flatnonzero(~np.isnan(self.xy[team][:, 0]))
        t, xy = self.t[ok], self.xy[team][ok]
        ahead = np.minimum(np.searchsorted(t, t + 1.0), max(0, len(t) - 1))
        gone = t[ahead] - t
        fast = (np.hypot(*(xy[ahead] - xy).T) > DRIVES * np.maximum(gone, 1.0)) & (gone < 3.0) if len(t) else np.zeros(0, bool)
        out, i = [], 0
        while i < len(t):
            k = i
            while fast[i] and k + 1 < len(t) and fast[k + 1] and t[k + 1] - t[k] < 1.5:
                k += 1
            if fast[i] and t[k] - t[i] >= HELD:
                out.append((float(t[i]), float(t[ahead[k]])))
            i = k + 1
        return out

    def idle(self, team, a, b):
        """(start, end) of the time without driving that covers most of the seconds a to b, or None."""
        edges = [float(self.t[0]), *(x for d in self.drives[team] for x in d), float(self.t[-1])]
        gaps = [(max(0.0, min(e, b) - max(s, a)), s, e) for s, e in zip(edges[::2], edges[1::2], strict=True)]
        most, s, e = max(gaps)
        return (s, e) if most >= 1.0 else None

    def part(self, team, a, b):
        cut = (self.t >= a) & (self.t <= b)
        xy = self.xy[team][cut]
        return self.t[cut], xy, ~np.isnan(xy[:, 0])

    def driven(self, team, a, b):
        """Metres between the farthest places it was seen at, and the share of the time it was seen."""
        _, xy, ok = self.part(team, a, b)
        return (float(np.hypot(*(np.nanmax(xy, axis=0) - np.nanmin(xy, axis=0)))) if ok.any() else 0.0), float(ok.mean()) if len(ok) else 0.0

    def touching(self, team, a, b):
        """[(seconds, opponent)] it spent against each opponent, longest first."""
        _, me, ok = self.part(team, a, b)
        out = []
        for other in (o for o, side in self.side.items() if side != self.side[team]):
            _, it, there = self.part(other, a, b)
            near = ok & there & (np.hypot(*(np.nan_to_num(me) - np.nan_to_num(it)).T) < TOUCH)
            out.append((round(float(near.sum()) * float(np.median(np.diff(self.t))), 1), other))
        return sorted(out, reverse=True)

    def away(self, team, a, b):
        """Share of the seen time it spent in the opponents' half."""
        _, xy, ok = self.part(team, a, b)
        return float(np.mean((xy[ok, 0] > self.length / 2) == (self.side[team] == "blue"))) if ok.any() else 0.0


def look(call, team, seen):
    """(verdict, second it started, second it ended, why) of one call about one robot. Verdicts: agree, against, open (cannot tell)."""
    a, b, kind = call["t0"] - EARLY, call["t1"] + LATE, call["type"]
    share = seen.driven(team, call["t0"] - 2, call["t1"] + 2)[1]
    if kind in ("dead", "stuck", "tipped"):
        spell = seen.idle(team, call["t0"] - 2, call["t1"] + 1) if share > 0.3 else None
        if spell and spell[1] - spell[0] >= IDLE:
            return "agree", *spell, f"did not drive for {spell[1] - spell[0]:.0f} s"
        return ("open", None, None, "out of sight") if share <= 0.3 else ("against", None, None, "was driving")
    if kind == "freed":
        starts = [s for s, _ in seen.drives[team] if a < s < b]
        return ("agree", starts[-1], None, "drove off") if starts else ("open", None, None, "")
    if kind in ("defends", "defended"):
        near = seen.touching(team, a, b)
        if near and near[0][0] >= 1.0:
            return "agree", None, None, f"{near[0][0]:.0f} s against {near[0][1]}"
        if kind == "defends" and seen.away(team, a, b) > 0.6:
            return "agree", None, None, "in the other half"
        return ("against", None, None, "nobody near") if share > 0.7 else ("open", None, None, "")
    if kind in ("climbing", "climbed") and seen.ends.get(team):
        ended = seen.ends[team]
        if ended == "never tried":
            return "against", None, None, "stayed away from the cages"
        return ("agree", None, None, "climbed" if ended == "climbed" else "worked on a cage") if ended in ("climbed", "tried and failed") else ("open", None, None, "")
    return "open", None, None, ""


def save(folder, heard, frames, fps, roster, ends=None, length=16.54, lights=None):
    """Look the calls up in the solved paths and write calls.json beside them. ``lights``: what the station lights showed (lights.py).

    A robot said to stand still gets "light": connected, lost connection or an emergency stop, if its station could be seen."""
    out = {**heard, "calls": join(heard["calls"], Seen(frames, fps, roster, ends, length=length))}
    for c in out["calls"] if lights else ():
        if c["type"] in ("dead", "stuck", "tipped", "broken"):
            c["light"] = station_lights.during(lights, c["team"], c["t0"] - 2, c["t1"])
    (Path(folder) / FILENAME).write_text(json.dumps(out, ensure_ascii=False))
    return out


def told_climbs(climbs, calls, end):
    """The 2025 climb verdicts with the tries only the announcer tells of. Blue robots hide their cages from the climb camera, so it misses two
    of three failed tries. A robot at the barge of which he says that it climbs did try. If he only sees it line up or go there, it ran out of time.
    Such a verdict gets "heard", his words, and "cameras", the verdict without him."""
    out = []
    for r in climbs:
        mine = [c for c in calls if c["team"] == r["team"] and c["type"].startswith("climb") and re.search(TELLING["climbing"], c["quote"], re.I)]
        tried = [c for c in mine if UP.search(c["quote"]) or not ON_THE_WAY.search(c["quote"])]
        c, answer = (tried or mine or [None])[0], "tried and failed" if tried else "ran out of time"
        if c and r["answer"] in ("no try seen", "parked", "ran out of time") and r["answer"] != answer:
            r = {**r, "answer": answer, "heard": c["quote"], "cameras": r["answer"], "since": r["since"] if r["since"] is not None else round(c["t0"] - end, 1)}
        out.append(r)
    return out


def sidecar(heard, event, match, video):
    """The calls as web/announcer.py stores them, for scouting. What the cameras saw rides along as "cameras"."""
    kinds = {"defends": "defense_played", "freed": "other", "climbing": "other", "climbed": "other"}
    return {"version": announcer.SCHEMA_VERSION, "extract_version": announcer.EXTRACT_VERSION, "reader": "onepass", "event_key": event, "match_key": match,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "media_path": str(video), "duration_s": heard["words"][-1][1] if heard["words"] else 0.0,
            "time_base": "video_s", "roster": heard["roster"], "words": heard["words"], "sentences": heard["sentences"], "language": heard.get("language", "en"), "dropped": [], "llm_truncated": False,
            "timing": {"asr_s": heard["seconds"]["listen"], "llm_s": heard["seconds"]["read"]},
            "events": [{"t0": c["t0"], "t1": c["t1"], "team": c["team"], "alliance": c["side"], "type": kinds.get(c["type"], c["type"]), "quote": c["quote"], "matched": True,
                        "cameras": {k: c[k] for k in ("verdict", "at", "until", "why")}, **({"light": c["light"]} if c.get("light") else {})} for c in heard["calls"] if c["team"]]}


def join(calls, seen):
    """Calls with "verdict", "at", "until" and "why". Dropped are weak calls that the cameras do not support, climbs long before the end, and
    what is said when it is over."""
    out = []
    for c in calls:
        verdict, at, until, why = look(c, c["team"], seen)
        climb = c["type"].startswith("climb")
        if c["t0"] > seen.end + (1.0 if c.get("weak") else AFTER) or climb and c["t0"] < seen.end - CLIMB_TIME:
            continue
        if c.get("weak") and (verdict == "against" if climb else verdict != "agree"):
            continue
        out.append({**c, "verdict": verdict, "at": None if at is None else round(at, 2), "until": None if until is None else round(until, 2), "why": why})
    return out
