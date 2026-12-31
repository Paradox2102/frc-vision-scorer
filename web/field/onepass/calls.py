"""What the announcer says about the robots, checked against what the cameras saw.

A separate step beside the engine, not a part of its networks. ``hear`` turns the recording's sound into calls ("8891, not moving"),
on the local judge server (Whisper, then Gemma). ``join`` looks every call up in the match the cameras saw: who it was, when it
really started, and whether the pictures agree. An announcer talks about one robot at a time, a few seconds late, and is sometimes
wrong. So a call never overrules the cameras. It adds what they cannot see: why a robot stood still, a broken part, a try to climb.
"""

import difflib
import json
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from web import announcer

FILENAME = "calls.json"
ASKED = {"dead": "is not moving, is disabled or has lost power", "stuck": "is stuck: caught or sitting on something and not able to drive away",
         "freed": "was stuck or not moving before, and now moves again", "broken": "has a part that is broken, fell off or does not work", "tipped": "fell over",
         "defends": "is playing defense: it gets in the way of robots of the other alliance", "defended": "is being blocked, pushed or slowed down by a robot of the other alliance",
         "climbing": "is trying to climb or getting ready to climb", "climbed": "has climbed and hangs off the ground"}
TELLING = {"dead": r"(?:not|isn't|yet to|hasn't)(?: \w+)? mov\w*|stall\w*|up and moving|wak\w* up|still not|dead|disabled|(?:no|lost|lose|losing|out of) power|power(?:ed)? (?:off|down|back)|reboot|reset|back up|on their feet|come back|no lights?|sitting",
           "stuck": r"stuck|beach\w*|on top of|caught|tangled|hung up|high.cent\w*|wedged|trapped|get (?:\w+ )?off|pinned",
           "freed": r"(?:are|is|get|gets|got|able to get|getting|finally) (?:\w+ )?(?:off|free|loose|out)|break free|breaks? free|back (?:up and running|on|in action)|wak\w* up|now moving|seeing some daylight|moving again",
           "broken": r"jam\w*|brok\w*|break(?:s|ing)?\b(?! free)|fall(?:s|ing|en)? (?:down|off|apart)|fell|lost|losing|loose|damage\w*|parts? flying|drag\w*|bumper",
           "tipped": r"tip\w*|flipp?\w*|on (?:its|their) side|roll\w* over|fell over",
           "defends": r"defen[sc]e|defend\w*|block\w*|slow\w*(?: \w+){0,4} down|hold(?:s|ing)\b|push\w*|bump(?:s|ing) into|getting between|keep\w*(?: \w+){0,3} out|stop(?:ping)?\b|nuisance|not allowing|prevent\w*|at bay|harass\w*|in the way|make sure",
           "defended": r"defen[sc]e|defended|block\w*|slow\w*(?: \w+){0,4} down|hold(?:s|ing)\b|struggl\w*|getting around|not allowing|prevent\w*|can't get|push\w*|pinned|break free|chased",
           "climbing": r"climb\w*|cage|hang\w*|off the (?:ground|floor|carpet)|swing\w*|get up",
           "climbed": r"climb\w*|hang\w*|off the (?:ground|floor|carpet)|swing\w*|dangl\w*"}  # words that are worth a question
HOPED = re.compile(r"hope\w*|try\w*|want\w*|can they|let's see|need\w*|if ", re.I)  # nobody is free, and nobody hangs, because it is hoped for
ON_THE_WAY = re.compile(r"lin(?:e|es|ed|ing) up|making (?:their|its) way|head(?:s|ed|ing)|get(?:s|ting)? ready|into position|over to", re.I)
UP = re.compile(r"off the (?:ground|floor|carpet)|hang|swing|dangl|done", re.I)
OTHERWISE = {"defends": "defended", "defended": "defends", "dead": "stuck", "stuck": "dead"}  # what a small model mixes up
TERMS = {  # words the transcript should spell right
    2025: ("coral", "algae", "reef", "processor", "barge", "net", "deep cage", "shallow cage", "climb", "L4", "autonomous", "human player", "defense"),
    2026: ("alliance", "hub", "fuel", "bump", "trench", "autonomous", "teleop", "endgame", "ranking point", "defense")}
EARLY, LATE = 8.0, 3.0  # seconds before and after the words in which the thing itself may have happened
DRIVES, HELD = 0.9, 0.5  # metres a second, and for how many seconds, that a stuck robot never makes: it rocks, it does not drive
IDLE = 5.0  # seconds without driving that back a robot called stuck
CLIMB_TIME = 45.0  # seconds before the end in which robots climb
AFTER = 10.0  # seconds he may still talk about the match when it is over
TOUCH = 1.35  # metres between the middles of two robots that push each other


def plain(text):
    """Lower-case words without accents: the transcript writes Ronin for Rōnin."""
    return " ".join(announcer._norm_tokens("".join(c for c in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(c))))


def mentioned(text, roster):
    """Teams named in some words, by number or by a name that sounds like theirs, in the order they are said."""
    said, out = plain(text).split(), {}
    for team, info in roster.items():
        for name in {team, *(plain(a) for a in [info.get("nickname") or "", *(info.get("aliases") or [])])}:
            if not name or (name != team and len(name) < 4):
                continue
            n, want = len(name.split()), name.replace(" ", "")
            for size in {n, n + 1, max(1, n - 1)}:
                for i in range(len(said) - size + 1):
                    got = "".join(said[i:i + size])
                    if got == want or (name != team and len(want) > 5 and abs(len(got) - len(want)) < 3 and difflib.SequenceMatcher(None, got, want).ratio() > 0.87):
                        out[team] = min(out.get(team, 999), i)
    return sorted(out, key=out.get)


def meant(n, sentences, roster):
    """The robots a sentence is about: those it names, else the last one named in the two sentences before it ("they", "it")."""
    here = mentioned(sentences[n]["text"], roster)
    for back in (n - 1, n - 2):
        if not here and back >= 0:
            here = mentioned(sentences[back]["text"], roster)[-1:]
    return here


def telling(roster, sentences, words):
    """A candidate for every telling word and every robot named in that sentence, else in the one before."""
    index, out = announcer._QuoteIndex(words), []
    for n, s in enumerate(sentences):
        teams = meant(n, sentences, roster)
        for kind, pattern in TELLING.items():
            for hit in re.finditer(pattern, s["text"], re.I):
                before, after = s["text"][:hit.start()].split()[-5:], s["text"][hit.end():].split()[:4]
                quote = " ".join([*before, hit.group(0), *after])
                ratio, a, b = index.best(announcer._norm_tokens(quote), s["t0"])
                if ratio < announcer.QUOTE_MATCH_OK or (kind in ("stuck", "tipped") and announcer.is_near_miss(quote)) or (kind in ("freed", "climbed") and HOPED.search(quote)):
                    continue
                for team in teams[:4]:
                    out.append({"t0": round(float(words[a][0]), 2), "t1": round(float(words[min(b, len(words)) - 1][1]), 2), "team": team, "side": roster[team]["alliance"],
                                "type": kind, "quote": quote, "line": n})
    return out


CHOICES = [("scores, shoots, collects, carries, drives, or waits for its turn", ()), ("does not move, is dead, stuck, stalled, or sits on something", ("dead", "stuck")),
           ("moves again after a problem, got free, is back", ("freed",)), ("has a broken, jammed or lost part, or fell over", ("broken", "tipped")),
           ("plays defense: blocks, holds, pushes, bumps or slows a robot of the other alliance", ("defends",)),
           ("is blocked, held, pushed or slowed by a robot of the other alliance", ("defended",)), ("climbs, tries to climb, hangs, or gets ready to climb", ("climbing", "climbed"))]


def choices(roster, sentences, words, ask):
    """Candidates without any word list: for every robot in every sentence, which of seven things is said about it?
    They find what the list of telling words misses, and are wrong more often. So they are "weak": ``join`` keeps them only with the cameras' support."""
    index, out = announcer._QuoteIndex(words), []
    for n, s in enumerate(sentences):
        for team in meant(n, sentences, roster):
            name = roster[team].get("nickname")
            got = ask("\n".join(["An announcer comments on a robotics match:", *(x["text"] for x in sentences[max(0, n - 1):n + 1]), "",
                                 f"Teams: {', '.join(t + (' ' + i['nickname'] if i.get('nickname') else '') + ' (' + i['alliance'] + ')' for t, i in roster.items())}.", "",
                                 f'What does the last sentence say about team {team}{f" ({name})" if name else ""}?', *(f"{chr(65 + k)}. It {text}." for k, (text, _) in enumerate(CHOICES)), f"{chr(65 + len(CHOICES))}. Nothing.",
                                 "Answer with the letter. If two fit, give both."]), 5)
            kinds = [k for letter in re.findall(r"\b[A-H]\b", got) if ord(letter) - 65 < len(CHOICES) for k in CHOICES[ord(letter) - 65][1][:1]]
            for kind in kinds:
                quote = about(s["text"], roster, team)
                ratio, a, b = index.best(announcer._norm_tokens(quote), s["t0"])
                if ratio >= announcer.QUOTE_MATCH_OK:
                    out.append({"t0": round(float(words[a][0]), 2), "t1": round(float(words[min(b, len(words)) - 1][1]), 2), "team": team, "side": roster[team]["alliance"], "type": kind, "quote": quote, "line": n, "weak": True})
    return out


def about(text, roster, team, most=16):
    """The words of a long sentence around where a robot is named, up to the next robot."""
    said = text.split()
    if len(said) <= most:
        return text
    spots = {t: next((i for i in range(len(said)) if t in mentioned(" ".join(said[i:i + 3]), roster)), None) for t in roster}
    i = spots.get(team) or 0
    return " ".join(said[max(0, i - 2):i + most - 2])


def question(call, kind, roster, sentences):
    n, info = call["line"], roster.get(call["team"]) or {}
    who = f'team {call["team"]}' + (f' ("{info["nickname"]}")' if info.get("nickname") else "") if call["team"] else f'a {call["side"]} robot' if call["side"] else "some robot"
    return "\n".join(["An announcer comments on a robotics match. The latest words:", *(s["text"] for s in sentences[max(0, n - 2):n + 1]), "",
                      f"Teams: {', '.join(t + (' ' + i['nickname'] if i.get('nickname') else '') for t, i in roster.items())}.", "",
                      f'Look at the words "{call["quote"]}". Do they say that {who} {ASKED[kind]}? Answer yes or no.'])


def checked(calls, roster, sentences, ask):
    """The candidates to which the model says yes. One plain question each: a small model is far better at that than at listing what it heard."""
    out, asked = [], set()
    clear = {(c["line"], c["team"], c["type"]) for c in calls if not c.get("weak")}
    calls = [c for c in calls if not c.get("weak") or (c["line"], c["team"], c["type"]) not in clear]  # the clear one of two counts
    for c in sorted(calls, key=lambda c: (c["t0"], c["type"] == "freed")):
        if (key := (c["line"], c["team"] or c["side"], c["type"])) in asked:  # the same thing in other words
            continue
        asked.add(key)
        if c["type"] in ("freed", "climbed") and HOPED.search(c["quote"]):
            continue
        if c["type"] == "freed" and not any(o["type"] in ("dead", "stuck", "tipped") and o["team"] == c["team"] and 0 <= c["t0"] - o["t0"] < 90 for o in out):
            continue
        if c["type"] in ("defends", "defended") and any(o["line"] == c["line"] and o["team"] == c["team"] and o["type"] == OTHERWISE[c["type"]] for o in out):
            continue
        kind = next((k for k in (c["type"], OTHERWISE.get(c["type"])) if k and ask(question(c, k, roster, sentences), 3).strip().lower().startswith("yes")), None)
        if kind and not any(o["type"] == kind and o["team"] == c["team"] and o["side"] == c["side"] and abs(o["t0"] - c["t0"]) < 2 for o in out):
            out.append({**c, "type": kind})
    return out


def tidy(text):
    """Speech-to-text leaves gaps: "get off , start", "106 -67"."""
    return re.sub(r"\s+([,.;:!?])", r"\1", re.sub(r"(\w) -(\w)", r"\1-\2", text)).strip()


def shown(call, sentences, around=9):
    """The words to show for a call: its sentence, or in a long one the part around what was asked about."""
    said, asked = sentences[call["line"]]["text"].split(), call["quote"].split()
    if len(said) <= 2 * around + 6:
        return tidy(" ".join(said))
    key = [announcer._norm_tokens(w) for w in said]
    first = max(range(len(said)), key=lambda i: sum(a == b for a, b in zip(key[i:], (announcer._norm_tokens(w) for w in asked), strict=False)))
    a, b = max(0, first - 4), min(len(said), first + len(asked) + 5)
    return ("… " if a else "") + tidy(" ".join(said[a:b])) + (" …" if b < len(said) else "")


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


def hear(video, roster, year, *, base, post=None, timeout=300.0, words=None):
    """{"words", "sentences", "calls", "seconds"}. ``words`` skips the listening, for a transcript that is already there."""
    post, start = post or announcer._http_post, time.perf_counter()
    if words is None:
        names = ", ".join(f"{t} {i['nickname']}" if i.get("nickname") else t for t, i in roster.items())
        hint = f"FIRST Robotics Competition match commentary. Teams: {names}. Terms: {', '.join(TERMS[year])}."
        got = announcer._call(post, f"{base}/v1/transcribe", {"media_path": str(video), "prompt": hint[:announcer.WHISPER_PROMPT_MAX_CHARS], "language": "en"}, timeout)
        words, _ = announcer.collapse_repeats(announcer._clean_words(got.get("words")))
    heard, sentences = time.perf_counter(), announcer.sentences_from_words(words)

    def ask(question, tokens):
        return announcer._call(post, f"{base}/v1/generate", {"prompt": question, "max_new_tokens": tokens}, timeout).get("text") or ""

    calls = checked(telling(roster, sentences, words) + choices(roster, sentences, words, ask), roster, sentences, ask)
    calls = [{**c, "quote": shown(c, sentences)} for c in once(calls)]
    return {"words": words, "sentences": sentences, "calls": calls,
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


def save(folder, heard, frames, fps, roster, ends=None, length=16.54):
    """Look the calls up in the solved paths and write calls.json beside them."""
    out = {**heard, "calls": join(heard["calls"], Seen(frames, fps, roster, ends, length=length))}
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
            "time_base": "video_s", "roster": heard["roster"], "words": heard["words"], "sentences": heard["sentences"], "dropped": [], "llm_truncated": False,
            "timing": {"asr_s": heard["seconds"]["listen"], "llm_s": heard["seconds"]["read"]},
            "events": [{"t0": c["t0"], "t1": c["t1"], "team": c["team"], "alliance": c["side"], "type": kinds.get(c["type"], c["type"]), "quote": c["quote"], "matched": True,
                        "cameras": {k: c[k] for k in ("verdict", "at", "until", "why")}} for c in heard["calls"] if c["team"]]}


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
