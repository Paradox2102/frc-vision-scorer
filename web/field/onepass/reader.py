"""What a sentence of the announcer says about one robot. A tiny network in place of a language model.

It never sees a name: the robot in question is "me" and the others are partners and opponents, so what it learns holds for every team.
It reads the sentence and the two before it, because "they" is often who was named there. There are two: one for English, from
all-MiniLM-L6-v2, and one for the rest of the world, from paraphrase-multilingual-MiniLM-L12-v2 (both Apache 2.0). Both knew their
languages already and were trained further on what announcers say."""

import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from web.device import best_device
from web.field.onepass import calls

MODEL = Path(__file__).resolve().parents[3] / "models/onepass/calls.pt"
WORLD = MODEL.with_name("calls_world.pt")
PAD, ME, PARTNER, OPPONENT = range(4)  # the first places of both vocabularies
STOP = 102  # ends a sentence, unless the model says otherwise
VECTORS = "body.embeddings.word_embeddings.weight"
LONGEST, BEFORE = 112, 2  # word pieces, and sentences before the one in question


SPOKEN = {"7039": ("EXO", "איקסו", "אקסו", "איקסאו")}  # how a name is said that cannot be read: theirs is ❌⭕


def world_names(roster, rare):
    """names() and more, for events outside the US: three capital letters ("DRC"), either half of a name ("Onyx", "Glue Gun"), and SPOKEN."""
    out = names(roster, rare)
    for team, info in roster.items():
        nick = info.get("nickname") or ""
        parts = [p.strip() for p in re.split(r" - |[&/()]| in memory of ", nick)]
        parts += [re.split(r"(?<=[a-z])(?=[A-Z])", p)[0] for p in parts if " " not in p]
        for part in [p for p in parts if len(p) > 3 or (len(p) == 3 and p.isupper())] + list(SPOKEN.get(team, ())):
            short = calls.plain(part)
            if short and (len(short.split()) > 1 or part.isupper() or team in SPOKEN or rare(short)) and not any(
                    short.replace(" ", "") in calls.plain(o.get("nickname") or "").replace(" ", "") for t, o in roster.items() if t != team):
                out[team].setdefault(short.replace(" ", ""), len(short.split()))
    return out


def names(roster, rare):
    """{team: names it may be called by}, without spaces. Besides those of the roster the start of a long name ("Robot Dolphins", "Galaxia") if no
    other robot's name has it, spelled-out letters ("R. I. C. E." is said as one word) and "quad 7" for 7777. ``rare``: is this no common word?"""
    out = {}
    for team, info in roster.items():
        full = [calls.plain(a) for a in [info.get("nickname") or "", *(info.get("aliases") or [])]]
        out[team] = {f.replace(" ", ""): len(f.split()) for f in full if len(f) >= 4}
        first = re.split(r" in memory of | - | \(|/|, ", info.get("nickname") or "")[0]
        letters = re.sub(r"\b(\w) (?=\w\b)", r"\1", calls.plain(first)).split()
        said = [w for i, w in enumerate(letters) if w != team and (i or w not in ("team", "the"))]
        for n in range(1, len(said) + 1):
            short = "".join(said[:n])
            if (n == len(said) and len(short) > 3 or n > 1 and len(short) > 7 or n == 1 and len(short) > 4 and rare(short)) and not any(
                    short in "".join(calls.plain(o.get("nickname") or "").split()) for t, o in roster.items() if t != team):
                out[team].setdefault(short, n)
        if len(team) > 2 and len(set(team)) == 1:
            out[team][{3: "triple", 4: "quad", 5: "quintuple"}[len(team)] + team[0]] = 2
    return out


EACH = re.compile(r"[\u3400-\u9fff]|[^\s\u3400-\u9fff]+")  # a word, or one Chinese character
GLUED = re.compile(r"^(?:[ld]|qu)['\u2019](?=\w{3})|^[\u05d0-\u05ea]{1,3}[-\u05be\u2013]?(?=[0-9A-Za-z])|(?<=\w\w)['\u2019][^\W\u05d0-\u05ea]{0,4}\W*$|['\u2019]s?\W*$", re.I)  # Hebrew puts "and", "the", "to" before a number, others an ending behind it
HEBREW = dict(zip("אבגדהוזחטיכךלמםנןסעפףצץקרשת", " bgd  s t kklmmnns ppsskrst", strict=True))
LATIN = str.maketrans({**dict.fromkeys("aeiouyhw", ""), "c": "k", "q": "k", "v": "b", "f": "p", "x": "ks", "j": "g", "z": "s"})


@lru_cache(20_000)
def bones(word):
    """The consonants of a word, alike for a Latin name and for how it is written in Hebrew: PRIMO and פרימו are both "prm"."""
    word = re.sub("^וו", "ב", word)
    out = "".join(HEBREW.get(c, c) for c in word).replace(" ", "").translate(LATIN)
    return re.sub(r"(.)\1+", r"\1", out)


def like_bones(got, want):
    """Do a word in Hebrew letters and a Latin name have the same consonants? In a long one a single one may be missing."""
    a, b = bones(got), bones(want)
    return len(b) > 2 and (a == b or len(b) > 3 and got[0] in "לבשמכ" and bones(got[1:]) == b or min(len(a), len(b)) > 4 and SequenceMatcher(None, a, b).ratio() > 0.9)


def spans(text, roster, known):
    """A sentence in parts: [(start, end, team or None)]. A robot's name or number is a part by itself, the words between them are one."""
    words = [(m.start(), m.end()) for m in EACH.finditer(text)]
    said, out, i = [calls.plain(GLUED.sub("", GLUED.sub("", text[a:b]))).replace(" ", "") for a, b in words], [], 0
    while i < len(words):
        best = (0, 0, None)  # how alike, how many words, team
        for size in range(1, min(7, len(words) - i) + 1):
            if not said[i] or not said[i + size - 1]:
                continue
            got = "".join(said[i:i + size])
            hebrew = "\u05d0" <= got[0] <= "\u05ea"
            for team in roster:
                near = max([1.0 if got == want else calls.alike(got, want) if abs(size - n) < 2 else 0.0 for want, n in known[team].items()] + [float(got == team and size < 5)])
                if hebrew and not near and size < 4:
                    near = 0.9 * any(like_bones(got, want) for want in known[team])
                if near:
                    best = max(best, (near, size, team))
        size = max(1, best[1])
        a, b = words[i][0], words[i + size - 1][1]
        if best[2] is None and out and out[-1][2] is None:
            out[-1] = (out[-1][0], b, None)
        else:
            out.append((a, b, best[2]))
        i += size
    return out


class Words:
    """Sentences to numbers."""

    def __init__(self, tokenizer, stop=STOP):
        self.tokenizer, self.stop, self.names = tokenizer, stop, names if stop == STOP else world_names

    def pieces(self, words):
        return self.tokenizer.encode(words, add_special_tokens=False).ids

    def known(self, roster):
        return self.names(roster, lambda word: len(self.pieces(word)) > 1)

    def match(self, sentences, roster):
        known = self.known(roster)
        return [[([], team) if team else (self.pieces(s["text"][a:b]), None) for a, b, team in spans(s["text"], roster, known)] for s in sentences]

    def about(self, read, n, team, roster):
        """(numbers, how many sentences back each one is) of sentence n for one robot. What does not fit is cut at the far end."""
        side, ids, back = roster[team]["alliance"], [], []
        for k in range(max(0, n - BEFORE), n + 1):
            row = []
            for some, who in read[k]:
                row += some if who is None else [ME if who == team else PARTNER if roster[who]["alliance"] == side else OPPONENT]
            row.append(self.stop)
            ids, back = ids + row, back + [n - k] * len(row)
        return ids[-LONGEST:], back[-LONGEST:]


def candidates(read):
    """(sentence, team) for every robot named in a sentence or in the two before it."""
    named = [list(dict.fromkeys(who for _, who in row if who)) for row in read]
    return [(n, team) for n in range(len(read)) for team in dict.fromkeys(t for k in range(n, max(-1, n - BEFORE - 1), -1) for t in named[k])]


class CallNet(nn.Module):
    def __init__(self, config, drop=0.1):
        from transformers import BertConfig, BertModel

        super().__init__()
        self.body = BertModel(BertConfig(**{**config, "type_vocab_size": BEFORE + 1, "hidden_dropout_prob": drop, "attention_probs_dropout_prob": drop}), add_pooling_layer=False)
        width = config["hidden_size"] * 3
        self.leave = nn.Sequential(nn.LayerNorm(width), nn.Dropout(drop), nn.Linear(width, len(calls.KINDS)))

    def forward(self, ids, back):
        x = self.body(ids, attention_mask=(ids != PAD).long(), token_type_ids=back).last_hidden_state

        def mean(where):
            where = where[..., None].to(x.dtype)
            return (x * where).sum(1) / where.sum(1).clamp(min=1)

        return self.leave(torch.cat([mean((back == 0) & (ids != PAD)), mean(ids == ME), mean((ids == ME) & (back == 0))], -1))


def stacked(rows, device):
    size = max(len(ids) for ids, _ in rows)
    ids, back = (torch.zeros(len(rows), size, dtype=torch.long) for _ in range(2))
    for i, (a, b) in enumerate(rows):
        ids[i, :len(a)], back[i, :len(b)] = torch.tensor(a), torch.tensor(b)
    return ids.to(device), back.to(device)


def packed(state):
    """The weights as they are stored: half precision, and the many word vectors in a byte per number."""
    out = {k: v.half().cpu() for k, v in state.items()}
    words = state[VECTORS].float().cpu()
    size = words.abs().amax(1, keepdim=True).clamp(min=1e-6) / 127
    del out[VECTORS]
    return {**out, "small.words": (words / size).round().to(torch.int8), "small.size": size}


def unpacked(state):
    return {VECTORS: state["small.words"].float() * state["small.size"].float()} if "small.words" in state else {}


class Reader:
    """Several small nets that learned the same from different starts. Their mean is steadier than any one."""

    def __init__(self, path=MODEL, device=None):
        from tokenizers import Tokenizer

        kept = torch.load(path, map_location="cpu", weights_only=True)
        self.device = device or best_device()
        self.words, self.limits, self.nets = Words(Tokenizer.from_str(kept["tokenizer"]), kept.get("stop", STOP)), kept["limits"], []
        for state in kept["nets"]:
            net = CallNet(kept["config"])
            net.load_state_dict({k: v.float() for k, v in state.items() if not k.startswith("small.")} | unpacked(state))
            self.nets.append(net.eval().to(self.device))

    def known(self, roster):
        return self.words.known(roster)

    @torch.inference_mode()
    def chances(self, sentences, roster, batch=256):
        """[(sentence, team)] and for each the chance of every one of calls.KINDS."""
        read = self.words.match(sentences, roster)
        asked = candidates(read)
        rows = [self.words.about(read, n, team, roster) for n, team in asked]
        out = [torch.stack([net(*stacked(rows[i:i + batch], self.device)).float().sigmoid() for net in self.nets]).mean(0).cpu().numpy() for i in range(0, len(rows), batch)]
        return asked, np.concatenate(out) if out else np.zeros((0, len(calls.KINDS)))
