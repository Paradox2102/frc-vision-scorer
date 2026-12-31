"""What a sentence of the announcer says about one robot. A tiny network in place of a language model.

It never sees a name: the robot in question is "me" and the others are partners and opponents, so what it learns holds for every team.
It reads the sentence and the two before it, because "they" is often who was named there. The body is all-MiniLM-L6-v2 (Apache 2.0), a model
of 22 million weights that already knew English, trained further on 390 matches."""

import re
from pathlib import Path

import numpy as np
import torch
from torch import nn

from web.device import best_device
from web.field.onepass import calls

MODEL = Path(__file__).resolve().parents[3] / "models/onepass/calls.pt"
PAD, ME, PARTNER, OPPONENT = range(4)  # the first places of the vocabulary, which are free in this model
STOP = 102  # ends a sentence
LONGEST, BEFORE = 112, 2  # word pieces, and sentences before the one in question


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


def spans(text, roster, known):
    """The words of a sentence with every robot's name or number replaced by its team: [(word, team or None)]."""
    words = text.split()
    said, out, i = [calls.plain(re.sub(r"['’]s?\W*$", "", w)).replace(" ", "") for w in words], [], 0
    while i < len(words):
        best = (0, 0, None)  # how alike, how many words, team
        for size in range(1, min(7, len(words) - i) + 1):
            if not said[i] or not said[i + size - 1]:
                continue
            got = "".join(said[i:i + size])
            for team in roster:
                near = max([1.0 if got == want else calls.alike(got, want) if abs(size - n) < 2 else 0.0 for want, n in known[team].items()] + [float(got == team and size < 5)])
                if near:
                    best = max(best, (near, size, team))
        size = max(1, best[1])
        out.append((" ".join(words[i:i + size]), best[2]))
        i += size
    return out


class Words:
    """Sentences to numbers. Keeps the spans and word pieces of a match, which every robot's question uses again."""

    def __init__(self, tokenizer):
        self.tokenizer, self.kept = tokenizer, {}

    def pieces(self, word):
        if word not in self.kept:
            self.kept[word] = self.tokenizer.encode(word, add_special_tokens=False).ids
        return self.kept[word]

    def match(self, sentences, roster):
        known = names(roster, lambda word: len(self.pieces(word)) > 1)
        return [[([], team) if team else (self.pieces(word), None) for word, team in spans(s["text"], roster, known)] for s in sentences]

    def about(self, read, n, team, roster):
        """(numbers, how many sentences back each one is) of sentence n for one robot. What does not fit is cut at the far end."""
        side, ids, back = roster[team]["alliance"], [], []
        for k in range(max(0, n - BEFORE), n + 1):
            row = []
            for some, who in read[k]:
                row += some if who is None else [ME if who == team else PARTNER if roster[who]["alliance"] == side else OPPONENT]
            row.append(STOP)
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


class Reader:
    """Several small nets that learned the same from different starts. Their mean is steadier than any one."""

    def __init__(self, path=MODEL, device=None):
        from tokenizers import Tokenizer

        kept = torch.load(path, map_location="cpu", weights_only=True)
        self.device = device or best_device()
        self.words, self.limits, self.nets = Words(Tokenizer.from_str(kept["tokenizer"])), kept["limits"], []
        for state in kept["nets"]:
            net = CallNet(kept["config"])
            net.load_state_dict({k: v.float() for k, v in state.items()})
            self.nets.append(net.eval().to(self.device))

    @torch.inference_mode()
    def chances(self, sentences, roster, batch=256):
        """[(sentence, team)] and for each the chance of every one of calls.KINDS."""
        read = self.words.match(sentences, roster)
        asked = candidates(read)
        rows = [self.words.about(read, n, team, roster) for n, team in asked]
        out = [torch.stack([net(*stacked(rows[i:i + batch], self.device)).float().sigmoid() for net in self.nets]).mean(0).cpu().numpy() for i in range(0, len(rows), batch)]
        return asked, np.concatenate(out) if out else np.zeros((0, len(calls.KINDS)))
