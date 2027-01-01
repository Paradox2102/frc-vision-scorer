"""Train a small call reader: python -m scripts.onepass.calls_train DATA.json OUT.pt [folds] [world]

DATA: [{"match", "roster", "sentences", "labels": [[line, team, kind], ...]}], with sentences as web/announcer.py makes them. A kind with a
question mark ("stuck?") is not used either way. calls_extra.txt adds hand-written sentences for what is said too rarely. With folds it first
trains on some matches and tests on the others. The two limits of every kind come from that: above the upper one a call stands by itself,
above the lower one it needs the cameras. About 5 minutes on an RTX 3090.

"world" trains the reader for events outside the US. Its DATA has the same matches again in other languages, under the same match name, so that
no match is in both halves of a test. "skip": lines lost in translation. "often": how many times as often to show a match. Hand-written lines in other
languages are matches called written_*, with "only" the robot they are about.
"""

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from web.device import best_device
from web.field.onepass import calls, reader

EXTRA = Path(__file__).with_name("calls_extra.txt")
GROUPS = {"stopped": ("dead", "stuck"), "freed": ("freed",), "broken": ("broken",), "tipped": ("tipped",), "defends": ("defends",), "defended": ("defended",), "climb": ("climbing", "climbed")}


def written():
    """Rows' data for the hand-written sentences: each four times, with other robots in the free places."""
    teams, out = [str(1000 + i) for i in range(6)], []
    for i, line in enumerate(x for x in EXTRA.read_text().splitlines() if x and x[0] != "#"):
        kinds, text = line.split(": ", 1)
        for turn in range(4):
            rng = np.random.default_rng([i, turn])
            mine, theirs = (teams[:3], teams[3:]) if turn % 2 else (teams[3:], teams[:3])
            me, mate, _ = rng.permutation(mine)
            who = {"ME": str(me), "MATE": str(mate), "FOE": str(rng.choice(theirs)), "WHO": str(rng.choice([mate, *theirs]))}
            said = [" ".join(re.sub(r"^(ME|MATE|FOE|WHO)\b", lambda m: who[m[0]], w) for w in part.split()) for part in text.split(" / ")]
            out.append({"match": f"written_{i}", "roster": {t: {"alliance": "red" if t in teams[:3] else "blue", "nickname": "", "aliases": []} for t in teams},
                        "sentences": [{"text": s} for s in said], "labels": [[len(said) - 1, str(me), k] for k in kinds.split(", ") if k != "none"], "only": str(me)})
    return out


def english():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from transformers import BertModel

    name = "sentence-transformers/all-MiniLM-L6-v2"
    body, tokenizer = BertModel.from_pretrained(name, add_pooling_layer=False), Tokenizer.from_file(hf_hub_download(name, "tokenizer.json"))
    tokenizer.no_padding()
    return {"state": body.state_dict(), "config": body.config.to_dict(), "tokenizer": tokenizer.to_str(), "words": tokenizer.get_vocab()}


def worldwide():
    """paraphrase-multilingual-MiniLM-L12-v2 (Apache 2.0) without the word pieces of alphabets that no announcer of ours speaks."""
    from huggingface_hub import hf_hub_download
    from transformers import BertModel

    name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    body, layout = BertModel.from_pretrained(name, add_pooling_layer=False), json.loads(Path(hf_hub_download(name, "tokenizer.json")).read_text())
    return trimmed(body.state_dict(), body.config.to_dict(), layout)


OURS = re.compile(r"[\u0000-\u024f\u0300-\u036f\u0590-\u05ff\u1e00-\u1eff\u2000-\u22ff\u2581\u3000-\u303f\u3400-\u9fff\uff00-\uffef]*")  # Latin, Hebrew, Chinese, signs


def trimmed(state, config, layout):
    pieces = layout["model"]["vocab"]
    kept = [i for i, (piece, _) in enumerate(pieces) if i > 3 and OURS.fullmatch(piece) and piece != "<mask>"]
    free = ["[PAD]", "[ME]", "[PARTNER]", "[OPPONENT]", "[STOP]", "<unk>"]
    old = {piece: i for i, (piece, _) in enumerate(pieces)}
    rows = [old["<pad>"], old["▁robot"], old["▁partner"], old["▁rival"], old["</s>"], old["<unk>"], *kept]
    model = {**layout["model"], "vocab": [*([f, 0.0] for f in free), *(pieces[i] for i in kept)], "unk_id": 5}
    layout = {**layout, "model": model, "added_tokens": [], "post_processor": None, "truncation": None, "padding": None}
    state = {**state, "embeddings.word_embeddings.weight": state["embeddings.word_embeddings.weight"][rows].clone()}
    return {"state": state, "config": {**config, "vocab_size": len(rows)}, "tokenizer": json.dumps(layout, ensure_ascii=False), "stop": 4}


def fresh(start, drop):
    """A net with the weights of the English model, and a first idea of the three words it did not have."""
    net = reader.CallNet(start["config"], drop)
    state = {k: v.float() for k, v in start["state"].items()}
    words = state["embeddings.word_embeddings.weight"]
    for place, word in ((reader.ME, "robot"), (reader.PARTNER, "partner"), (reader.OPPONENT, "opponent")) if "words" in start else ():
        words[place] = words[start["words"][word]]
    kinds = state["embeddings.token_type_embeddings.weight"]
    state["embeddings.token_type_embeddings.weight"] = kinds[:1].repeat(reader.BEFORE + 1, 1)
    net.body.load_state_dict(state)
    return net


def prepared(data, words):
    """Rows of (match, line, team, numbers, back, wanted, weight per kind)."""
    out, lost = [], 0
    for d in data:
        read = words.match(d["sentences"], d["roster"])
        asked = reader.candidates(read)
        want, weight = {a: np.zeros(len(calls.KINDS), np.float32) for a in asked}, {a: np.ones(len(calls.KINDS), np.float32) for a in asked}
        for n, team, kind in d["labels"]:
            if (n, team) not in want:
                lost += 1
                continue
            i = calls.KINDS.index(kind.rstrip("?"))
            want[n, team][i], weight[n, team][i] = (0, 0) if kind.endswith("?") else (1, 1)
        gone = {n + k for n in d.get("skip", ()) for k in range(reader.BEFORE + 1)}  # a line that was lost in translation, and those that lean on it
        asked = [a for a in asked if a[0] not in gone]
        asked = [a for a in asked if d.get("only") in (None, a[1]) and (not d.get("only") or a[0] == len(read) - 1)]  # nobody wrote down what a made-up sentence says about the others
        out += [(d["match"], n, team, *words.about(read, n, team, d["roster"]), want[n, team], weight[n, team], d.get("often", 1)) for n, team in asked]
    print(f"{len(data)} matches, {len(out)} robots in sentences, {sum(r[5].any() for r in out)} with something said, {lost} labels for robots that are not named nearby", flush=True)
    return out


def train(rows, start, device, seed=0, epochs=8, batch=64, rate=1e-4, drop=0.1):
    torch.manual_seed(seed)
    net = fresh(start, drop).to(device).train()
    best = torch.optim.AdamW([{"params": net.body.parameters(), "lr": rate}, {"params": net.leave.parameters(), "lr": rate * 8}], weight_decay=0.02)
    all_ids, all_back = reader.stacked([(r[3], r[4]) for r in rows], device)
    all_want, all_weight = (torch.tensor(np.stack([r[k] for r in rows]), device=device) for k in (5, 6))
    chance = (1.0 + 2.0 * all_want.any(1)) * torch.tensor([float(r[7]) for r in rows], device=device)
    steps = epochs * len(rows) // batch
    plan = torch.optim.lr_scheduler.OneCycleLR(best, [rate, rate * 8], total_steps=steps, pct_start=0.15)
    for some in torch.multinomial(chance, steps * batch, replacement=True).view(steps, batch):
        ids, back, want, weight = (x[some] for x in (all_ids, all_back, all_want, all_weight))
        gone = (torch.rand(ids.shape, device=device) < 0.1) & (ids > reader.OPPONENT) & (ids != reader.STOP)  # a word it did not hear
        far = (torch.rand(batch, 1, device=device) < 0.15) & (back > 0) & ~((ids == reader.ME) & (back > 0)).any(1, keepdim=True)  # and at times nothing of what came before
        ids = ids.masked_fill(gone | far, reader.PAD)
        longest = int((ids != reader.PAD).any(0).nonzero().max()) + 1
        ids, back = ids[:, :longest], back[:, :longest]
        with torch.autocast(device.split(":")[0], torch.bfloat16, enabled=device.startswith("cuda")):
            answer = net(ids, back).float()
        loss = (F.binary_cross_entropy_with_logits(answer, want * 0.96 + 0.01, reduction="none") * weight).sum(1).mean()
        best.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        plan.step()
    return net.eval()


@torch.inference_mode()
def chances(nets, rows, device, batch=512):
    return np.concatenate([torch.stack([n(*reader.stacked([(r[3], r[4]) for r in rows[i:i + batch]], device)).sigmoid() for n in nets]).mean(0).cpu().numpy() for i in range(0, len(rows), batch)])


def grouped(values):
    return np.stack([values[:, [calls.KINDS.index(k) for k in kinds]].max(1) for kinds in GROUPS.values()], 1)


def curve(p, y):
    order = np.argsort(-p)
    hit = np.cumsum(y[order])
    return hit / np.arange(1, len(p) + 1), hit / max(1, y.sum()), p[order]


def report(p, rows, levels=(0.85, 0.6)):
    """Average precision, and what is found above the two limits, per group of kinds."""
    y, known = grouped(np.stack([r[5] for r in rows])), grouped(np.stack([r[6] for r in rows])) > 0
    p, limits = grouped(p), {}
    for g, name in enumerate(GROUPS):
        right, found, at = curve(p[known[:, g], g], y[known[:, g], g])
        steps = np.diff(np.concatenate([[0], found]))
        ok = [np.flatnonzero(right[4:] >= level) + 4 for level in levels]  # not from the first few alone
        limits[name] = [round(float(at[o[-1]]), 3) if len(o) else 0.8 for o in ok] if y[:, g].any() else [0.8, 0.5]
        limits[name][1] = min(limits[name])
        shares = [f"{float(found[o[-1]]) if len(o) else 0:.0%}" for o in ok]
        print(f"  {name:9s} {int(y[:, g].sum()):5d} said   average precision {float((right * steps).sum()):.3f}   found at {levels[0]:.0%} right: {shares[0]}, at {levels[1]:.0%} right: {shares[1]}   limits {limits[name]}", flush=True)
    return limits


def main(data, out, folds="4", world=""):
    from tokenizers import Tokenizer

    device, begun, start, epochs = best_device(), time.time(), worldwide() if world else english(), 3 if world else 8
    words, limits = reader.Words(Tokenizer.from_str(start["tokenizer"]), start.get("stop", reader.STOP)), {}
    rows, extra = prepared(json.loads(Path(data).read_text()), words), prepared(written(), words)
    rows, extra = [r for r in rows if not r[0].startswith("written")], extra + [r for r in rows if r[0].startswith("written")]
    if int(folds):
        matches = sorted({r[0] for r in rows})
        np.random.default_rng(1).shuffle(matches)
        fold = {m: i % int(folds) for i, m in enumerate(matches)}
        p = np.zeros((len(rows), len(calls.KINDS)), np.float32)
        for f in range(int(folds)):
            test = [i for i, r in enumerate(rows) if fold[r[0]] == f]
            p[test] = chances([train([r for r in rows if fold[r[0]] != f] + extra, start, device, epochs=epochs)], [rows[i] for i in test], device)
            print(f"  part {f + 1} of {folds}, {time.time() - begun:.0f} s", flush=True)
        limits = report(p, rows)
        if world:  # what real announcers say is harder than a translation: their matches (shown more often) decide, where they say enough
            real = [i for i, r in enumerate(rows) if r[7] > 1]
            own, enough = report(p[real], [rows[i] for i in real]), grouped(np.stack([rows[i][5] for i in real])).sum(0) >= 25
            limits.update({name: own[name] for name, ok in zip(GROUPS, enough, strict=True) if ok})
        np.save(Path(out).with_suffix(".npy"), p)
    net = train(rows + extra, start, device, epochs=epochs)
    state = net.state_dict()
    torch.save({"tokenizer": start["tokenizer"], "config": start["config"], "stop": start.get("stop", reader.STOP), "limits": {k: limits.get(name, [0.8, 0.3]) for name, kinds in GROUPS.items() for k in kinds},
                "nets": [reader.packed(state) if world else {k: v.half().cpu() for k, v in state.items()}]}, out)
    print(f"saved, {Path(out).stat().st_size / 1e6:.0f} MB, {time.time() - begun:.0f} s")


if __name__ == "__main__":
    main(*sys.argv[1:])
