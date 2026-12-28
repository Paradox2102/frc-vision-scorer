# PARSeq model code vendored from https://github.com/baudm/parseq (strhub/models/parseq/
# model.py and modules.py), commit at HEAD on 2026-11-11.
#
#   Scene Text Recognition Model Hub
#   Copyright 2022 Darwin Bautista
#   Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file
#   except in compliance with the License. You may obtain a copy of the License at
#   https://www.apache.org/licenses/LICENSE-2.0
#   Unless required by applicable law or agreed to in writing, software distributed under the
#   License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
#
# Changes from upstream include slicing checkpoint rows for digit strings.
"""Offline checkpoint conversion and unconstrained PARSeq evaluation."""
from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import Tensor

from web.students.parseq import IMG_H, IMG_W, DigitTokenizer, PARSeq

PRETRAINED_URL = "https://github.com/baudm/parseq/releases/download/v1.0.0/parseq-bb5792a6.pt"
PRETRAINED_CHARSET = ("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                      "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
BASE_CFG = dict(img_size=(IMG_H, IMG_W), patch_size=(4, 8), embed_dim=384, enc_num_heads=6,
                enc_mlp_ratio=4, enc_depth=12, dec_num_heads=12, dec_mlp_ratio=4, dec_depth=1,
                dropout=0.1)


def decode_ids(tokenizer: DigitTokenizer, ids: Sequence[int]) -> str:
    s = []
    for i in ids:
        if i == tokenizer.eos_id or i > 10:
            break
        s.append(tokenizer.charset[i - 1])
    return "".join(s)


def from_pretrained(state_dict: Optional[dict] = None, max_label_length: int = 6,
                    **kw) -> PARSeq:
    """Base PARSeq weights with the 94-char vocab sliced down to [E] 0-9 [B] [P]."""
    if state_dict is None:
        state_dict = torch.hub.load_state_dict_from_url(PRETRAINED_URL, map_location="cpu",
                                                        check_hash=True)
    m = PARSeq(max_label_length=max_label_length, **kw)
    sd = dict(state_dict)
    n_chars = len(PRETRAINED_CHARSET)
    digit_rows = [1 + PRETRAINED_CHARSET.index(c) for c in DigitTokenizer.charset]
    # upstream embedding layout: [E]=0, chars 1..94, [B]=95, [P]=96; head: [E]=0, chars 1..94
    sd["text_embed.embedding.weight"] = sd["text_embed.embedding.weight"][
        [0] + digit_rows + [n_chars + 1, n_chars + 2]]
    sd["head.weight"] = sd["head.weight"][[0] + digit_rows]
    sd["head.bias"] = sd["head.bias"][[0] + digit_rows]
    sd["pos_queries"] = sd["pos_queries"][:, :max_label_length + 1]
    m.load_state_dict(sd)
    return m


@torch.no_grad()
def greedy(model: PARSeq, memory: Tensor) -> tuple:
    """Greedy AR decode -> (strings, sequence log-prob of each string)."""
    bs, dev = memory.shape[0], memory.device
    steps = model.max_label_length + 1
    mask = torch.triu(torch.ones((steps, steps), dtype=torch.bool, device=dev), 1)
    tgt_in = torch.full((bs, steps), model.tok.pad_id, dtype=torch.long, device=dev)
    tgt_in[:, 0] = model.tok.bos_id
    lp_tot = torch.zeros(bs, device=dev)
    done = torch.zeros(bs, dtype=torch.bool, device=dev)
    pos = model.pos_queries[:, :steps].expand(bs, -1, -1)
    out_ids = []
    for i in range(steps):
        j = i + 1
        o = model.decode(tgt_in[:, :j], memory, mask[:j, :j], tgt_query=pos[:, i:j],
                        tgt_query_mask=mask[i:j, :j])
        lp = model.head(o)[:, 0].float().log_softmax(-1)
        if i == steps - 1:            # force [E] at the last slot
            nxt = torch.full((bs,), model.tok.eos_id, dtype=torch.long, device=dev)
        else:
            nxt = lp.argmax(-1)
        lp_tot = lp_tot + torch.where(done, torch.zeros_like(lp_tot), lp.gather(1, nxt[:, None])[:, 0])
        done = done | (nxt == model.tok.eos_id)
        out_ids.append(nxt)
        if j < steps:
            tgt_in[:, j] = nxt
        if bool(done.all()):
            break
    ids = torch.stack(out_ids, 1).tolist()
    return [decode_ids(model.tok, r) for r in ids], lp_tot
