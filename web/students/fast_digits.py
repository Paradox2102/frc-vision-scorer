"""Opt-in S1 inference with static CUDA graphs and cached roster tokens.

FastDigitReader.read preserves the full DigitReader response. Pass with_read=False
to skip the unconstrained digit transcription, or call logits for a second decoder.
Call warmup before starting the clock on a match. Crops must be uint8 BGR.
"""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from threading import Lock

import numpy as np
import torch

from web.students.cuda_replay import CudaReplay
from web.students.digit_reader import (
    IMG_H,
    IMG_W,
    OTHER,
    DigitReader,
    apply_rule,
    preprocess_u8,
    roster_teams,
)


@lru_cache(maxsize=512)
def _encode_roster(tok, length, teams):
    if not teams or any(
        not isinstance(s, str) or not s.isascii() or not s.isdigit() or len(s) > length for s in teams
    ):
        raise ValueError("Expected a nonempty roster of digit strings within S1's length limit")
    return tok.encode(teams, length=length).numpy()


def _forward(model, rgb, tokens, with_read):
    """Tensor-only equivalent of PARSeq.score_strings and optionally PARSeq.greedy."""
    x = ((rgb.float() / 255.0 - 0.5) / 0.5).permute(0, 3, 1, 2)
    memory = model.encode(x.to(model.pos_queries.dtype))
    n, k, width = tokens.shape
    steps = width - 1
    mask = torch.ones((steps, steps), dtype=torch.bool, device=x.device).triu(1)
    flat = tokens.flatten(0, 1)
    out = model.decode(flat[:, :-1], memory.repeat_interleave(k, 0), mask, tgt_query_mask=mask)
    lp = model.head(out).float().log_softmax(-1)
    target = flat[:, 1:]
    token_lp = lp.gather(-1, target.clamp(max=lp.shape[-1] - 1).unsqueeze(-1)).squeeze(-1)
    scores = (token_lp * (target != model.tok.pad_id)).sum(1).view(n, k)
    if not with_read:
        return scores

    # No per-digit CPU synchronizations. Decode a fixed number of digits and
    # let decode_ids stop at the first EOS (the final forced EOS adds no digit).
    ids = torch.full((n, steps), model.tok.bos_id, dtype=torch.long, device=x.device)
    for j in range(1, steps):
        query = model.pos_queries[:, j - 1 : j].expand(n, -1, -1)
        out = model.decode(
            ids[:, :j], memory, mask[:j, :j], tgt_query=query, tgt_query_mask=mask[j - 1 : j, :j]
        )
        ids[:, j] = model.head(out)[:, 0].float().log_softmax(-1).argmax(-1)
    return torch.cat([scores, ids[:, 1:].float()], dim=1)


class FastDigitReader(DigitReader):
    """S1 with the checkpoint's original precision and decision rules."""

    def __init__(self, ckpt=None, device=None, batch=256, use_prior=None, *, cuda_graphs=True):
        if batch < 1:
            raise ValueError("batch must be positive")
        super().__init__(ckpt, device, batch, use_prior)
        self.cuda_graphs = bool(cuda_graphs and self.half)
        self._plans = OrderedDict()
        self._lock = Lock()

    def _plan(self, n, k, with_read):
        if not self.cuda_graphs or k not in (3, 6) or n > 256:
            return None
        # Padding up to the nearest size can change fp16 kernels and decisions.
        key = n, k, with_read
        if key not in self._plans:
            if len(self._plans) >= 8:
                self._plans.popitem(last=False)
            images = torch.zeros((n, IMG_H, IMG_W, 3), dtype=torch.uint8, pin_memory=True)
            tokens = torch.zeros((n, k, self.model.max_label_length + 2), dtype=torch.long, pin_memory=True)
            self._plans[key] = CudaReplay(
                self.model.pos_queries.device,
                lambda x, t: _forward(self.model, x, t, with_read),
                images,
                tokens,
            )
        self._plans.move_to_end(key)
        return self._plans[key]

    def _batch(self, crops, teams, with_read):
        n, k = len(teams), max(map(len, teams))
        model = self.model
        plan = self._plan(n, k, with_read)
        if plan:
            rgb, tokens = plan.host
        else:
            rgb = torch.empty((n, IMG_H, IMG_W, 3), dtype=torch.uint8)
            tokens = torch.zeros((n, k, model.max_label_length + 2), dtype=torch.long)
        images, ids = rgb.numpy(), tokens.numpy()
        for i, (crop, names) in enumerate(zip(crops, teams, strict=True)):
            if crop.dtype != np.uint8:
                raise ValueError("Expected uint8 BGR crops")
            images[i] = preprocess_u8(crop, self.trim)
            encoded = _encode_roster(model.tok, model.max_label_length, tuple(names))
            ids[i, : len(names)] = encoded
            if len(names) < k:
                ids[i, len(names) :] = encoded[0]
        if plan:
            result = plan.run()
        else:
            device = model.pos_queries.device
            result = _forward(model, rgb.to(device), tokens.to(device), with_read).cpu().numpy()
        scores = result[:, :k].astype(np.float64)
        for row, names in zip(scores, teams):
            row[len(names) :] = -1e9
        reads = (
            [model.tok.decode_ids(row) for row in result[:, k:].astype(int).tolist()]
            if with_read
            else [None] * n
        )
        return scores, reads

    @torch.inference_mode()
    def scores(self, crops_bgr, rosters, with_read=False):
        """Return team lists, raw sequence log-likelihoods and optional free digit strings."""
        teams = [roster_teams(r) for r in rosters]
        if len(teams) != len(crops_bgr):
            raise ValueError("Expected one roster per crop")
        lp, reads = [], []
        # Pinned input buffers cannot be overwritten until the CPU result is ready.
        with self._lock:
            for i in range(0, len(teams), self.batch):
                sl = slice(i, i + self.batch)
                scores, digits = self._batch(crops_bgr[sl], teams[sl], with_read)
                lp.extend(scores)
                reads.extend(digits)
        return teams, lp, reads

    def _corrected(self, teams, rows):
        width = max(map(len, teams), default=0)
        raw = np.full((len(rows), width), -1e9)
        for i, row in enumerate(rows):
            raw[i, : len(row)] = row
        if self.prior is None:
            return raw
        with self._lock:
            # Preserve DigitReader.read's first-encounter batch shapes. Regrouping
            # new numbers changes fp16 rounding in the prior's decoder.
            for roster in teams:
                if any(t not in self.prior.cache for t in roster):
                    self.prior.logp(roster)
            return self.prior.correct(raw, teams)

    def logits(self, crops_bgr, rosters):
        """Prior-corrected [N,K] float64 scores before temperature and colour. Padding is -1e9."""
        teams, rows, _ = self.scores(crops_bgr, rosters)
        return self._corrected(teams, rows)

    def warmup(self, roster, sizes=(1, 6), *, with_read=False):
        """Prepare the prior and logits plans. Use with_read=True to warm up full reads."""
        blank = np.zeros((IMG_H, IMG_W, 3), np.uint8)
        for n in sizes:
            self.read([blank] * n, [roster] * n, with_read=with_read)

    def read(self, crops_bgr, rosters, colours=None, use_colour=None, *, with_read=True):
        """Same decisions as DigitReader.read. Set with_read=False to leave 'read' as None."""
        if not len(crops_bgr):
            return []
        rosters = list(rosters)
        colours = list(colours) if colours is not None else [None] * len(rosters)
        if len(colours) != len(crops_bgr):
            raise ValueError("Expected one colour per crop")
        use_colour = self.use_colour if use_colour is None else use_colour
        rule = self.rules["colour" if use_colour else "plain"]
        teams, raw, reads = self.scores(crops_bgr, rosters, with_read=with_read)
        lp = self._corrected(teams, raw)
        picks, probs = apply_rule(lp, teams, rosters, colours, rule)
        return [
            {
                "probs": {**{t: float(p[j]) for j, t in enumerate(names)}, OTHER: float(p[-1])},
                "team": names[k] if k >= 0 else None,
                "p": float(p.max()),
                "abstain": bool(k < 0),
                "read": digits,
                "roster_mass": float(np.exp(row[: len(names)]).sum()),
            }
            for names, k, p, digits, row in zip(teams, picks, probs, reads, raw, strict=True)
        ]
