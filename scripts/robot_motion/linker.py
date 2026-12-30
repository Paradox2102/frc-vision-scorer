"""Lightweight inference for same-alliance continuation and rejection."""

import torch
from torch import nn


class Linker(nn.Module):
    """Shared weights across candidates. A fourth, fixed logit means no match."""

    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def forward(self, x, valid):
        raw = self.score(x).squeeze(-1).masked_fill(~valid, -torch.inf)
        return torch.cat((raw, torch.zeros_like(raw[:, :1])), 1)


def load(path):
    model = Linker()
    model.load_state_dict(
        torch.load(path, weights_only=True, map_location="cpu")["linker"]
    )
    return model.eval()
