"""Inference networks shared by the scorer worker and offline trainers."""

from __future__ import annotations

import math
from pathlib import Path

BACKBONE = "timm/vit_small_patch16_dinov3.lvd1689m"
EMB_DIM = 128
POOLS = ("cls", "cls_attn", "cls_parts")
HEADS = ("mlp", "bnneck", "linear")


def build_net(
    pretrained: bool = True,
    train_blocks: int = 4,
    dim: int = EMB_DIM,
    hidden: int = 512,
    pool: str = "cls",
    head: str = "mlp",
    head_dropout: float = 0.0,
    drop_path_rate: float = 0.0,
):
    """Build the S4 embedder network.

    Backward-compatible defaults (``pool='cls', head='mlp', drop_path_rate=0.0``) match v1
    checkpoints bit-for-bit. v2 options:
      * ``pool``: ``cls`` | ``cls_attn`` (CLS + attention-pooled spatial patches) |
        ``cls_parts`` (CLS + attention-pooled upper 60% superstructure + lower 40% chassis)
      * ``head``: ``mlp`` (Linear-GELU-Linear) | ``bnneck`` (Linear-BN1d) | ``linear``
      * ``drop_path_rate``: stochastic depth on the DINOv3 transformer blocks
    """
    if pool not in POOLS:
        raise ValueError(f"unknown pool {pool!r}, expected one of {POOLS}")
    if head not in HEADS:
        raise ValueError(f"unknown head {head!r}, expected one of {HEADS}")
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as tF

    class _AttnPool(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.score = nn.Linear(d, 1)

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            # Compute softmax weights in fp32 for stability under fp16/bf16.
            w = torch.softmax(self.score(tokens).float(), dim=1).to(tokens.dtype)
            return (tokens * w).sum(dim=1)

    class S4Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool_mode = pool
            self.head_mode = head
            self.backbone = timm.create_model(
                BACKBONE,
                pretrained=pretrained,
                num_classes=0,
                drop_path_rate=float(drop_path_rate),
            )
            self.num_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 1))
            for p in self.backbone.parameters():
                p.requires_grad = False
            n = len(self.backbone.blocks)
            for b in self.backbone.blocks[max(0, n - train_blocks) :]:
                for p in b.parameters():
                    p.requires_grad = True
            if train_blocks > 0:
                for p in self.backbone.norm.parameters():
                    p.requires_grad = True
            d = self.backbone.num_features
            if pool == "cls":
                in_d = d
            elif pool == "cls_attn":
                self.patch_pool = _AttnPool(d)
                in_d = 2 * d
            else:  # cls_parts: upper 60% superstructure + lower 40% chassis/bumper
                self.upper_pool = _AttnPool(d)
                self.lower_pool = _AttnPool(d)
                in_d = 3 * d
            self.head_drop = (
                nn.Dropout(float(head_dropout)) if head_dropout > 0.0 else nn.Identity()
            )
            if head == "mlp":
                self.proj = nn.Sequential(
                    nn.Linear(in_d, hidden), nn.GELU(), nn.Linear(hidden, dim)
                )
            elif head == "bnneck":
                self.proj = nn.Sequential(
                    nn.Linear(in_d, dim, bias=False), nn.BatchNorm1d(dim)
                )
            else:  # linear
                self.proj = nn.Linear(in_d, dim)

        def cls(self, x):
            return self.backbone.forward_features(x)[:, 0]  # explicit CLS

        def pooled(self, x):
            tokens = self.backbone.forward_features(x)
            cls_tok = tokens[:, 0]
            if self.pool_mode == "cls":
                return cls_tok
            patches = tokens[:, self.num_prefix_tokens :]
            if self.pool_mode == "cls_attn":
                return torch.cat([cls_tok, self.patch_pool(patches)], dim=1)
            # cls_parts: split square patch grid into upper ~60% and lower ~40%
            b, n_p, d = patches.shape
            g = int(round(math.sqrt(n_p)))
            if g * g == n_p and g >= 2:
                grid = patches.reshape(b, g, g, d)
                split = max(1, min(g - 1, int(round(g * 0.6))))
                up = grid[:, :split, :, :].reshape(b, -1, d)
                lo = grid[:, split:, :, :].reshape(b, -1, d)
            else:
                split = max(1, min(n_p - 1, int(round(n_p * 0.6))))
                up, lo = patches[:, :split], patches[:, split:]
            return torch.cat([cls_tok, self.upper_pool(up), self.lower_pool(lo)], dim=1)

        def forward(self, x):
            feat = self.head_drop(self.pooled(x))
            proj_dtype = next(self.proj.parameters()).dtype
            return tF.normalize(self.proj(feat.to(proj_dtype)).float(), dim=1)

    return S4Net()


def load_net(path: Path, device: str = "cuda"):
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck.get("cfg") or {}
    net = build_net(
        pretrained=False,
        train_blocks=int(cfg.get("train_blocks", 4)),
        dim=int(cfg.get("dim", ck.get("dim", EMB_DIM))),
        hidden=int(cfg.get("hidden", 512)),
        pool=str(cfg.get("pool", "cls")),
        head=str(cfg.get("head", "mlp")),
        head_dropout=0.0,
        drop_path_rate=0.0,
    )
    net.load_state_dict(
        {
            k: v.float() if v.is_floating_point() else v
            for k, v in ck["state_dict"].items()
        }
    )
    return net.to(device).eval(), ck


def make_launch_net(in_ch: int = 18, scalar_dim: int = 8, base: int = 32):
    """Build compact residual CNN + scalar fusion (~1.2M params, <1 ms/clip on GPU)."""
    import torch
    import torch.nn as nn

    class ResBlock(nn.Module):
        def __init__(self, c_in: int, c_out: int, stride: int = 1):
            super().__init__()
            self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(c_out)
            self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(c_out)
            self.act = nn.SiLU(inplace=True)
            self.short = (
                nn.Sequential(
                    nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                    nn.BatchNorm2d(c_out),
                )
                if (stride != 1 or c_in != c_out)
                else nn.Identity()
            )

        def forward(self, x):
            h = self.act(self.bn1(self.conv1(x)))
            h = self.bn2(self.conv2(h))
            return self.act(h + self.short(x))

    class LaunchNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(in_ch, base, 3, stride=2, padding=1, bias=False),  # 96 -> 48
                nn.BatchNorm2d(base),
                nn.SiLU(inplace=True),
            )
            self.stage1 = nn.Sequential(
                ResBlock(base, base), ResBlock(base, base)
            )  # 48
            self.stage2 = nn.Sequential(
                ResBlock(base, base * 2, stride=2), ResBlock(base * 2, base * 2)
            )  # 24
            self.stage3 = nn.Sequential(
                ResBlock(base * 2, base * 4, stride=2), ResBlock(base * 4, base * 4)
            )  # 12
            self.stage4 = nn.Sequential(
                ResBlock(base * 4, base * 6, stride=2), ResBlock(base * 6, base * 6)
            )  # 6
            feat_dim = base * 6 * 2  # avg + max pooling
            self.scalar_mlp = nn.Sequential(
                nn.Linear(scalar_dim, 32),
                nn.LayerNorm(32),
                nn.SiLU(inplace=True),
            )
            self.head = nn.Sequential(
                nn.Dropout(0.30),
                nn.Linear(feat_dim + 32, 96),
                nn.SiLU(inplace=True),
                nn.Dropout(0.20),
                nn.Linear(96, 1),
            )

        def forward(self, img: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
            x = self.stem(img)
            x = self.stage1(x)
            x = self.stage2(x)
            x = self.stage3(x)
            x = self.stage4(x)
            f_avg = x.mean(dim=(2, 3))
            f_max = x.amax(dim=(2, 3))
            s = self.scalar_mlp(scalars)
            return self.head(torch.cat([f_avg, f_max, s], dim=1)).squeeze(-1)

    return LaunchNet()
