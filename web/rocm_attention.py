"""Triton flash attention for AMD RDNA3 (ROCm), as a drop-in for F.scaled_dot_product_attention.

Why: on gfx11 (e.g. RX 7900 XTX) PyTorch's SDPA kernels (AOTriton flash / efficient)
reach only ~12 TFLOPS at SAM 3's head_dim-256 memory attention and ~29 TFLOPS at the
ViT's 16 x 64 heads. This forward-only kernel reaches ~40 and ~77 TFLOPS on the same
shapes (bf16, measured on an RX 7900 XTX, torch 2.10.0+rocm7.1, Triton 3.6):

    memory attention  q 5184 x k 36348, 1 head, d 256:   15.4 ms -> 4.7 ms
    ViT global attn   5184 x 5184, 16 heads, d 64:        34.3 ms -> 14.3 ms
    ViT window attn   9 x 576 x 576, 16 heads, d 64:       0.69 ms -> 0.23 ms

SAM 3 tracking went from 0.52 to 0.30 s/frame and a full match (2026cur qm8) from
35.2 to 24.0 min, with identical final scores.

``install()`` only patches on ROCm builds running a gfx11 GPU (set ROCM_TRITON_SDPA=1
to force it on another AMD GPU, =0 to turn it off). Only plain calls are rerouted:
fp16/bf16, 4-D [B, H, L, D] with matching batch/heads, D in {64, 128, 256}, no mask,
not causal, no dropout, no grad. Everything else goes to the original SDPA.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

_orig_sdpa = F.scaled_dot_product_attention
_kernel = None
_installed = False


def _build_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _fwd(Q, K, V, O, sqb, sqh, sqm, skb, skh, skn, svb, svh, svn, sob, soh, som,
             H, LQ, LK, qk_scale, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D)
        q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqm + offs_d[None, :],
                    mask=offs_m[:, None] < LQ, other=0.0)
        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, D], tl.float32)
        k_base = K + b * skb + h * skh
        v_base = V + b * svb + h * svh
        for start in range(0, LK, BLOCK_N):
            n = start + offs_n
            k = tl.load(k_base + n[None, :] * skn + offs_d[:, None], mask=n[None, :] < LK, other=0.0)
            qk = tl.dot(q, k) * qk_scale
            qk = tl.where(n[None, :] < LK, qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_new[:, None])
            alpha = tl.math.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(v_base + n[:, None] * svn + offs_d[None, :], mask=n[:, None] < LK, other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        acc = acc / l_i[:, None]
        tl.store(O + b * sob + h * soh + offs_m[:, None] * som + offs_d[None, :],
                 acc.to(O.dtype.element_ty), mask=offs_m[:, None] < LQ)

    return _fwd


def triton_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale=None) -> torch.Tensor:
    """Attention over [B, H, L, D] tensors (no mask). Tile sizes are fixed, not autotuned:
    SAM 3's memory length changes every frame and autotune keys on it."""
    global _kernel
    if _kernel is None:
        _kernel = _build_kernel()
    import triton
    B, H, LQ, D = q.shape
    LK = k.shape[-2]
    q, k, v = (t if t.stride(-1) == 1 else t.contiguous() for t in (q, k, v))
    o = torch.empty((B, H, LQ, D), device=q.device, dtype=q.dtype)
    qk_scale = (scale if scale is not None else D ** -0.5) * 1.4426950408889634  # log2(e)
    bm, bn, warps = (128, 64, 8) if D >= 256 else (128, 32, 4)
    grid = (triton.cdiv(LQ, bm), B * H)
    _kernel[grid](q, k, v, o, *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *o.stride()[:3],
                  H, LQ, LK, qk_scale, D=D, BLOCK_M=bm, BLOCK_N=bn, num_warps=warps, num_stages=1)
    return o


def _eligible(query, key, value, attn_mask, dropout_p, is_causal, kw) -> bool:
    return (attn_mask is None and not is_causal and dropout_p == 0.0 and not kw
            and query.is_cuda and query.dtype in (torch.float16, torch.bfloat16)
            and key.dtype == query.dtype and value.dtype == query.dtype
            and query.dim() == 4 and query.shape[-1] in (64, 128, 256)
            and key.shape[-1] == query.shape[-1] == value.shape[-1]
            and query.shape[:-2] == key.shape[:-2] == value.shape[:-2]
            and not torch.is_grad_enabled())


def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    if _eligible(query, key, value, attn_mask, dropout_p, is_causal, kw):
        return triton_sdpa(query, key, value, scale)
    return _orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                      is_causal=is_causal, scale=scale, **kw)


def should_install() -> bool:
    flag = os.environ.get("ROCM_TRITON_SDPA", "").strip()
    if flag == "0" or not getattr(torch.version, "hip", None):
        return False
    if flag == "1":
        return True
    try:
        return torch.cuda.is_available() and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx11")
    except Exception:
        return False


def install() -> bool:
    """Route eligible SDPA calls to the Triton kernel. Returns True when installed."""
    global _installed
    if _installed:
        return True
    if not should_install():
        return False
    F.scaled_dot_product_attention = sdpa
    _installed = True
    return True
