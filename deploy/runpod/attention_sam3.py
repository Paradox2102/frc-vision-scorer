"""Reduce memory traffic in the frozen, single-head SAM 3 temporal encoder."""

import torch
import torch.nn.functional as F


def broadcast_rotate(x, angles):
    # Broadcast over memory frames without materializing a repeated grid.
    if x.numel():
        if x.device.type == "mps":
            from sam3.sam.rope import complex_mult

            z = x.float().reshape(-1, *angles.shape)
            x.copy_(
                complex_mult(
                    z[..., 0], z[..., 1], angles[..., 0], angles[..., 1]
                ).reshape_as(x)
            )
            return
        grid = torch.view_as_complex(angles)
        planes = x.float().reshape(-1, *grid.shape, 2)
        rotated = torch.view_as_complex(planes) * grid
        x.copy_(torch.view_as_real(rotated).reshape_as(x))


def install_attention(tracker):
    from sam3.sam.transformer import RoPEAttention

    layers = [
        m for m in tracker.transformer.encoder.modules() if isinstance(m, RoPEAttention)
    ]
    if (
        not layers
        or tracker.training
        or any(m.num_heads != 1 or m.use_fa3 for m in layers)
    ):
        raise ValueError("Unexpected SAM 3 temporal attention layout")
    device = torch.device(tracker.device)
    sdpa = F.scaled_dot_product_attention
    if device.type == "mps":
        from web.field.sam3_mps import attention as sdpa
    stats = {
        "kernel": broadcast_rotate.__name__,
        "layers": len(layers),
        "calls": 0,
        "fallbacks": 0,
    }

    def wrap(layer):
        original = layer.forward
        grid = torch.view_as_real(layer.freqs_cis).to(device).contiguous()

        def forward(q, k, v, num_k_exclude_rope=0):
            spatial = k.shape[1] - num_k_exclude_rope
            if (
                torch.is_grad_enabled()
                or layer.training
                or q.shape[0] != 1
                or k.shape[0] != 1
                or q.shape[1] != grid.shape[0]
                or spatial < 0
                or spatial % grid.shape[0]
                or q.device != grid.device
            ):
                stats["fallbacks"] += 1
                return original(q, k, v, num_k_exclude_rope)
            # Projections are fresh, private allocations. No input, pointer
            # token, shared memory feature or KV history is modified.
            query = layer.q_proj(q).contiguous()
            key = layer.k_proj(k).contiguous()
            value = layer.v_proj(v)
            broadcast_rotate(query, grid)
            broadcast_rotate(key[:, :spatial], grid)
            stats["calls"] += 1
            result = sdpa(query[:, None], key[:, None], value[:, None], dropout_p=0.0)
            return layer.out_proj(result[:, 0])

        layer.forward = forward

    for layer in layers:
        wrap(layer)
    print("[SAM3] temporal attention", stats, flush=True)
    return stats
