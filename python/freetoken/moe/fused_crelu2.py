"""Clamped relu^2 routed experts (Mistral Large 5 latent MoE, mxfp4 banks).

Entry point for the ``crelu2`` MXFP4 kernel: the two GEMMs run on the same
capture-safe per-route grouped GEMV as the ds_fp4 offload path (e2m1 + e8m0
dequant inline, fixed launch geometry, no host sync); only the activation
between them differs -- ``clamp(x, 0, limit)^2`` with no gate branch, instead
of the gated swiglu.
"""
from __future__ import annotations

import torch

from freetoken.moe.fused_ds_fp4 import _grouped_decode


def routed_experts_crelu2(
    x: torch.Tensor,             # [T, H] compute dtype
    topk_ids: torch.Tensor,      # [T, top_k] int32 -> cache slot
    topk_weights: torch.Tensor,  # [T, top_k] fp32 (incl. route_scale)
    gate_up: torch.Tensor,       # [S, I, H//2] uint8 e2m1 pairs
    gate_up_scale: torch.Tensor,  # [S, I, H//32] e8m0
    down: torch.Tensor,          # [S, H, I//2] uint8 e2m1 pairs
    down_scale: torch.Tensor,    # [S, H, I//32] e8m0
    limit: float,
) -> torch.Tensor:
    """Route [T, top_k] ids into the [S, ...] banks and return [T, hidden]."""
    gate_up_out = _grouped_decode(
        x, gate_up, gate_up_scale, topk_ids, None,
        a_row_is_route=False, mul_routed_weight=False,
    )  # [T, top_k, I]
    # in-place epilogue on the GEMV output: an 8k-token prefill costs ~1.3 GB per
    # fp32/bf16 copy of [T, top_k, I], and three of them do not fit a 32 GB card
    h = gate_up_out.clamp_(0.0, limit).square_()
    out = _grouped_decode(
        h.reshape(-1, gate_up.shape[1]), down, down_scale, topk_ids, topk_weights,
        a_row_is_route=True, mul_routed_weight=True,
    )  # [T, top_k, H]
    return out.sum(dim=1).to(x.dtype)


__all__ = ["routed_experts_crelu2"]
