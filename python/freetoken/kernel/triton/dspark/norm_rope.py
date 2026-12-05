"""In-place per-head RMSNorm + NeoX RoPE of the q and k heads at the front of fused projection rows."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.dflash import _norm_rope


@triton.jit
def norm_rope_kernel(
    x_ptr, x_stride, pos_ptr, cos_sin_ptr, q_weight_ptr, k_weight_ptr, eps,
    NUM_Q_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    n = tl.program_id(0)
    h = tl.program_id(1)
    half: tl.constexpr = HEAD_DIM // 2
    d = tl.arange(0, half)
    base = x_ptr + n.to(tl.int64) * x_stride + h * HEAD_DIM
    x1 = tl.load(base + d).to(tl.float32)
    x2 = tl.load(base + half + d).to(tl.float32)
    pos = tl.load(pos_ptr + n).to(tl.int64)
    cos = tl.load(cos_sin_ptr + pos * HEAD_DIM + d)
    sin = tl.load(cos_sin_ptr + pos * HEAD_DIM + half + d)
    dtype = x_ptr.dtype.element_ty
    if h < NUM_Q_HEADS:
        o1, o2 = _norm_rope(x1, x2, q_weight_ptr, cos, sin, eps, half, dtype)
    else:
        o1, o2 = _norm_rope(x1, x2, k_weight_ptr, cos, sin, eps, half, dtype)
    tl.store(base + d, o1.to(dtype))
    tl.store(base + half + d, o2.to(dtype))


def norm_rope_(
    x: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor, q_weight: torch.Tensor | None, k_weight: torch.Tensor,
    num_q_heads: int, num_k_heads: int, eps: float,
) -> None:
    """RMSNorm (rounded to ``x.dtype``) then NeoX RoPE, in place, of the leading ``num_q_heads`` q and then ``num_k_heads`` k heads of each row of ``x``.

    ``cos_sin`` is the fp32 ``[max_pos, head_dim]`` table, cos half then sin half; the rest of each row is left alone.
    """
    head_dim = cos_sin.shape[1]
    assert x.stride(1) == 1 and cos_sin.dtype == torch.float32 and cos_sin.is_contiguous()
    if x.shape[0] == 0:
        return
    # NOTE: no fp fusion, so the rotary rounds each product like the torch ops it replaces
    norm_rope_kernel[(x.shape[0], num_q_heads + num_k_heads)](
        x, x.stride(0), positions, cos_sin, k_weight if q_weight is None else q_weight, k_weight, eps,
        NUM_Q_HEADS=num_q_heads, HEAD_DIM=head_dim, num_warps=1, enable_fp_fusion=False,
    )
