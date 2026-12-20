"""Sparse MQA attention for mistral_large5 DSA blocks.

Each query attends its own list of physical pool rows (indexer top-k output,
``-1`` masked); keys and values live in the engine's paged MQA pool slabs
addressed by token slot. Written per (query, all-heads) so one K/V tile feeds
every head of the query (MQA), and the top-k loop is a compile-time constant so
a captured graph's work stays shape-stable.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import exp2

BLOCK_T = 32  # consumer Blackwell 100 KB smem cap: D=256 K+V tiles pipeline fast


@triton.jit
def _ml5_sparse_mqa_kernel(
    q_ptr, k_ptr, v_ptr, sel_ptr, out_ptr,
    sm_scale,
    stride_qm, stride_qh,
    stride_kr, stride_vr,
    stride_sm,
    stride_om,
    H: tl.constexpr,
    D: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, BLOCK_T)

    q = tl.load(
        q_ptr + pid_m * stride_qm + offs_h[:, None] * stride_qh + offs_d[None, :],
    ).to(tl.float32)  # [H, D]

    m_i = tl.full((H,), float("-inf"), tl.float32)
    l_i = tl.zeros((H,), dtype=tl.float32)
    acc = tl.zeros((H, D), dtype=tl.float32)

    for t0 in range(0, TOPK, BLOCK_T):
        idx = tl.load(sel_ptr + pid_m * stride_sm + t0 + offs_t)  # [BT]
        live = idx >= 0
        rows = tl.maximum(idx, 0).to(tl.int64)
        k = tl.load(
            k_ptr + rows[:, None] * stride_kr + offs_d[None, :],
            mask=live[:, None], other=0.0,
        ).to(tl.float32)  # [BT, D]
        s = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * sm_scale  # [H, BT]
        s = tl.where(live[None, :], s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = exp2((m_i - m_safe) * 1.4426950408889634)
        p = tl.where(
            live[None, :],
            exp2((s - m_safe[:, None]) * 1.4426950408889634),
            0.0,
        )
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(
            v_ptr + rows[:, None] * stride_vr + offs_d[None, :],
            mask=live[:, None], other=0.0,
        ).to(tl.float32)  # [BT, D]
        acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    tl.store(
        out_ptr + pid_m * stride_om + offs_h[:, None] * D + offs_d[None, :],
        (acc / l_safe[:, None]).to(out_ptr.dtype.element_ty),
    )


def ml5_sparse_mqa(
    q: torch.Tensor,        # [T, H, D] bf16
    k_pool: torch.Tensor,   # [rows, D] bf16 (this layer's pool slab, row = token slot)
    v_pool: torch.Tensor,   # [rows, D] bf16
    sel: torch.Tensor,      # [T, TOPK] int32 physical rows, -1 masked
    softmax_scale: float,
) -> torch.Tensor:
    """Gathered-MQA softmax(QK^T/sqrt(D))V over per-query selected rows."""
    T, H, D = q.shape
    out = torch.empty((T, H * D), dtype=q.dtype, device=q.device)
    sel = sel.contiguous().to(torch.int32)
    grid = (T,)
    _ml5_sparse_mqa_kernel[grid](
        q, k_pool, v_pool, sel, out,
        softmax_scale,
        q.stride(0), q.stride(1),
        k_pool.stride(0), v_pool.stride(0),
        sel.stride(0),
        out.stride(0),
        H=H, D=D, TOPK=sel.shape[1], BLOCK_T=BLOCK_T,
        num_warps=8, num_stages=1,
    )
    return out


__all__ = ["ml5_sparse_mqa"]
