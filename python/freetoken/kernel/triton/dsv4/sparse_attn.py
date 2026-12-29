"""Sparse gathered-KV flash attention for DeepSeek-V4 MLA.

Each query attends to a per-query *gathered* set of KV positions plus a per-head
attention sink (a null key with logit ``attn_sink[h]`` and zero value, contributing
only to the softmax denominator). KV is a single shared latent head of width
``head_dim`` (MLA: K == V), broadcast across all query heads.

The gather is PAGED: the candidate KV lives in two GLOBAL pools -- the window-ring
pool ``window_pool[n_win_slots, row_bytes]`` and the compressed pool ``cmp_pool[n_cmp, row_bytes]``
(both batch-less, addressed by physical slot, both holding ``fp8_e8m0_b64_rope`` rows). Each tile
is dequantized in-kernel to bf16 (``row_format.load_rope_split``, exact) once per CTA, and both dots
take bf16 operands with fp32 accumulation, like the reference ``sparse_attn`` kernel. The bf16 rope
channels are dotted separately, continuing the k loop of the full-width dot whose rope channels read
as zero. Per (request, query) the top-k is a list of GLOBAL slots laid out ``[window part | compressed part]``: entry ``topk[j]``
loads from ``window_pool`` when ``j < n_window`` else from ``cmp_pool`` (``-1`` is
masked). This mirrors sglang's FlashMLA backend, which takes global page indices
directly -- no per-forward ``index_select`` staging slab.

``topk_idxs``' width is a STATIC buffer width (a CUDA-graph capture bakes it), but the
number of columns a replay must actually visit is not: pass ``cmp_counts`` (a device
``[b, m]`` int32 tensor of per-query VALID compressed columns) and the kernel reads its
loop bound from memory instead of walking the whole buffer. This is the same contract as
sglang's ``flash_mla_with_kvcache(indices=..., topk_length=...)``. Without it the loop
covers the full width, which is correct but pays for every ``-1`` column.

Two implementations, picked from the launch shape -- there is no knob:
  * prefill (``m`` > 1) -- one program per (query, request, head block). The query axis alone
    already fills the device, and a split would only add a merge pass.
  * decode (``m`` == 1) -- flash-decoding: the candidate axis is split across programs and
    merged through log-sum-exp. Decode otherwise launches ``b * cdiv(H, BLOCK_H)`` programs
    (4 at bs=1), leaving nearly every SM idle. Falls back to the prefill kernel when the
    candidate list is too short to slice. NOT bit-identical (the reduction order differs).

Shapes: ``q[b, m, h, d]``, ``window_pool[n_win, row_bytes]``, ``cmp_pool[n_cmp, row_bytes]`` uint8,
``topk_idxs[b, m, topk]`` int32 (global slots, window-first), ``attn_sink[h]`` fp32
-> ``o[b, m, h, d]``. ``n_window`` (int) splits the top-k into its two pool halves.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from freetoken.kvcache.dsv4.row_format import FP8_E8M0_B64_ROPE

from .row_format import ROPE_DIM, load_rope_split

BLOCK_H = 16
# BLOCK_T=32, num_stages=2 keeps the staged KV tiles inside the ~99KB sm_120 (e.g. RTX 5090) shared-memory budget.
BLOCK_T = 32
MAX_SPLITS = 32
MIN_TILES_PER_SPLIT = 4
# Decode split-K launch shape: (BLOCK_T, num_warps, num_stages, MIN_TILES_PER_SPLIT).
_DECODE_CFG = (BLOCK_T, 8, 2, MIN_TILES_PER_SPLIT)
# gfx1201 (RDNA4), swept at bs=1 with the TP4 head count: BLOCK_T=32 x 8 warps (the prefill tile) takes ~250 us per
# call whatever the live count (the fp32 [BLOCK_T, D] gather tile plus the [BLOCK_H, D] accumulator no longer fit the registers),
# BLOCK_T=16 x 8 warps x 1 stage ~39 us, and one tile per split keeps every program short. Fewer warps or the 32-wide tile fall back to
# the slow regime, so change these together with a re-sweep. Other devices keep the shape above: these numbers were measured on gfx1201 only.
_DECODE_CFG_GFX1201 = (16, 8, 1, 1)
_SWEPT_ARCHS = ("gfx1201",)


def decode_cfg(device) -> tuple[int, int, int, int]:
    """(BLOCK_T, num_warps, num_stages, min_tiles_per_split) of the decode split-K kernel on ``device``."""
    if torch.version.hip is not None:
        if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] in _SWEPT_ARCHS:
            return _DECODE_CFG_GFX1201
    return _DECODE_CFG


@triton.jit
def _sparse_attn_paged_kernel(
    q_ptr, win_ptr, cmp_ptr, o_ptr, sink_ptr, idx_ptr, cnt_ptr,
    scale,
    H, TOPK, N_WINDOW,
    stride_qb, stride_qm, stride_qh, stride_qd,
    stride_ob, stride_om, stride_oh, stride_od,
    stride_ib, stride_im, stride_it,
    stride_nb, stride_nm,
    D: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H
    offs_d = tl.arange(0, D)

    q_ptrs = q_ptr + pid_b * stride_qb + pid_m * stride_qm + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0)  # [BLOCK_H, D] bf16
    NOPE: tl.constexpr = D - ROPE_DIM
    offs_r = tl.arange(0, ROPE_DIM)
    q_r_ptrs = q_ptr + pid_b * stride_qb + pid_m * stride_qm + offs_h[:, None] * stride_qh + (NOPE + offs_r)[None, :] * stride_qd
    q_r = tl.load(q_r_ptrs, mask=h_mask[:, None], other=0.0)  # [BLOCK_H, ROPE_DIM]
    acc_r = tl.zeros((BLOCK_H, ROPE_DIM), dtype=tl.float32)

    m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, D), dtype=tl.float32)

    # Columns this query must visit. The window half is always walked in full (N_WINDOW is a
    # small constant); only the compressed tail is bounded by the live count.
    n_active = TOPK
    if HAS_COUNTS:
        n_active = N_WINDOW + tl.load(cnt_ptr + pid_b * stride_nb + pid_m * stride_nm)

    idx_base = idx_ptr + pid_b * stride_ib + pid_m * stride_im
    for t in range(0, tl.cdiv(n_active, BLOCK_T)):
        offs_t = t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = offs_t < n_active
        idxs = tl.load(idx_base + offs_t * stride_it, mask=t_mask, other=-1)
        valid = idxs >= 0
        # Column j < N_WINDOW reads window_pool, else cmp_pool. Selecting the base per column, not loading a tile from each pool, keeps the pipeliner from staging two KV tiles in shared memory.
        is_win = offs_t < N_WINDOW
        # The select drops the pools' 16-byte alignment (asserted in the wrapper); without this hint Triton 3.8 gathers in 2-byte loads.
        base = tl.multiple_of(tl.where(is_win, win_ptr, cmp_ptr), 16)  # [BLOCK_T] per-column pool base pointer
        row_ptr = base + tl.maximum(idxs, 0).to(tl.int64) * ROW_BYTES
        # bf16 operands, fp32 accumulation (the reference sparse_attn's precision); kv has its rope
        # channels zeroed and the rope dot continues the full-width dot's k loop
        kv, kv_r = load_rope_split(row_ptr, valid, offs_d, D)  # [BLOCK_T, D], [BLOCK_T, ROPE_DIM] bf16
        scores = tl.dot(q_r, tl.trans(kv_r), tl.dot(q, tl.trans(kv))) * scale  # [BLOCK_H, BLOCK_T]
        scores = tl.where(valid[None, :], scores, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        # A tile with no valid column leaves m_new at -inf; -inf - -inf is NaN, so short-circuit
        # both terms. Identical results whenever m_new is finite (alpha -> exp(m_i - m_new),
        # masked-off p -> exp(-inf - finite) == 0.0), which is every non-degenerate query.
        alpha = tl.where(m_new == -float("inf"), 1.0, tl.exp(m_i - m_new))
        p = tl.where(valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
        acc_r = acc_r * alpha[:, None] + tl.dot(p.to(kv_r.dtype), kv_r)
        m_i = m_new

    sink = tl.load(sink_ptr + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    l_i = l_i + tl.exp(sink - m_i)
    o = acc / l_i[:, None]

    o_ptrs = o_ptr + pid_b * stride_ob + pid_m * stride_om + offs_h[:, None] * stride_oh + offs_d[None, :] * stride_od
    tl.store(o_ptrs, o.to(o_ptr.dtype.element_ty), mask=h_mask[:, None] & (offs_d < NOPE)[None, :])
    o_r = acc_r / l_i[:, None]
    o_r_ptrs = o_ptr + pid_b * stride_ob + pid_m * stride_om + offs_h[:, None] * stride_oh + (NOPE + offs_r)[None, :] * stride_od
    tl.store(o_r_ptrs, o_r.to(o_ptr.dtype.element_ty), mask=h_mask[:, None])


@triton.jit
def _sparse_attn_paged_splitk_kernel(
    q_ptr, win_ptr, cmp_ptr, mid_o_ptr, mid_lse_ptr, idx_ptr, cnt_ptr,
    scale,
    H, TOPK, N_WINDOW,
    stride_qb, stride_qm, stride_qh, stride_qd,
    stride_mb, stride_mm, stride_mh, stride_ms, stride_md,
    stride_lb, stride_lm, stride_lh, stride_ls,
    stride_ib, stride_im, stride_it,
    stride_nb, stride_nm,
    D: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Stage 1: each program reduces one BLOCK_T-aligned slice of the candidate list and writes
    its normalized partial output + log-sum-exp. The split axis is folded into program_id(0)."""
    pid_ms = tl.program_id(0)
    pid_m = pid_ms // NUM_SPLITS
    split_id = pid_ms % NUM_SPLITS
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H
    offs_d = tl.arange(0, D)

    n_active = TOPK
    if HAS_COUNTS:
        n_active = N_WINDOW + tl.load(cnt_ptr + pid_b * stride_nb + pid_m * stride_nm)

    # BLOCK_T-aligned slices so no program straddles a tile; trailing splits fall off the end
    # and exit, which is how a short candidate list stops paying for the full grid.
    per_split = tl.cdiv(tl.cdiv(n_active, NUM_SPLITS), BLOCK_T) * BLOCK_T
    split_start = per_split * split_id
    split_end = tl.minimum(split_start + per_split, n_active)

    m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, D), dtype=tl.float32)
    NOPE: tl.constexpr = D - ROPE_DIM
    offs_r = tl.arange(0, ROPE_DIM)
    acc_r = tl.zeros((BLOCK_H, ROPE_DIM), dtype=tl.float32)

    if split_end > split_start:
        q_ptrs = (
            q_ptr + pid_b * stride_qb + pid_m * stride_qm
            + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd
        )
        q = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0)
        q_r_ptrs = (
            q_ptr + pid_b * stride_qb + pid_m * stride_qm
            + offs_h[:, None] * stride_qh + (NOPE + offs_r)[None, :] * stride_qd
        )
        q_r = tl.load(q_r_ptrs, mask=h_mask[:, None], other=0.0)
        idx_base = idx_ptr + pid_b * stride_ib + pid_m * stride_im

        for start in range(split_start, split_end, BLOCK_T):
            offs_t = start + tl.arange(0, BLOCK_T)
            t_mask = offs_t < split_end
            idxs = tl.load(idx_base + offs_t * stride_it, mask=t_mask, other=-1)
            valid = idxs >= 0
            is_win = offs_t < N_WINDOW
            base = tl.multiple_of(tl.where(is_win, win_ptr, cmp_ptr), 16)
            row_ptr = base + tl.maximum(idxs, 0).to(tl.int64) * ROW_BYTES
            kv, kv_r = load_rope_split(row_ptr, valid, offs_d, D)
            scores = tl.dot(q_r, tl.trans(kv_r), tl.dot(q, tl.trans(kv))) * scale
            scores = tl.where(valid[None, :], scores, -float("inf"))

            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            alpha = tl.where(m_new == -float("inf"), 1.0, tl.exp(m_i - m_new))
            p = tl.where(valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
            acc_r = acc_r * alpha[:, None] + tl.dot(p.to(kv_r.dtype), kv_r)
            m_i = m_new

    # Normalized partial + its lse; an empty (or all-masked) split reports lse = -inf so the
    # merge's exp(lse - m) weight is exactly 0.
    out = tl.where(l_i[:, None] == 0.0, 0.0, acc / l_i[:, None])
    lse = tl.where(l_i == 0.0, -float("inf"), m_i + tl.log(l_i))

    mid_base = (
        mid_o_ptr + pid_b * stride_mb + pid_m * stride_mm
        + offs_h[:, None] * stride_mh + split_id * stride_ms + offs_d[None, :] * stride_md
    )
    tl.store(mid_base, out, mask=h_mask[:, None] & (offs_d < NOPE)[None, :])
    out_r = tl.where(l_i[:, None] == 0.0, 0.0, acc_r / l_i[:, None])
    mid_r = (
        mid_o_ptr + pid_b * stride_mb + pid_m * stride_mm
        + offs_h[:, None] * stride_mh + split_id * stride_ms + (NOPE + offs_r)[None, :] * stride_md
    )
    tl.store(mid_r, out_r, mask=h_mask[:, None])
    lse_base = (
        mid_lse_ptr + pid_b * stride_lb + pid_m * stride_lm
        + offs_h * stride_lh + split_id * stride_ls
    )
    tl.store(lse_base, lse, mask=h_mask)


@triton.jit
def _sparse_attn_splitk_merge_kernel(
    mid_o_ptr, mid_lse_ptr, o_ptr, sink_ptr,
    stride_mb, stride_mm, stride_mh, stride_ms, stride_md,
    stride_lb, stride_lm, stride_lh, stride_ls,
    stride_ob, stride_om, stride_oh, stride_od,
    D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Stage 2: log-sum-exp merge over the splits. The attention sink joins here (once, as a
    null key with logit ``attn_sink[h]`` and zero value) exactly as v1 applies it at the end.

    One program per (query, request, HEAD) so the accumulator is a [D] vector: a [BLOCK_H, D]
    tile would be 32 KB of registers per program and spill.
    """
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)
    offs_d = tl.arange(0, D)

    m_i = tl.load(sink_ptr + pid_h).to(tl.float32)
    l_i = 1.0  # the sink's own exp(sink - m_i) == 1
    acc = tl.zeros((D,), dtype=tl.float32)

    mid_base = (
        mid_o_ptr + pid_b * stride_mb + pid_m * stride_mm + pid_h * stride_mh
        + offs_d * stride_md
    )
    lse_base = mid_lse_ptr + pid_b * stride_lb + pid_m * stride_lm + pid_h * stride_lh

    for split_id in tl.range(0, NUM_SPLITS, num_stages=2):
        partial = tl.load(mid_base + split_id * stride_ms)
        lse = tl.load(lse_base + split_id * stride_ls)
        m_new = tl.maximum(m_i, lse)
        alpha = tl.exp(m_i - m_new)
        beta = tl.where(lse == -float("inf"), 0.0, tl.exp(lse - m_new))
        acc = acc * alpha + partial * beta
        l_i = l_i * alpha + beta
        m_i = m_new

    o = acc / l_i
    o_ptrs = (
        o_ptr + pid_b * stride_ob + pid_m * stride_om + pid_h * stride_oh
        + offs_d * stride_od
    )
    tl.store(o_ptrs, o.to(o_ptr.dtype.element_ty))


def split_count(b: int, m: int, h: int, topk: int, device) -> int:
    """How many ways to split the candidate axis; 0 means run the single-program kernel.

    Prefill (m > 1) never splits. Decode splits until either every SM has a program or the
    slices drop below MIN_TILES_PER_SPLIT tiles of real work -- every split, including the ones
    a small live count leaves empty, still stores a [D] partial the merge reads back, so
    over-splitting buys occupancy in stage 1 and pays for it twice in stage 2.
    """
    if m != 1:
        return 0
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    block_t, _, _, min_tiles = decode_cfg(device)
    n_splits = min(
        MAX_SPLITS,
        triton.cdiv(topk, min_tiles * block_t),
        max(1, sm_count // (b * triton.cdiv(h, BLOCK_H))),
    )
    return n_splits if n_splits > 1 else 0


def sparse_attn_paged(
    q: torch.Tensor,            # [b, m, h, d]
    window_pool: torch.Tensor,  # [n_win_slots, row_bytes] uint8  GLOBAL window-ring pool (this layer)
    cmp_pool: torch.Tensor,     # [n_cmp, row_bytes] uint8        GLOBAL compressed pool (this layer)
    attn_sink: torch.Tensor,    # [h]
    topk_idxs: torch.Tensor,    # [b, m, topk] int32, GLOBAL slots, layout [window | compressed]
    n_window: int,              # # of window entries (the first n_window cols of topk)
    softmax_scale: float,
    cmp_counts: torch.Tensor | None = None,  # [b, m] int32, live compressed columns per query
) -> torch.Tensor:
    """Paged sparse MLA attention: gather KV from the two global pools inside the kernel.

    ``topk_idxs[..., j]`` is a GLOBAL physical slot: ``j < n_window`` -> ``window_pool``,
    else ``cmp_pool`` (``-1`` masked). No per-forward staging slab.

    ``cmp_counts`` bounds the compressed half per query, read from DEVICE memory so a captured
    graph's work tracks the live position instead of the buffer width. Omit it (prefill/extend,
    where the width is already the real length) to walk the full ``topk_idxs``.

    The kernel variant follows the launch shape (see the module docstring); nothing selects it.
    """
    b, m, h, d = q.shape
    topk = topk_idxs.shape[-1]
    row_bytes = FP8_E8M0_B64_ROPE.row_bytes(d)
    assert window_pool.dtype == cmp_pool.dtype == torch.uint8, (window_pool.dtype, cmp_pool.dtype)
    assert window_pool.shape[1] == row_bytes and cmp_pool.shape[1] == row_bytes, (window_pool.shape, cmp_pool.shape, row_bytes)
    assert 0 <= n_window <= topk, (n_window, topk)
    q = q.contiguous()
    window_pool = window_pool.contiguous()
    cmp_pool = cmp_pool.contiguous()
    idx = topk_idxs.contiguous().to(torch.int32)
    sink = attn_sink.contiguous().to(torch.float32)
    o = torch.empty_like(q)
    assert window_pool.data_ptr() % 16 == 0 and cmp_pool.data_ptr() % 16 == 0, (window_pool.data_ptr(), cmp_pool.data_ptr())

    has_counts = cmp_counts is not None
    if has_counts:
        cnt = cmp_counts.contiguous().to(torch.int32).view(b, m)
        stride_nb, stride_nm = cnt.stride()
    else:
        cnt, stride_nb, stride_nm = idx, 0, 0

    n_splits = split_count(b, m, h, topk, q.device)
    if n_splits:
        return _sparse_attn_paged_splitk(
            q, window_pool, cmp_pool, sink, idx, cnt, o,
            b, m, h, d, topk, n_window, softmax_scale, has_counts, stride_nb, stride_nm,
            n_splits,
        )

    grid = (m, b, triton.cdiv(h, BLOCK_H))
    _sparse_attn_paged_kernel[grid](
        q, window_pool, cmp_pool, o, sink, idx, cnt,
        float(softmax_scale),
        h, topk, int(n_window),
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        idx.stride(0), idx.stride(1), idx.stride(2),
        stride_nb, stride_nm,
        D=d,
        ROW_BYTES=row_bytes,
        BLOCK_H=BLOCK_H,
        BLOCK_T=BLOCK_T,
        HAS_COUNTS=has_counts,
        num_warps=8,
        num_stages=2,
    )
    return o


def _sparse_attn_paged_splitk(
    q, window_pool, cmp_pool, sink, idx, cnt, o,
    b, m, h, d, topk, n_window, softmax_scale, has_counts, stride_nb, stride_nm, n_splits,
):
    head_blocks = triton.cdiv(h, BLOCK_H)
    block_t, warps, stages, _ = decode_cfg(q.device)
    mid_o = torch.empty((b, m, h, n_splits, d), dtype=torch.float32, device=q.device)
    mid_lse = torch.empty((b, m, h, n_splits), dtype=torch.float32, device=q.device)

    _sparse_attn_paged_splitk_kernel[(m * n_splits, b, head_blocks)](
        q, window_pool, cmp_pool, mid_o, mid_lse, idx, cnt,
        float(softmax_scale),
        h, topk, int(n_window),
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3), mid_o.stride(4),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), mid_lse.stride(3),
        idx.stride(0), idx.stride(1), idx.stride(2),
        stride_nb, stride_nm,
        D=d,
        ROW_BYTES=FP8_E8M0_B64_ROPE.row_bytes(d),
        BLOCK_H=BLOCK_H,
        BLOCK_T=block_t,
        HAS_COUNTS=has_counts,
        NUM_SPLITS=n_splits,
        num_warps=warps,
        num_stages=stages,
    )
    _sparse_attn_splitk_merge_kernel[(m, b, h)](
        mid_o, mid_lse, o, sink,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3), mid_o.stride(4),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), mid_lse.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        D=d,
        NUM_SPLITS=n_splits,
        num_warps=4,
    )
    return o


__all__ = ["sparse_attn_paged", "split_count", "decode_cfg"]
