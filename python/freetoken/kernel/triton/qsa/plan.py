"""Per-token index-cache addressing for one QSA forward: compressed-slab row, pending-ring row and the indexer mrope rows."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.bf16_linear import pdl_enabled


@triton.jit
def _gather_mrope_row(
    cos_sin_ptr, stride_cos_sin, section_ptr, p0, p1, p2, out_ptr, HALF: tl.constexpr, BLOCK_HALF: tl.constexpr
):
    cols = tl.arange(0, BLOCK_HALF)
    live = cols < HALF
    axis = tl.load(section_ptr + cols, mask=live, other=0)
    pos = tl.where(axis == 0, p0, tl.where(axis == 1, p1, p2)).to(tl.int64)
    cos = tl.load(cos_sin_ptr + pos * stride_cos_sin + cols, mask=live)
    sin = tl.load(cos_sin_ptr + pos * stride_cos_sin + HALF + cols, mask=live)
    tl.store(out_ptr + cols, cos, mask=live)
    tl.store(out_ptr + HALF + cols, sin, mask=live)


@triton.jit
def _qsa_plan_rows_kernel(
    out_loc_ptr,
    positions_ptr,
    token_to_req_ptr,
    ring_slots_ptr,
    cu_seqlens_ptr,
    cmp_rows_ptr,
    ring_rows_ptr,
    rope_pos_ptr,
    stride_rope_axis,
    stride_rope_token,
    slot_pos_ptr,
    cos_sin_ptr,
    stride_cos_sin,
    section_ptr,
    rope_rows_ptr,
    q_rope_ptr,
    cmp_scratch_base,
    RATIO: tl.constexpr,
    RING: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0)
    loc = tl.load(out_loc_ptr + t).to(tl.int64)
    pos = tl.load(positions_ptr + t).to(tl.int64)
    req = tl.load(token_to_req_ptr + t).to(tl.int64)
    slot = tl.load(ring_slots_ptr + req).to(tl.int64)
    # out_loc % page_size == position % page_size and index_ratio divides page_size, so a
    # group closes exactly on out_loc % index_ratio == index_ratio - 1.
    cmp_row = tl.where(loc % RATIO == RATIO - 1, loc // RATIO, cmp_scratch_base + slot)
    tl.store(cmp_rows_ptr + t, cmp_row.to(tl.int32))
    # Only the last ring_capacity rows of a request survive to the next forward; the rest
    # are masked off instead of dumped somewhere (vLLM rule).
    end = tl.load(cu_seqlens_ptr + req + 1).to(tl.int64)
    ring_row = tl.where(t >= end - RING, slot * RING + pos % RING, -1)
    tl.store(ring_rows_ptr + t, ring_row.to(tl.int32))
    if HAS_MROPE:
        p0 = tl.load(rope_pos_ptr + t * stride_rope_token).to(tl.int32)
        p1 = tl.load(rope_pos_ptr + stride_rope_axis + t * stride_rope_token).to(tl.int32)
        p2 = tl.load(rope_pos_ptr + 2 * stride_rope_axis + t * stride_rope_token).to(tl.int32)
        tl.store(slot_pos_ptr + loc * 3, p0)
        tl.store(slot_pos_ptr + loc * 3 + 1, p1)
        tl.store(slot_pos_ptr + loc * 3 + 2, p2)
        tl.store(rope_rows_ptr + t, t.to(tl.int32))
        q_rope_row = q_rope_ptr + t * (2 * HALF)
        _gather_mrope_row(cos_sin_ptr, stride_cos_sin, section_ptr, p0, p1, p2, q_rope_row, HALF, BLOCK_HALF)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _qsa_group_rope_kernel(
    out_loc_ptr,
    slot_pos_ptr,
    cos_sin_ptr,
    stride_cos_sin,
    section_ptr,
    k_rope_ptr,
    RATIO: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0)
    loc = tl.load(out_loc_ptr + t).to(tl.int64)
    # groups are ratio-aligned within a page, so the group start is the slot rounded down
    first = loc - loc % RATIO
    p0 = tl.load(slot_pos_ptr + first * 3)
    p1 = tl.load(slot_pos_ptr + first * 3 + 1)
    p2 = tl.load(slot_pos_ptr + first * 3 + 2)
    k_rope_row = k_rope_ptr + t * (2 * HALF)
    _gather_mrope_row(cos_sin_ptr, stride_cos_sin, section_ptr, p0, p1, p2, k_rope_row, HALF, BLOCK_HALF)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def qsa_plan_index_writes(
    out_loc: torch.Tensor,
    positions: torch.Tensor,
    token_to_req: torch.Tensor,
    ring_slots: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ratio: int,
    ring_capacity: int,
    cmp_scratch_base: int,
    rope_positions: torch.Tensor | None = None,
    slot_positions: torch.Tensor | None = None,
    cos_sin: torch.Tensor | None = None,
    section_table: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return ``(cmp_rows, ring_rows, rope_rows, q_rope, k_rope)`` for ``n`` tokens; the last three are None without mrope.

    With mrope, ``rope_positions`` ``[3, n]`` (or ``[n]``) is also written into ``slot_positions[out_loc]``, and ``k_rope`` ropes each token at its group's first slot.
    """
    n = out_loc.numel()
    dev = out_loc.device
    cmp_rows = torch.empty(n, dtype=torch.int32, device=dev)
    ring_rows = torch.empty(n, dtype=torch.int32, device=dev)
    has_mrope = rope_positions is not None
    if has_mrope:
        assert slot_positions is not None and cos_sin is not None and section_table is not None
        assert slot_positions.is_contiguous() and slot_positions.shape[1] == 3
        assert cos_sin.stride(1) == 1
        if rope_positions.dim() == 1:
            rope_positions = rope_positions.unsqueeze(0).expand(3, -1)
        half = cos_sin.shape[1] // 2
        rope_rows = torch.empty(n, dtype=torch.int32, device=dev)
        q_rope = torch.empty(n, 2 * half, dtype=cos_sin.dtype, device=dev)
        k_rope = torch.empty(n, 2 * half, dtype=cos_sin.dtype, device=dev)
        rope_strides = (rope_positions.stride(0), rope_positions.stride(1))
        cos_sin_stride = cos_sin.stride(0)
    else:
        half = 1
        rope_rows = q_rope = k_rope = None
        rope_positions = slot_positions = cos_sin = section_table = cmp_rows
        rope_strides = (0, 0)
        cos_sin_stride = 0
    if n == 0:
        return cmp_rows, ring_rows, rope_rows, q_rope, k_rope
    block_half = triton.next_power_of_2(half)
    pdl = pdl_enabled()
    launch = {"launch_pdl": True} if pdl else {}
    _qsa_plan_rows_kernel[(n,)](
        out_loc, positions, token_to_req, ring_slots, cu_seqlens, cmp_rows, ring_rows,
        rope_positions, rope_strides[0], rope_strides[1], slot_positions,
        cos_sin, cos_sin_stride, section_table,
        rope_rows if has_mrope else cmp_rows, q_rope if has_mrope else cmp_rows,
        cmp_scratch_base,
        RATIO=ratio, RING=ring_capacity, HAS_MROPE=has_mrope, HALF=half, BLOCK_HALF=block_half, USE_PDL=pdl,
        num_warps=1, **launch,
    )
    if has_mrope:
        _qsa_group_rope_kernel[(n,)](
            out_loc, slot_positions, cos_sin, cos_sin_stride, section_table, k_rope,
            RATIO=ratio, HALF=half, BLOCK_HALF=block_half, USE_PDL=pdl,
            num_warps=1, **launch,
        )
    return cmp_rows, ring_rows, rope_rows, q_rope, k_rope


__all__ = ["qsa_plan_index_writes"]
