"""Decode hot cache over a host-resident QSA K/V pool: per-layer residency lookup and claim.

Each QSA layer keeps C device page slots, direct-mapped by physical page (``slot = page % C``).
``tagword[slot]`` is 0 when empty, else ``(step << 32) | (page + 1)`` with ``step`` the forward
that claimed the slot; ``used[slot]`` is the last forward that hit or claimed it.

Rules the kernels keep (the hot slots are copies; the host pool is the only source):

- only pages wholly below the request's already-final length are cached, so a cached page never
  changes while its entry lives;
- every forward first drops the entries of the pages it writes (``hot_begin_forward``);
- a slot claimed in this forward is filled after this layer's attention, so it is a hit only
  from the next forward on, and a slot hit in this forward keeps its bytes until that fill;
- a slot hit or claimed in the previous forward is not reclaimed, and one slot gets one claimer
  per forward, so pages shared by verify rows or requests are moved once.

Misses read the host page in place, so a lost claim costs bandwidth, never correctness.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_RESOLVE_BLOCK = 512
_BEGIN_BLOCK_T = 1024
_BEGIN_BLOCK_C = 1024


@triton.jit
def _qsa_hot_resolve_kernel(
    indices_ptr,
    token_to_req_ptr,
    block_table_ptr,
    seq_lens_ptr,
    cu_seqlens_ptr,
    tagword_ptr,
    used_ptr,
    claimcnt_ptr,
    step_ptr,
    xlat_ptr,
    plan_src_ptr,
    plan_dst_ptr,
    count_ptr,
    stats_ptr,
    stride_indices_row,
    stride_table_req,
    stride_xlat_req,
    num_columns,
    table_width,
    num_requests,
    num_pool_pages,
    num_slots,
    budget,
    PAGE_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    WARM: tl.constexpr,
    HAS_STATS: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = columns < num_columns
    row_ptr = indices_ptr + row * stride_indices_row
    token = tl.load(row_ptr + columns, mask=live, other=-1)
    previous = tl.load(row_ptr + columns - 1, mask=live & (columns > 0), other=-1)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1).to(tl.int64)
    logical_page = tl.maximum(token, 0) // PAGE_SIZE
    # The selection is ascending, so a page's tokens are adjacent and only the first one looks it up.
    leader = (
        live
        & (request >= 0)
        & (request < num_requests)
        & (token >= 0)
        & ((previous < 0) | (previous // PAGE_SIZE != logical_page))
        & (logical_page < table_width)
    )
    physical = tl.load(
        block_table_ptr + safe_request * stride_table_req + logical_page, mask=leader, other=-1
    )
    seq_len = tl.load(seq_lens_ptr + safe_request)
    if WARM:
        frontier = seq_len // PAGE_SIZE
    else:
        rows = tl.load(cu_seqlens_ptr + safe_request + 1) - tl.load(cu_seqlens_ptr + safe_request)
        frontier = tl.maximum(seq_len - rows, 0) // PAGE_SIZE
    in_pool = leader & (physical >= 0) & (physical < num_pool_pages)
    cacheable = in_pool & (logical_page < frontier)
    page = tl.maximum(physical, 0).to(tl.int64)
    slot = page % num_slots
    step = tl.load(step_ptr)
    tag = tl.load(tagword_ptr + slot, mask=cacheable, other=0)
    # A slot claimed in this forward is filled after this layer's attention: not a hit yet.
    hit = cacheable & ((tag & 0xFFFFFFFF) == page + 1) & ((tag >> 32) != step)
    tl.store(used_ptr + slot, step, mask=hit)
    target = tl.where(hit, num_pool_pages + slot.to(tl.int32), tl.where(in_pool, physical, -1))
    tl.store(xlat_ptr + safe_request * stride_xlat_req + logical_page, target, mask=leader)

    miss = cacheable & ~hit
    last_used = tl.load(used_ptr + slot, mask=miss, other=0)
    free = (tag == 0) | ((last_used < step - 1) & ((tag >> 32) != step))
    want = miss & free
    ticket = tl.atomic_add(claimcnt_ptr + slot, 1, mask=want)
    claimer = want & (ticket == 0)
    position = tl.atomic_add(count_ptr + tl.zeros_like(slot), 1, mask=claimer)
    admitted = claimer & (position < budget)
    tl.store(plan_src_ptr + position, physical, mask=admitted)
    tl.store(plan_dst_ptr + position, slot.to(tl.int32), mask=admitted)
    tl.store(tagword_ptr + slot, (step.to(tl.int64) << 32) | (page + 1), mask=admitted)
    tl.store(used_ptr + slot, step, mask=admitted)
    if HAS_STATS:
        tl.atomic_add(stats_ptr, tl.sum(in_pool.to(tl.int64), axis=0))
        tl.atomic_add(stats_ptr + 1, tl.sum(hit.to(tl.int64), axis=0))
        tl.atomic_add(stats_ptr + 2, tl.sum(admitted.to(tl.int64), axis=0))


def qsa_hot_resolve(
    indices: torch.Tensor,
    token_to_req: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    tagword: torch.Tensor,
    used: torch.Tensor,
    claimcnt: torch.Tensor,
    step: torch.Tensor,
    xlat: torch.Tensor,
    plan_src: torch.Tensor,
    plan_dst: torch.Tensor,
    count: torch.Tensor,
    num_pool_pages: int,
    page_size: int,
    budget: int,
    warm: bool = False,
    stats: torch.Tensor | None = None,
) -> None:
    """Translate each row's selected pages for one layer and claim slots for the missing ones.

    ``xlat[req, logical page]`` gets ``num_pool_pages + slot`` for a hit, the physical page for a
    miss (read in place) and -1 for a page outside the pool. Each claimed slot appends
    ``(physical page, slot)`` to ``plan_src``/``plan_dst`` at ``count``; the first ``budget``
    appends are admitted and retag their slot, the rest change nothing. ``count`` keeps counting
    past ``budget``, so the fill clamps it. ``warm`` takes the cacheable frontier at
    ``seq_lens // page_size`` (after a prefill) instead of below this forward's rows. ``stats``
    (int64 [3]) accumulates pages looked up, hits and admitted claims.
    """
    rows, columns = indices.shape
    num_requests, table_width = block_table.shape
    slots = tagword.shape[0]
    if not rows or not num_requests:
        return
    assert indices.dtype == token_to_req.dtype == block_table.dtype == torch.int32
    assert seq_lens.dtype == cu_seqlens.dtype == xlat.dtype == torch.int32
    assert plan_src.dtype == plan_dst.dtype == torch.int32
    assert tagword.dtype == count.dtype == torch.int64 and count.numel() == 1
    assert used.dtype == claimcnt.dtype == step.dtype == torch.int32
    assert tagword.shape == used.shape == claimcnt.shape == (slots,) and slots > 0
    assert tagword.stride(0) == used.stride(0) == claimcnt.stride(0) == 1
    assert indices.stride(1) == block_table.stride(1) == xlat.stride(1) == 1
    assert token_to_req.shape == (rows,) and token_to_req.stride(0) == 1
    assert xlat.shape[0] >= num_requests and xlat.shape[1] >= table_width
    assert 0 < budget <= min(plan_src.numel(), plan_dst.numel())
    assert stats is None or (stats.dtype == torch.int64 and stats.numel() >= 3)
    _qsa_hot_resolve_kernel[(rows, triton.cdiv(columns, _RESOLVE_BLOCK))](
        indices,
        token_to_req,
        block_table,
        seq_lens,
        cu_seqlens,
        tagword,
        used,
        claimcnt,
        step,
        xlat,
        plan_src,
        plan_dst,
        count,
        stats if stats is not None else count,
        indices.stride(0),
        block_table.stride(0),
        xlat.stride(0),
        columns,
        table_width,
        num_requests,
        num_pool_pages,
        slots,
        budget,
        PAGE_SIZE=page_size,
        BLOCK=_RESOLVE_BLOCK,
        WARM=warm,
        HAS_STATS=stats is not None,
        num_warps=4,
    )


@triton.jit
def _hot_begin_forward_kernel(
    out_loc_ptr,
    tagword_ptr,
    claimcnt_ptr,
    count_ptr,
    step_ptr,
    num_tokens,
    num_slots,
    stride_tag_layer,
    stride_claim_layer,
    PAGE_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    layer = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    if part == 0:
        for start in range(0, num_slots, BLOCK_C):
            offsets = start + tl.arange(0, BLOCK_C)
            tl.store(claimcnt_ptr + layer * stride_claim_layer + offsets, 0, mask=offsets < num_slots)
        tl.store(count_ptr + layer, 0)
        if layer == 0:
            tl.store(step_ptr, tl.load(step_ptr) + 1)
    tokens = part * BLOCK_T + tl.arange(0, BLOCK_T)
    loc = tl.load(out_loc_ptr + tokens, mask=tokens < num_tokens, other=-1).to(tl.int64)
    live = loc >= 0
    page = loc // PAGE_SIZE
    row_ptr = tagword_ptr + layer * stride_tag_layer + page % num_slots
    tag = tl.load(row_ptr, mask=live, other=0)
    # Only zeros are stored, so tokens of different pages sharing a slot cannot race.
    stale = live & ((tag & 0xFFFFFFFF) == page + 1)
    tl.store(row_ptr, tl.zeros_like(tag), mask=stale)


def hot_begin_forward(tier, out_loc: torch.Tensor) -> None:
    """Open a forward: advance ``tier.step``, clear every layer's claim counters and load count,
    and drop the entries of the pages ``out_loc`` writes (a freed page is rewritten by its next
    owner before anyone reads it). Fixed shapes, no host sync: safe inside a captured graph."""
    tagword = tier.tagword
    if tier.hot_k is None or tagword is None or not tagword.shape[1]:
        return
    layers, slots = tagword.shape
    assert out_loc.dim() == 1 and out_loc.stride(0) == 1
    assert tier.claimcnt.shape == tagword.shape and tier.count.shape == (layers,)
    assert tagword.stride(1) == tier.claimcnt.stride(1) == tier.count.stride(0) == 1
    tokens = out_loc.numel()
    _hot_begin_forward_kernel[(layers, max(1, triton.cdiv(tokens, _BEGIN_BLOCK_T)))](
        out_loc,
        tagword,
        tier.claimcnt,
        tier.count,
        tier.step,
        tokens,
        slots,
        tagword.stride(0),
        tier.claimcnt.stride(0),
        PAGE_SIZE=tier.hot_k.shape[2],
        BLOCK_T=_BEGIN_BLOCK_T,
        BLOCK_C=_BEGIN_BLOCK_C,
        num_warps=4,
    )


__all__ = ["hot_begin_forward", "qsa_hot_resolve"]
