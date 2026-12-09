"""Decode attend over a host-placed QSA pool through the per-layer device hot cache.

Per layer, after this forward's K/V are stored: ``qsa_hot_resolve`` translates every selected page
to its hot slot (hit) or its host page (read in place) and claims slots for missing pages,
attention reads both sources through that translated table, and ``hot_fill`` then copies the
claimed host pages into their slots, so they are hits from the next forward on. Every shape is
fixed by the row count and selection width, so the path replays inside a captured graph.
``hot_begin_forward`` must run once per forward (prefill included) before the first layer.

After a final prefill chunk, ``warm_from_prefill`` claims the union of the pages the chunk's last
rows selected, newest rows first, so the first decode steps start warm.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from freetoken.core import Batch
    from freetoken.kvcache.qsa_host_tier import QSAHostTier

    from .qsa_sparse import QSASparseAttnBackend, QSASparseMetadata

# Pages one layer may load per decode step: bounds what a step adds to its in-place reads.
HOT_LOAD_BUDGET = 32
# Prefill rows that warm the cache, newest first: claims go to whoever comes first.
WARM_SEGMENTS = (64, 192, 256)


def hot_begin_forward(tier: QSAHostTier, out_loc: torch.Tensor) -> None:
    """Open a forward on the hot cache (``kernel/triton/qsa/residency.py``); once per forward, before the first QSA layer."""
    from freetoken.kernel.triton.qsa.residency import hot_begin_forward as begin

    begin(tier, out_loc)


def hot_buffers(tier: QSAHostTier, max_bs: int, pages: int, device: torch.device) -> dict[str, torch.Tensor]:
    """The per-step buffers ``decode_attend`` writes; allocate them with the capture so a graph keeps their addresses."""
    slots = max(tier.hot_pages, 1)
    return {
        "xlat": torch.zeros((max_bs, pages), dtype=torch.int32, device=device),
        "plan_src": torch.zeros(slots, dtype=torch.int32, device=device),
        "plan_dst": torch.zeros(slots, dtype=torch.int32, device=device),
        "copy_len": torch.zeros(1, dtype=torch.int64, device=device),
    }


def hot_fill(
    tier: QSAHostTier,
    layer_slot: int,
    plan_src: torch.Tensor,
    plan_dst: torch.Tensor,
    copy_len: torch.Tensor,
    budget: int,
) -> None:
    """Copy the admitted claims of one layer (host page ``plan_src[i]`` -> slot ``plan_dst[i]``) for every bank."""
    from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

    assert budget <= min(plan_src.numel(), plan_dst.numel())
    torch.clamp(tier.count[layer_slot : layer_slot + 1], max=budget, out=copy_len)
    fast_index_copy_multi_jit(
        tier.hot_dst_ptrs[layer_slot], tier.host_src_ptrs[layer_slot], tier.feat_bytes, plan_dst, plan_src, copy_len
    )


def _hot_slabs(tier: QSAHostTier, layer_slot: int) -> tuple:
    scales = (None, None) if tier.hot_k_scale is None else (tier.hot_k_scale[layer_slot], tier.hot_v_scale[layer_slot])
    return (tier.hot_k[layer_slot], tier.hot_v[layer_slot], *scales)


def decode_attend(
    backend: QSASparseAttnBackend,
    tier: QSAHostTier,
    q: torch.Tensor,
    indices: torch.Tensor,
    layer_id: int,
    md: QSASparseMetadata,
    batch: Batch,
    buffers: dict[str, torch.Tensor] | None,
) -> torch.Tensor:
    """Attend decode or verify rows: hot pages from the device slots, the rest in place from the host pool."""
    from freetoken.kernel.triton.qsa.attend import qsa_sparse_paged_attention
    from freetoken.kernel.triton.qsa.residency import qsa_hot_resolve

    pool = backend.kvcache
    k_cache, v_cache = pool.k_cache(layer_id), pool.v_cache(layer_id)
    # positions: the same live-prefix trim as the device pool's attend, so both split the scan alike
    common = {
        "kv_format": pool.kv_format,
        "k_scale": pool.k_scale(layer_id),
        "v_scale": pool.v_scale(layer_id),
        "positions": batch.positions,
    }
    if tier is None or tier.hot_k is None:
        return qsa_sparse_paged_attention(
            q, k_cache, v_cache, indices, md.block_table, md.token_to_req, torch.empty_like(q), **common
        )

    layer_slot = pool._dense(layer_id)
    bs, pages = md.block_table.shape
    if buffers is None:
        buffers = hot_buffers(tier, bs, pages, q.device)
    xlat = buffers["xlat"][:bs, :pages]
    budget = min(HOT_LOAD_BUDGET, tier.hot_pages)
    qsa_hot_resolve(
        indices,
        md.token_to_req,
        md.block_table,
        md.seq_lens,
        md.cu_seqlens,
        tier.tagword[layer_slot],
        tier.used[layer_slot],
        tier.claimcnt[layer_slot],
        tier.step,
        xlat,
        buffers["plan_src"],
        buffers["plan_dst"],
        tier.count[layer_slot : layer_slot + 1],
        num_pool_pages=k_cache.shape[0],
        page_size=backend.page_size,
        budget=budget,
        stats=tier.stats[layer_slot],
    )
    out = qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        indices,
        xlat,
        md.token_to_req,
        torch.empty_like(q),
        hot=_hot_slabs(tier, layer_slot),
        **common,
    )
    # after the attend: a slot this layer hit keeps its bytes until here
    hot_fill(tier, layer_slot, buffers["plan_src"], buffers["plan_dst"], buffers["copy_len"], budget)
    return out


def _warm_segments(batch: Batch, qo_indptr: list[int]) -> list[list[tuple[int, int]]]:
    """Row ranges of each warm-up segment, newest segment first, over requests whose next forward decodes."""
    segments: list[list[tuple[int, int]]] = [[] for _ in WARM_SEGMENTS]
    for i, req in enumerate(batch.reqs):
        if not req.can_decode:
            continue
        start, end = qo_indptr[i], qo_indptr[i + 1]
        for ranges, rows in zip(segments, WARM_SEGMENTS):
            low = max(start, end - rows)
            if low < end:
                ranges.append((low, end))
            end = low
    return segments


def warm_from_prefill(
    backend: QSASparseAttnBackend,
    tier: QSAHostTier,
    indices: torch.Tensor,
    layer_id: int,
    md: QSASparseMetadata,
    batch: Batch,
) -> None:
    """After a prefill layer's attend: load the pages the last (up to 512) rows of each finishing request selected.

    Segments go newest first and claim on top of each other within the forward, so when slots
    collide the latest rows' pages win; at most the whole cache (C pages) moves, once per request.
    """
    if tier is None or tier.hot_k is None:
        return
    from freetoken.kernel.triton.qsa.residency import qsa_hot_resolve

    segments = _warm_segments(batch, md.qo_indptr_cpu.tolist())
    if not any(segments):
        return
    pool = backend.kvcache
    layer_slot = pool._dense(layer_id)
    slots = tier.hot_pages
    device = indices.device
    xlat = torch.empty_like(md.block_table)  # the translation is not used: nothing attends here
    plan_src = torch.empty(slots, dtype=torch.int32, device=device)
    plan_dst = torch.empty(slots, dtype=torch.int32, device=device)
    copy_len = torch.empty(1, dtype=torch.int64, device=device)
    for ranges in segments:
        if not ranges:
            continue
        if len(ranges) == 1:
            rows = slice(*ranges[0])
            seg_indices, seg_t2r = indices[rows], md.token_to_req[rows]
        else:
            rows = torch.cat([torch.arange(lo, hi, dtype=torch.int64) for lo, hi in ranges]).to(device, non_blocking=True)
            seg_indices, seg_t2r = indices.index_select(0, rows), md.token_to_req.index_select(0, rows)
        qsa_hot_resolve(
            seg_indices,
            seg_t2r,
            md.block_table,
            md.seq_lens,
            md.cu_seqlens,
            tier.tagword[layer_slot],
            tier.used[layer_slot],
            tier.claimcnt[layer_slot],
            tier.step,
            xlat,
            plan_src,
            plan_dst,
            tier.count[layer_slot : layer_slot + 1],
            num_pool_pages=pool.k_cache(layer_id).shape[0],
            page_size=backend.page_size,
            budget=slots,
            warm=True,
        )
    hot_fill(tier, layer_slot, plan_src, plan_dst, copy_len, slots)


__all__ = ["HOT_LOAD_BUDGET", "decode_attend", "hot_begin_forward", "hot_buffers", "hot_fill", "warm_from_prefill"]
