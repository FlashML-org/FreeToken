"""Prefill attend over a host-placed QSA pool: stage the pages the chunk selects into a device window.

Reading a long prefill's selection in place moves ``rows x select_width`` tokens over PCIe per layer;
the union of the pages those rows select is at most the cached pages. Per layer: mark the selected
logical pages (``qsa_mark_pages``), compact them request by request (``plan_stage``), copy them from
the host slabs into the window with one ``fast_index_copy_multi`` launch (K, V and their scales) and
attend over the window through a translated block table. A union larger than the window attends in
several passes folded by log2-sum-exp. This forward's K/V must already be stored: its own pages are in
the union and are read back from the host.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from freetoken.core import Batch
    from freetoken.kvcache.qsa_host_tier import QSAHostTier

    from .qsa_sparse import QSASparseAttnBackend, QSASparseMetadata


def _cached_tokens(md: QSASparseMetadata, page_size: int) -> int:
    """Tokens of every page the batch's requests hold, from the host copy of their lengths (no sync)."""
    return sum(-(-length // page_size) * page_size for length in md.kv_len_cpu.tolist())


def prefill_attend(
    backend: QSASparseAttnBackend,
    tier: QSAHostTier,
    q: torch.Tensor,
    indices: torch.Tensor,
    layer_id: int,
    md: QSASparseMetadata,
    batch: Batch,
) -> torch.Tensor:
    """Attend each prefill row over its selected tokens, staged through ``tier``'s window when that moves less."""
    from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit
    from freetoken.kernel.triton.qsa.attend import qsa_sparse_paged_attention
    from freetoken.kernel.triton.qsa.stage import plan_stage, qsa_mark_pages, staging_moves_less

    pool = backend.kvcache
    kv_format = pool.kv_format
    out = torch.empty_like(q)
    rows = q.shape[0]
    page_size = backend.page_size
    if tier.stage_k is None or not staging_moves_less(rows, indices.shape[1], _cached_tokens(md, page_size)):
        return qsa_sparse_paged_attention(
            q,
            pool.k_cache(layer_id),
            pool.v_cache(layer_id),
            indices,
            md.block_table,
            md.token_to_req,
            out,
            kv_format=kv_format,
            k_scale=pool.k_scale(layer_id),
            v_scale=pool.v_scale(layer_id),
            positions=batch.positions,
        )

    block_table = md.block_table
    marks = torch.zeros(block_table.shape, dtype=torch.int32, device=q.device)
    qsa_mark_pages(indices, md.token_to_req, marks, page_size)
    # The attend kernel masks a token whose page is outside the pool; the copy would read past the slab instead.
    marks.masked_fill_((block_table < 0) | (block_table >= tier.num_pool_pages), 0)
    rank, pages, count = plan_stage(marks, block_table)

    capacity = tier.stage_k.shape[0]
    passes = max(1, -(-count // capacity))
    folding = {}
    if passes > 1:
        from freetoken.kernel.triton.qsa.attend import fold_attention_pass

        assert rows <= tier.fold_total.shape[0], f"{rows} prefill rows exceed the fold workspace ({tier.fold_total.shape[0]})"
        total, total_lse, part_lse = tier.fold_total[:rows], tier.fold_lse[0, :rows], tier.fold_lse[1, :rows]
        total_lse.fill_(-float("inf"))  # the fold skips a total whose lse is -inf, so it needs no zeroing
        folding = {"lse": part_lse}
    slots = torch.arange(min(capacity, count), dtype=torch.int32, device=q.device)
    src_ptrs = tier.host_src_ptrs[pool._dense(layer_id)]
    for index in range(passes):
        start = index * capacity
        span = min(capacity, count - start)
        if span > 0:
            fast_index_copy_multi_jit(tier.stage_dst_ptrs, src_ptrs, tier.feat_bytes, slots[:span], pages[start : start + span])
        window_table = torch.where((rank >= start) & (rank < start + span), rank - start, -1)
        qsa_sparse_paged_attention(
            q,
            tier.stage_k,
            tier.stage_v,
            indices,
            window_table,
            md.token_to_req,
            out,
            kv_format=kv_format,
            k_scale=tier.stage_k_scale,
            v_scale=tier.stage_v_scale,
            positions=batch.positions,
            **folding,
        )
        if passes > 1:
            # the pass output is the fold's input, and the last fold writes the sum over it
            fold_attention_pass(total, total_lse, out, part_lse, result=out if index == passes - 1 else None)
    return out


__all__ = ["prefill_attend"]
