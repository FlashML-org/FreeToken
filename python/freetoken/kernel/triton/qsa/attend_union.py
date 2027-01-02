# SPDX-License-Identifier: Apache-2.0
"""Sparse paged GQA for QSA prefill with the K/V loads shared by neighbouring query rows.

``attend.py`` runs one program per query row: every row loads its own selected tokens. In a
prefill chunk neighbouring rows select mostly the same blocks, so here ``UNION_ROWS``
consecutive rows share one program that loads the union of their selections once:

1. scatter: each row ORs one bit per selected token into ``bitmap[group, block]``; bit
   ``r * ratio + j`` says row ``r`` of the group selected token ``j`` of the block.
2. compact: per group, the non-zero bitmap words become ascending ``(block, bits)`` columns.
3. attend: one program per (group, kv_head) over the union; a row's scores for tokens it did
   not select are masked before the softmax.

A wider group loads less but every row then multiplies against the whole union, so the gain
peaks at a small group. Rows whose request differs from the first row of their group get no
bits and are recomputed by the per-row kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.kv_rows import kv_row_scale, kv_scale_args, kv_tile_staged
from freetoken.kvcache.format import NONE, ROW_SCALE_FORMATS, KVFormat

# measured on sm_86 (99 KB shared memory per SM) at 8K-25K contexts: 4 rows beat 2 and 8
UNION_ROWS = 4
# below this the per-row kernel's split-K profiles win and the union build does not pay off
UNION_MIN_ROWS = 256
_BLOCK_N = 64
_SCAN = 256


@triton.jit
def _union_scatter_kernel(
    indices_ptr,
    token_to_req_ptr,
    bitmap_ptr,
    stride_indices_row,
    stride_bitmap,
    num_words,
    WIDTH: tl.constexpr,
    G: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    group = row // G
    same_request = tl.load(token_to_req_ptr + row) == tl.load(token_to_req_ptr + group * G)
    row_shift = (row % G).to(tl.int32) * RATIO
    offsets = tl.arange(0, BLOCK)
    one = tl.full((BLOCK,), 1, dtype=tl.int32)
    for start in range(0, WIDTH, BLOCK):
        columns = start + offsets
        token = tl.load(indices_ptr + row * stride_indices_row + columns, mask=columns < WIDTH, other=-1)
        block = token // RATIO
        valid = (token >= 0) & (block < num_words) & same_request
        bit = one << (row_shift + token % RATIO)
        tl.atomic_or(bitmap_ptr + group * stride_bitmap + tl.maximum(block, 0), bit, mask=valid)


@triton.jit
def _union_compact_kernel(
    bitmap_ptr,
    ublock_ptr,
    ubits_ptr,
    ulen_ptr,
    stride_bitmap,
    stride_u,
    num_words,
    u_width,
    BLOCK: tl.constexpr,
) -> None:
    group = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    base = tl.zeros((1,), dtype=tl.int32)
    for tile in range(0, (num_words + BLOCK - 1) // BLOCK):
        words = tile * BLOCK + offsets
        bits = tl.load(bitmap_ptr + group * stride_bitmap + words, mask=words < num_words, other=0)
        present = bits != 0
        flags = present.to(tl.int32)
        column = base + tl.cumsum(flags, axis=0) - 1
        keep = present & (column < u_width)
        tl.store(ublock_ptr + group * stride_u + column, words.to(tl.int32), mask=keep)
        tl.store(ubits_ptr + group * stride_u + column, bits, mask=keep)
        base += tl.sum(flags, axis=0)
    tl.store(ulen_ptr + group + tl.arange(0, 1), tl.minimum(base, u_width))


@triton.jit
def _qsa_union_gqa_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    ublock_ptr,
    ubits_ptr,
    ulen_ptr,
    token_to_req_ptr,
    block_table_ptr,
    output_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_k_scale,
    stride_v_scale,
    stride_u,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    G: tl.constexpr,
    RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROW_ONES: tl.constexpr,
    KV_FMT: tl.constexpr,
) -> None:
    group = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)

    m_offsets = tl.arange(0, BLOCK_M)
    m_row = m_offsets // GROUP_SIZE
    m_head = m_offsets % GROUP_SIZE
    dim_offsets = tl.arange(0, HEAD_DIM)
    n_offsets = tl.arange(0, BLOCK_N)
    n_block = n_offsets // RATIO
    n_token = n_offsets % RATIO
    first_head = kv_head * GROUP_SIZE

    rows = group * G + m_row
    request = tl.load(token_to_req_ptr + group * G)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1).to(tl.int64)
    row_request = tl.load(token_to_req_ptr + rows, mask=rows < num_rows, other=-1)
    # a row of another request is left unwritten: the caller recomputes it
    row_ok = (rows < num_rows) & (request >= 0) & (request < num_requests) & (row_request == request)
    query = tl.load(
        q_ptr + rows[:, None] * stride_q_row + (first_head + m_head)[:, None] * stride_q_head + dim_offsets[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )

    union_blocks = tl.load(ulen_ptr + group)
    num_tiles = (union_blocks * RATIO + BLOCK_N - 1) // BLOCK_N

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

    for tile in range(0, num_tiles):
        u_column = tile * (BLOCK_N // RATIO) + n_block
        in_union = u_column < union_blocks
        block = tl.load(ublock_ptr + group * stride_u + u_column, mask=in_union, other=0)
        bits = tl.load(ubits_ptr + group * stride_u + u_column, mask=in_union, other=0)
        token = block * RATIO + n_token
        logical_page = token // PAGE_SIZE
        page_offset = token % PAGE_SIZE
        # a token no row selected (the rest of an open block) may hold stale K/V: never load it
        col_ok = in_union & ((bits & (ROW_ONES << n_token)) != 0) & (logical_page < PAGE_TABLE_WIDTH)
        physical_page = tl.load(
            block_table_ptr + safe_request * stride_table_req + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=col_ok,
            other=-1,
        )
        col_ok &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        k_ptrs = (
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[:, None]
        )
        v_ptrs = (
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :]
        )
        keys = kv_tile_staged(k_ptrs, col_ok[None, :], KV_FMT)
        values = kv_tile_staged(v_ptrs, col_ok[:, None], KV_FMT)
        scale_rows = safe_page * PAGE_SIZE + page_offset
        key_scales = kv_row_scale(k_scale_ptr + scale_rows * stride_k_scale + kv_head, col_ok, KV_FMT)
        value_scales = kv_row_scale(v_scale_ptr + scale_rows * stride_v_scale + kv_head, col_ok, KV_FMT)
        member = (((bits[None, :] >> (m_row[:, None] * RATIO + n_token[None, :])) & 1) != 0) & col_ok[None, :]
        scores = tl.dot(query, keys)
        scores *= softmax_scale_log2
        scores = tl.where(member, scores * key_scales[None, :], -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(member, tl.math.exp2(scores - next_max[:, None]), 0.0)
        accumulator = tl.dot(
            (probabilities * value_scales[None, :]).to(values.dtype), values, acc=accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None], accumulator / tl.maximum(normalizer[:, None], 1.0e-20), 0.0
    )
    tl.store(
        output_ptr
        + rows[:, None] * stride_output_row
        + (first_head + m_head)[:, None] * stride_output_head
        + dim_offsets[None, :],
        normalized_output,
        mask=row_ok[:, None],
    )


def qsa_union_supported(kv_format: KVFormat) -> bool:
    """bf16 and the per-row-scale formats on CUDA; the nvfp4 and ROCm tile readers are not wired in."""
    return kv_format.name in ROW_SCALE_FORMATS and torch.version.hip is None


def qsa_sparse_paged_attention_union(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    context_tokens: int,
    ratio: int,
    out: torch.Tensor | None = None,
    kv_format: KVFormat = NONE,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    rows_per_group: int = UNION_ROWS,
) -> torch.Tensor:
    """``qsa_sparse_paged_attention`` for prefill-sized batches. ``context_tokens`` bounds every selected token index (exclusive)."""
    from .attend import qsa_sparse_paged_attention

    g = rows_per_group
    rows, width = logical_indices.shape
    assert qsa_union_supported(kv_format), kv_format.name
    assert q.ndim == 3 and k_cache.ndim == 4 and v_cache.shape == k_cache.shape and q.shape[0] == rows
    assert g & (g - 1) == 0 and g * ratio <= 32, "one int32 holds the group's row x token bits"
    assert k_cache.shape[1] % ratio == 0 and _BLOCK_N % ratio == 0
    assert logical_indices.dtype == block_table.dtype == token_to_req.dtype == torch.int32
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == token_to_req.stride(0) == 1
    if not kv_format.quantized:
        assert q.dtype == k_cache.dtype == v_cache.dtype
    k_scale_arg, v_scale_arg, stride_k_scale, stride_v_scale = kv_scale_args(
        kv_format, k_cache, v_cache, k_scale, v_scale, q, shape=(k_cache.shape[0] * k_cache.shape[1], k_cache.shape[2])
    )
    if out is None:
        out = torch.empty_like(q)
    assert out.shape == q.shape and out.dtype == q.dtype and out.stride(2) == 1
    if not rows:
        return out

    device = q.device
    groups = triton.cdiv(rows, g)
    num_words = triton.cdiv(context_tokens, ratio)
    # a row selects at most cdiv(width, ratio) blocks plus its open block
    u_width = min(num_words, g * (triton.cdiv(width, ratio) + 1))
    bitmap = torch.zeros((groups, num_words), dtype=torch.int32, device=device)
    ublock = torch.empty((groups, u_width), dtype=torch.int32, device=device)
    ubits = torch.empty((groups, u_width), dtype=torch.int32, device=device)
    ulen = torch.empty((groups,), dtype=torch.int32, device=device)
    _union_scatter_kernel[(rows,)](
        logical_indices, token_to_req, bitmap, logical_indices.stride(0), bitmap.stride(0), num_words,
        WIDTH=width, G=g, RATIO=ratio, BLOCK=_SCAN, num_warps=4,
    )
    _union_compact_kernel[(groups,)](
        bitmap, ublock, ubits, ulen, bitmap.stride(0), ublock.stride(0), num_words, u_width,
        BLOCK=_SCAN, num_warps=4,
    )

    group_size = q.shape[1] // k_cache.shape[2]
    assert group_size & (group_size - 1) == 0
    row_ones = sum(1 << (r * ratio) for r in range(g))
    if row_ones >= 1 << 31:
        row_ones -= 1 << 32
    _qsa_union_gqa_kernel[(groups, k_cache.shape[2])](
        q, k_cache, v_cache, k_scale_arg, v_scale_arg, ublock, ubits, ulen, token_to_req, block_table, out,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        stride_k_scale, stride_v_scale,
        ublock.stride(0), block_table.stride(0), out.stride(0), out.stride(1),
        rows, k_cache.shape[0], block_table.shape[0],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        G=g,
        RATIO=ratio,
        HEAD_DIM=q.shape[2],
        BLOCK_M=g * group_size,
        BLOCK_N=_BLOCK_N,
        ROW_ONES=row_ones,
        KV_FMT=kv_format.name,
        num_warps=8,
        # the decoded tiles of a quantized format are staged in shared memory: two stages of
        # 64-token tiles need 116 KB, an sm_86 SM has 99 KB
        num_stages=1 if kv_format.quantized else 2,
    )

    if block_table.shape[0] > 1:
        first = token_to_req[torch.arange(rows, device=device) // g * g]
        left = (token_to_req != first).nonzero(as_tuple=True)[0]
        if left.numel():
            out[left] = qsa_sparse_paged_attention(
                q[left].contiguous(), k_cache, v_cache, logical_indices[left].contiguous(), block_table,
                token_to_req[left].contiguous(), None, kv_format=kv_format, k_scale=k_scale, v_scale=v_scale,
                positions=None if positions is None else positions[left].contiguous(),
            )
    return out


__all__ = ["UNION_MIN_ROWS", "UNION_ROWS", "qsa_sparse_paged_attention_union", "qsa_union_supported"]
