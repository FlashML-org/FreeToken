# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM (vllm/models/qwen4_exp/nvidia/ops/qsa.py)
"""Sparse paged GQA over the QSA selection."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.bf16_linear import pdl_enabled
from freetoken.kernel.triton.kv_rows import kv_row_scale, kv_scale_args, kv_tile, kv_tile_fp4
from freetoken.kvcache.format import NONE, KVFormat


@triton.jit
def _hot(base, shift, TOKEN_AXIS: tl.constexpr):
    """``base`` moved per token into the hot slab; a ``None`` shift (no hot tier) leaves it as it is."""
    if shift is not None:
        if TOKEN_AXIS == 0:
            base += shift[:, None]
        elif TOKEN_AXIS == 1:
            base += shift[None, :]
        else:
            base += shift
    return base


@triton.jit
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    positions_ptr,
    partial_output_ptr,
    partial_lse_ptr,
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
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    num_hot_blocks,
    hot_k_offset,
    hot_v_offset,
    hot_k_scale_offset,
    hot_v_scale_offset,
    lse_ptr,
    stride_lse_row,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    HOT_TIER: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_FMT: tl.constexpr,
    USE_PDL: tl.constexpr,
    BOUNDED: tl.constexpr,
) -> None:
    # row * stride can overflow int32 for large row counts.
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634
    page_limit = num_cache_blocks
    if HOT_TIER:
        page_limit += num_hot_blocks

    # Dynamic bounds avoid padded main-loop iterations for uneven splits; BOUNDED trims to each row's live prefix.
    if BOUNDED:
        live_cols = tl.minimum(tl.maximum(tl.load(positions_ptr + row), 0) + 1, TOPK)
        live_tiles = (live_cols + BLOCK_N - 1) // BLOCK_N
        split_tile_start = split_id * live_tiles // NUM_SPLITS
        split_tile_end = (split_id + 1) * live_tiles // NUM_SPLITS
    else:
        split_tile_start = split_id * NUM_TILES // NUM_SPLITS
        split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request.to(tl.int64) * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < page_limit)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        k_shift, v_shift, k_scale_shift, v_scale_shift = None, None, None, None
        if HOT_TIER:
            # the hot slabs have the pool's strides, so a hot page is a page index from 0 plus its bank's slab offset
            hot = physical_page >= num_cache_blocks
            safe_page = tl.where(hot, safe_page - num_cache_blocks, safe_page)
            # the where hides the offsets' alignment (the wrapper asserts it) and the K/V loads would go scalar
            k_shift = tl.multiple_of(tl.where(hot, hot_k_offset, 0), 16)
            v_shift = tl.multiple_of(tl.where(hot, hot_v_offset, 0), 16)
            k_scale_shift = tl.multiple_of(tl.where(hot, hot_k_scale_offset, 0), 16)
            v_scale_shift = tl.multiple_of(tl.where(hot, hot_v_scale_offset, 0), 16)
        # bf16 loads directly: through kv_tile the 64-row tile is scheduled differently and its register use changes
        if KV_FMT == "none":
            keys = tl.load(
                _hot(k_cache_ptr, k_shift, 1)
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
            )
            values = tl.load(
                _hot(v_cache_ptr, v_shift, 0)
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
        elif KV_FMT == "nvfp4":
            slot_rows = (safe_page * PAGE_SIZE + page_offset)[:, None]
            keys = tl.trans(
                kv_tile_fp4(
                    _hot(k_cache_ptr, k_shift, 0) + (safe_page * stride_k_block + page_offset * stride_k_token)[:, None] + kv_head * stride_k_head,
                    _hot(k_scale_ptr, k_scale_shift, 0) + slot_rows * stride_k_scale + kv_head * (HEAD_DIM // 16),
                    valid,
                    HEAD_DIM,
                )
            )
            values = kv_tile_fp4(
                _hot(v_cache_ptr, v_shift, 0) + (safe_page * stride_v_block + page_offset * stride_v_token)[:, None] + kv_head * stride_v_head,
                _hot(v_scale_ptr, v_scale_shift, 0) + slot_rows * stride_v_scale + kv_head * (HEAD_DIM // 16),
                valid,
                HEAD_DIM,
            )
        else:
            keys = kv_tile(
                _hot(k_cache_ptr, k_shift, 1)
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                valid[None, :],
                KV_FMT,
            )
            values = kv_tile(
                _hot(v_cache_ptr, v_shift, 0)
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                valid[:, None],
                KV_FMT,
            )
        scale_rows = safe_page * PAGE_SIZE + page_offset
        key_scales = kv_row_scale(_hot(k_scale_ptr, k_scale_shift, None) + scale_rows * stride_k_scale + kv_head, valid, KV_FMT)
        value_scales = kv_row_scale(_hot(v_scale_ptr, v_scale_shift, None) + scale_rows * stride_v_scale + kv_head, valid, KV_FMT)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16.
        scores *= softmax_scale_log2
        scores = tl.where(valid[None, :], scores * key_scales[None, :], -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            (probabilities * value_scales[None, :]).to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    partial_lse = tl.where(
        has_values,
        max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
        -float("inf"),
    )
    if NUM_SPLITS == 1:
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        if WRITE_LSE:
            tl.store(
                lse_ptr + row * stride_lse_row + first_head + head_offsets,
                partial_lse,
                mask=head_offsets < GROUP_SIZE,
            )
    else:
        tl.store(
            partial_output_ptr
            + (
                (split_id.to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS
                + first_head
                + head_offsets[:, None]
            )
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr
            + (split_id.to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_output_row,
    stride_output_head,
    num_rows,
    lse_ptr,
    stride_lse_row,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    lse = tl.load(
        partial_lse_ptr + (split_offsets.to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    partial_output = tl.load(
        partial_output_ptr
        + ((split_offsets[:, None].to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS + head)
        * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )
    if WRITE_LSE:
        tl.store(
            lse_ptr + row * stride_lse_row + head,
            tl.where(has_values, lse_max + tl.math.log2(denominator), -float("inf")),
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _element_offset(tensor: torch.Tensor, base: torch.Tensor) -> int:
    """Elements from ``base`` to ``tensor``: the kernel reaches a hot slab through the pool's pointer."""
    delta = tensor.data_ptr() - base.data_ptr()
    # the kernel declares the offset a multiple of 16 elements; allocator-aligned slabs and per-layer views always are
    assert delta % (16 * tensor.element_size()) == 0, "a hot slab must sit a multiple of 16 elements from the pool"
    return delta // tensor.element_size()


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
    kv_format: KVFormat = NONE,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    *,
    lse: torch.Tensor | None = None,
    hot: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """Run sparse GQA directly over paged K/V caches.

    ``lse`` ([rows, q_heads] float32), when given, receives each head's log2-sum-exp (-inf where it
    read nothing), so passes over disjoint pages fold with ``fold_attention_pass``.
    ``hot`` = ``(hot_k, hot_v, hot_k_scale, hot_v_scale)`` adds a slab of pages laid out like the
    pool: a ``block_table`` entry ``p >= k_cache.shape[0]`` reads hot page ``p - k_cache.shape[0]``.
    """

    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if positions is not None and (
        positions.dtype != torch.int32
        or positions.shape != (q.shape[0],)
        or positions.stride(0) != 1
    ):
        raise ValueError("QSA positions must be one contiguous int32 value per query row")
    if logical_indices.shape[1] <= 0:
        raise ValueError("QSA sparse attention requires a positive selection width")
    if k_cache.shape[3] != kv_format.elem_dim(q.shape[2]) or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    if not kv_format.quantized:
        assert q.dtype == k_cache.dtype == v_cache.dtype
    k_scale_arg, v_scale_arg, stride_k_scale, stride_v_scale = kv_scale_args(
        kv_format, k_cache, v_cache, k_scale, v_scale, q, shape=(k_cache.shape[0] * k_cache.shape[1], k_cache.shape[2])
    )
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1
    if out is None:
        out = torch.empty_like(q)
    assert out.shape == q.shape and out.dtype == q.dtype and out.stride(2) == 1
    if lse is not None:
        assert lse.shape == q.shape[:2] and lse.dtype == torch.float32 and lse.stride(1) == 1
    hot_args = (0, 0, 0, 0, 0)
    if hot is not None:
        hot_k, hot_v, hot_k_scale, hot_v_scale = hot
        assert hot_k.shape[1:] == k_cache.shape[1:] and hot_v.shape == hot_k.shape
        assert hot_k.dtype == k_cache.dtype and hot_v.dtype == v_cache.dtype
        assert hot_k.device == hot_v.device == k_cache.device
        assert hot_k.stride() == k_cache.stride() and hot_v.stride() == v_cache.stride()
        scale_offsets = (0, 0)
        if kv_format.quantized:
            _, _, hot_stride_k_scale, hot_stride_v_scale = kv_scale_args(
                kv_format, hot_k, hot_v, hot_k_scale, hot_v_scale, q, shape=(hot_k.shape[0] * hot_k.shape[1], hot_k.shape[2])
            )
            assert (hot_stride_k_scale, hot_stride_v_scale) == (stride_k_scale, stride_v_scale)
            scale_offsets = (_element_offset(hot_k_scale, k_scale_arg), _element_offset(hot_v_scale, v_scale_arg))
        else:
            assert hot_k_scale is None and hot_v_scale is None
        hot_args = (hot_k.shape[0], _element_offset(hot_k, k_cache), _element_offset(hot_v, v_cache), *scale_offsets)
    if not q.shape[0]:
        return out

    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    base_programs = q.shape[0] * k_cache.shape[2]
    small_profile_limit = 8 if block_m <= 8 else 4

    # Tuned on GB300 for the Qwen-Air TP1, TP2, and TP4 attention shapes.
    # Narrow tiles favor decode; wide tiles improve throughput for prefill.
    if base_programs <= small_profile_limit:
        block_n, target_splits, partial_warps = 16, 64, 4
    elif base_programs < 32:
        block_n, target_splits, partial_warps = 16, 32, 4
    elif base_programs <= 256:
        block_n, target_splits, partial_warps = 64, 8, 2
    elif base_programs <= 512:
        block_n, target_splits, partial_warps = 64, 4, 2
    else:
        block_n, target_splits, partial_warps = 64, 1, 2

    # These tiles were tuned for the GB300's 228KB LDS; AMD parts have less and it varies by arch
    # (e.g. 64KB/CU on RDNA gfx11/gfx12), so k+v staging can overflow. Query the device's actual
    # shared-memory limit rather than assuming a fixed size, and shrink the KV tile only when it
    # doesn't fit -- so a larger-LDS arch keeps the wide tile. ROCm-gated so the NVIDIA tiles stay
    # byte-identical (a small NV part could report a 48KB default and would otherwise clamp).
    if torch.version.hip is not None:
        _props = torch.cuda.get_device_properties(q.device)
        _lds_budget = getattr(_props, "shared_memory_per_block", 64 * 1024) or 64 * 1024
        _kv_bytes = q.element_size()
        while block_n > 16 and 2 * block_n * q.shape[2] * _kv_bytes + 2048 > _lds_budget:
            block_n //= 2

    if kv_format.quantized:
        # wider tiles spill registers once the decode arms are in (sm_80 to sm_120)
        block_n = 16
    num_tiles = triton.cdiv(logical_indices.shape[1], block_n)
    # Avoid empty splits when the selection width is smaller than the profile.
    max_useful_splits = 1 << (num_tiles.bit_length() - 1)
    num_splits = min(max_useful_splits, target_splits)

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    pdl = pdl_enabled()
    positions_arg = positions if positions is not None else token_to_req
    _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        k_scale_arg,
        v_scale_arg,
        logical_indices,
        block_table,
        token_to_req,
        positions_arg,
        partial_output,
        partial_lse,
        out,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        stride_k_scale,
        stride_v_scale,
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        *hot_args,
        out if lse is None else lse,
        0 if lse is None else lse.stride(0),
        TOPK=logical_indices.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        HOT_TIER=hot is not None,
        WRITE_LSE=lse is not None,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        KV_FMT=kv_format.name,
        USE_PDL=pdl,
        BOUNDED=positions is not None,
        num_warps=partial_warps,
        num_stages=2,
        **({"launch_pdl": True} if pdl else {}),
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        out.stride(0),
        out.stride(1),
        q.shape[0],
        out if lse is None else lse,
        0 if lse is None else lse.stride(0),
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        WRITE_LSE=lse is not None,
        USE_PDL=pdl,
        num_warps=2,
        num_stages=1,
        **({"launch_pdl": True} if pdl else {}),
    )
    return out


@triton.jit
def _fold_attention_pass_kernel(
    total_ptr,
    total_lse_ptr,
    part_ptr,
    part_lse_ptr,
    result_ptr,
    stride_total_row,
    stride_total_head,
    stride_part_row,
    stride_part_head,
    stride_result_row,
    stride_result_head,
    stride_lse_row,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    FINAL: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    lse_at = row * stride_lse_row + head
    total_lse = tl.load(total_lse_ptr + lse_at)
    part_lse = tl.load(part_lse_ptr + lse_at)
    peak = tl.maximum(total_lse, part_lse)
    empty = peak == -float("inf")
    shift = tl.where(empty, 0.0, peak)
    keep = tl.math.exp2(total_lse - shift)
    take = tl.math.exp2(part_lse - shift)
    norm = keep + take
    safe_norm = tl.where(empty, 1.0, norm)
    keep = keep / safe_norm
    take = take / safe_norm

    dims = tl.arange(0, BLOCK_D)
    inside = dims < HEAD_DIM
    total_at = total_ptr + row * stride_total_row + head * stride_total_head + dims
    total = tl.load(total_at, mask=inside, other=0.0)
    part = tl.load(part_ptr + row * stride_part_row + head * stride_part_head + dims, mask=inside, other=0.0).to(tl.float32)
    # a side with no weight is skipped rather than scaled, so an accumulator nothing was folded into yet may hold anything
    folded = tl.where(keep > 0, total * keep, 0.0) + tl.where(take > 0, part * take, 0.0)
    if FINAL:
        result_at = result_ptr + row * stride_result_row + head * stride_result_head + dims
        tl.store(result_at, folded.to(result_ptr.dtype.element_ty), mask=inside)
    else:
        tl.store(total_at, folded, mask=inside)
        tl.store(total_lse_ptr + lse_at, shift + tl.math.log2(norm))


def fold_attention_pass(
    total: torch.Tensor,
    total_lse: torch.Tensor,
    part: torch.Tensor,
    part_lse: torch.Tensor,
    result: torch.Tensor | None = None,
) -> None:
    """Fold one attention pass into the float32 ``total`` by log2-sum-exp share.

    ``total`` is ignored where ``total_lse`` is -inf, so a fresh accumulator only needs its lse
    filled. Given ``result`` (which may be ``part``), the fold writes the sum there in its dtype
    and leaves ``total`` and ``total_lse`` as they were: the last pass needs no extra copy.
    """
    rows, heads, head_dim = part.shape
    target = total if result is None else result
    if total.shape != part.shape or target.shape != part.shape or total.dtype != torch.float32:
        raise ValueError("fold_attention_pass takes a float32 total shaped like the pass")
    if total_lse.shape != (rows, heads) or part_lse.shape != (rows, heads):
        raise ValueError("fold_attention_pass takes one log2-sum-exp per row and head")
    if total_lse.dtype != torch.float32 or part_lse.dtype != torch.float32:
        raise ValueError("fold_attention_pass takes float32 log2-sum-exps")
    if total_lse.stride() != part_lse.stride() or total_lse.stride(1) != 1:
        raise ValueError("fold_attention_pass takes row-major log2-sum-exp rows of one stride")
    if total.stride(2) != 1 or part.stride(2) != 1 or target.stride(2) != 1:
        raise ValueError("fold_attention_pass takes head-contiguous outputs")
    if not rows or not heads:
        return
    _fold_attention_pass_kernel[(rows, heads)](
        total,
        total_lse,
        part,
        part_lse,
        target,
        total.stride(0),
        total.stride(1),
        part.stride(0),
        part.stride(1),
        target.stride(0),
        target.stride(1),
        total_lse.stride(0),
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        FINAL=result is not None,
        num_warps=1,
    )


__all__ = ["fold_attention_pass", "qsa_sparse_paged_attention"]
