# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM (vllm/models/qwen4_exp/nvidia/ops/qsa.py)
"""QSA block scoring over the paged compressed-key slab."""

from __future__ import annotations

import functools
import math

import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.bf16_linear import pdl_enabled
from freetoken.kernel.triton.e4m3_compat import e4m3_native_cx, e4m3_u8_to_f32
from freetoken.utils.device import is_xpu


# The column axis is sized for the longest context, so most programs of a short context exit at once.
# Decode and spec verify rows: few programs, each pipelining its strided tiles. Prefill rows: more programs to balance rows of different lengths, 8 consecutive tiles each.
DECODE_MAX_ROWS = 64
DECODE_PROGRAMS_PER_SM = 2
PREFILL_PROGRAMS_PER_SM = 64
# Intel decode reads the slab cold, after the step's weight streams, and needs many more loads in flight.
DECODE_PROGRAMS_PER_SM_XPU = 8
DECODE_WARPS_XPU = 8
# A program scores up to this many rows of one request (spec verify) against each key tile it loads.
MAX_ROWS_PER_REQUEST = 16


@functools.cache
def sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@triton.jit
def _e4m3_operand(codes):
    """e4m3 codes as a dot operand: fp8 on sm_89+ (an e4m3 MMA on sm_89 / sm_120, Triton converts to f16 on sm_90 / sm_100), decoded to bf16 below; the products are exact either way, but the sm_89 e4m3 MMA truncates each 32-wide k step to 13 fraction bits of its largest term."""
    if e4m3_native_cx():
        return codes.to(tl.float8e4nv, bitcast=True)
    else:
        return e4m3_u8_to_f32(codes).to(tl.bfloat16)


@triton.jit
def _qsa_mqa_paged_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    min_scored,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
    ROWS: tl.constexpr,
    ROW_SLOTS: tl.constexpr,
    HEADS_P: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    FP8: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    # One program scores ROWS consecutive rows of one request, so each key tile is loaded once for all of them.
    row0 = tl.program_id(0) * ROWS
    slots = tl.arange(0, ROW_SLOTS)
    slot_valid = slots < ROWS
    rows = row0 + slots
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row0)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_positions = tl.load(query_positions_ptr + rows, mask=slot_valid, other=0)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    visible = tl.minimum(
        (query_positions + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    visible = tl.where(slot_valid, visible, 0)
    max_visible = tl.max(visible, axis=0)
    # Top-k is bounded by visible_blocks, so columns beyond it need no value; rows of at most min_scored blocks keep them all unscored.
    num_tiles = tl.minimum(tl.cdiv(max_visible, BLOCK_N), tl.cdiv(num_columns, BLOCK_N))
    num_tiles = tl.where(max_visible <= min_scored, 0, num_tiles)
    if tl.program_id(1) > 0 and tl.program_id(1) * TILES_PER_PROG >= num_tiles:
        return
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if tl.program_id(1) == 0:
        tl.store(visible_blocks_ptr + rows, visible, mask=slot_valid)
        if num_tiles == 0:
            return

    # Rows x padded heads form the N dimension of the dot, at least 16 wide for the tensor cores.
    n = tl.arange(0, ROW_SLOTS * HEADS_P)
    n_slot = n // HEADS_P
    n_head = n % HEADS_P
    n_valid = (n_slot < ROWS) & (n_head < NUM_HEADS)
    query = tl.load(
        q_ptr
        + (row0 + n_slot)[None, :] * stride_q_row
        + n_head[None, :] * stride_q_head
        + dims[:, None] * stride_q_dim,
        mask=n_valid[None, :] & (dims[:, None] < HEAD_DIM),
        other=0,
    )
    if FP8:
        query = _e4m3_operand(query)
    column_offsets = tl.arange(0, BLOCK_N)
    # Chunks of TILES_PER_PROG tiles go round-robin over the programs; one flat loop pipelines across them.
    chunks = tl.cdiv(num_tiles, TILES_PER_PROG)
    my_tiles = tl.cdiv(chunks - tl.program_id(1), tl.num_programs(1)) * TILES_PER_PROG
    if (chunks - 1 - tl.program_id(1)) % tl.num_programs(1) == 0:
        my_tiles -= chunks * TILES_PER_PROG - num_tiles
    for step in tl.range(0, my_tiles, num_stages=STAGES):
        tile = (tl.program_id(1) + step // TILES_PER_PROG * tl.num_programs(1)) * TILES_PER_PROG + step % TILES_PER_PROG
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr
            + safe_request * stride_table_req
            + logical_page * stride_table_page,
            mask=live,
            other=-1,
        )
        page_valid = live & (physical_page >= 0) & (physical_page < num_pages)
        # physical_page * block stride can overflow int32 for large caches.
        safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_physical_page[:, None] * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :] * stride_cache_dim,
            mask=page_valid[:, None] & (dims[None, :] < HEAD_DIM),
            other=0,
            eviction_policy="evict_first",
        )
        if FP8:
            keys = _e4m3_operand(keys)
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.where(n_valid[None, :], tl.maximum(scores, 0.0), 0.0)
        score = tl.sum(tl.reshape(scores, (BLOCK_N, ROW_SLOTS, HEADS_P)), axis=2) / score_divisor
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            tl.where(page_valid[:, None], score, -float("inf")),
            mask=slot_valid[None, :] & (columns[:, None] < visible[None, :]) & (columns[:, None] < num_columns),
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def qsa_mqa_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    score_scale: float | None = None,
    rows_per_request: int = 1,
    min_scored: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute QSA scores directly from a paged compressed-key cache.

    With ``rows_per_request`` > 1 the rows come in groups of that many consecutive rows of one request, and each group shares its key loads.
    A group whose rows all see at most ``min_scored`` blocks is not scored; ``visible_blocks`` is written for every row.
    """

    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError("QSA query must be [rows, heads, head_dim]")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, head_dim]")
    if k_cache.shape[3] != q.shape[2] or k_cache.dtype != q.dtype:
        raise ValueError("QSA query and cache dimensions must match")
    if token_to_req.shape != (q.shape[0],) or query_positions.shape != (q.shape[0],):
        raise ValueError("QSA request mapping and positions must match query rows")
    if sequence_lengths.shape != (page_table.shape[0],):
        raise ValueError("QSA sequence lengths must match page-table requests")
    if not 1 <= rows_per_request <= MAX_ROWS_PER_REQUEST or q.shape[0] % rows_per_request:
        raise ValueError("QSA rows must split into groups of rows_per_request")
    score_divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    columns = logits.shape[1]
    if not q.shape[0] or not columns:
        return logits, visible_blocks
    BLOCK_N = 64
    fp8 = k_cache.dtype == torch.uint8
    # Triton's fp8 dot takes K >= 32, its bf16 dot K >= 16
    BLOCK_D = max(32 if fp8 else 16, triton.next_power_of_2(q.shape[2]))
    heads_p = triton.next_power_of_2(q.shape[1])
    row_slots = max(triton.next_power_of_2(rows_per_request), triton.cdiv(16, heads_p))
    groups = q.shape[0] // rows_per_request
    xpu_decode = is_xpu() and q.shape[0] <= DECODE_MAX_ROWS
    if q.shape[0] <= DECODE_MAX_ROWS:
        tiles_per_program, programs_per_sm = 1, DECODE_PROGRAMS_PER_SM_XPU if xpu_decode else DECODE_PROGRAMS_PER_SM
    else:
        tiles_per_program, programs_per_sm = 8, PREFILL_PROGRAMS_PER_SM
    chunks = triton.cdiv(columns, BLOCK_N * tiles_per_program)
    programs = min(chunks, triton.cdiv(programs_per_sm * sm_count(q.device.index), groups))
    pdl = pdl_enabled()
    _qsa_mqa_paged_kernel[(groups, programs)](
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        visible_blocks,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        page_table.stride(0),
        page_table.stride(1),
        logits.stride(0),
        q.shape[0],
        columns,
        k_cache.shape[0],
        page_table.shape[0],
        float(score_divisor),
        min_scored,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        TILES_PER_PROG=tiles_per_program,
        STAGES=2,
        ROWS=rows_per_request,
        ROW_SLOTS=row_slots,
        HEADS_P=heads_p,
        COMPRESS_RATIO=compress_ratio,
        FP8=fp8,
        USE_PDL=pdl,
        # with more warps Hopper takes wgmma, whose fp8 accumulation is not exact
        num_warps=DECODE_WARPS_XPU if xpu_decode else 2,
        **({"launch_pdl": True} if pdl else {}),
    )
    return logits, visible_blocks


__all__ = ["MAX_ROWS_PER_REQUEST", "qsa_mqa_paged"]
