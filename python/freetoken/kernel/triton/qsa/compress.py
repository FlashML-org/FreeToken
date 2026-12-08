# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM (vllm/models/qwen4_exp/nvidia/ops/qsa.py and ops/qsa_pre_indexer.py)
"""Fixed-width row stores into the QSA pending ring and the DSA indexer tails."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _store_qsa_rows_kernel(
    cache_ptr,
    slots_ptr,
    rows_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_rows_row,
    num_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_blocks * PAGE_SIZE)
    block = tl.maximum(slot, 0) // PAGE_SIZE
    token = tl.maximum(slot, 0) % PAGE_SIZE
    values = tl.load(
        rows_ptr + row * stride_rows_row + dims,
        mask=valid & (dims < WIDTH),
        other=0,
    )
    tl.store(
        cache_ptr
        + block.to(tl.int64) * stride_cache_block
        + token * stride_cache_token
        + dims,
        values,
        mask=valid & (dims < WIDTH),
    )


def qsa_store_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Scatter rows into a ``[blocks, block_size, width]`` cache at ``block * block_size +
    offset``; negative slots are dropped. The cache may be a strided per-layer view."""

    if cache.ndim != 3 or rows.ndim != 2 or rows.shape[1] != cache.shape[2]:
        raise ValueError("QSA row store needs a [blocks, block_size, width] cache")
    if cache.stride(2) != 1 or rows.stride(1) != 1:
        raise ValueError("QSA row store needs unit-stride rows")
    if rows.shape[0] != slot_mapping.numel():
        raise ValueError("QSA row store slots and rows disagree")
    if not rows.shape[0]:
        return
    _store_qsa_rows_kernel[(rows.shape[0],)](
        cache,
        slot_mapping,
        rows,
        cache.stride(0),
        cache.stride(1),
        rows.stride(0),
        rows.shape[0],
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        WIDTH=cache.shape[2],
        BLOCK_D=triton.next_power_of_2(cache.shape[2]),
        num_warps=4,
    )


__all__ = ["qsa_store_rows"]
