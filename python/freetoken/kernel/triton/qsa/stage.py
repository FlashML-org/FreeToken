"""Prefill staging plan for a host-placed QSA pool: which pages a chunk's selection reads, compacted to window slots."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _qsa_mark_pages_kernel(
    indices_ptr,
    token_to_req_ptr,
    marks_ptr,
    stride_indices_row,
    stride_marks_req,
    num_requests,
    num_pages,
    WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    request = tl.load(token_to_req_ptr + row)
    inside = columns < WIDTH
    token = tl.load(indices_ptr + row * stride_indices_row + columns, mask=inside, other=-1)
    previous = tl.load(indices_ptr + row * stride_indices_row + columns - 1, mask=inside & (columns > 0), other=-1)
    page = tl.maximum(token, 0) // PAGE_SIZE
    # The selection is ascending, so a page's tokens are adjacent and only the first of a run stores;
    # an unordered row still marks every page, each run's first token being a leader.
    leader = (token >= 0) & ((previous < 0) | (tl.maximum(previous, 0) // PAGE_SIZE != page))
    live = leader & (request >= 0) & (request < num_requests) & (page < num_pages)
    tl.store(marks_ptr + request.to(tl.int64) * stride_marks_req + page, tl.full((BLOCK,), 1, tl.int32), mask=live)


def qsa_mark_pages(indices: torch.Tensor, token_to_req: torch.Tensor, marks: torch.Tensor, page_size: int) -> None:
    """Set ``marks[req, token // page_size] = 1`` for every selected token (-1 is padding); the caller zeroes ``marks``."""
    assert indices.ndim == 2 and indices.dtype == torch.int32 and indices.stride(1) == 1
    assert token_to_req.shape == (indices.shape[0],) and token_to_req.dtype == torch.int32
    assert marks.ndim == 2 and marks.dtype == torch.int32 and marks.stride(1) == 1
    rows, width = indices.shape
    if not rows or not width:
        return
    block = min(triton.next_power_of_2(width), 512)
    _qsa_mark_pages_kernel[(rows, triton.cdiv(width, block))](
        indices,
        token_to_req,
        marks,
        indices.stride(0),
        marks.stride(0),
        marks.shape[0],
        marks.shape[1],
        WIDTH=width,
        PAGE_SIZE=page_size,
        BLOCK=block,
        num_warps=4,
    )


def plan_stage(marks: torch.Tensor, block_table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compact the marked pages, request by request in logical order (one host sync, for the count).

    Returns ``rank`` ([bs, pages] int32, each marked page's window-order slot, -1 elsewhere), ``pages``
    ([bs * pages] int32, the physical page at each slot, -1 past the count) and the count ``U``.
    """
    assert marks.shape == block_table.shape and marks.dtype == block_table.dtype == torch.int32
    flat = marks.reshape(-1)
    total = flat.numel()
    inclusive = torch.cumsum(flat, 0, dtype=torch.int32)
    marked = flat != 0
    rank = torch.where(marked, inclusive - 1, -1)
    # unmarked entries scatter into a sink element past the end, so the shape never depends on the data
    pages = torch.full((total + 1,), -1, dtype=torch.int32, device=marks.device)
    pages.scatter_(0, torch.where(marked, rank, total).long(), block_table.reshape(-1))
    # synced last, so the launches above queue behind the marking instead of after the round trip
    count = int(inclusive[-1]) if total else 0
    return rank.view(marks.shape), pages[:total], count


def staging_moves_less(rows: int, select_width: int, cached_tokens: int) -> bool:
    """Whether staging a prefill's cached pages moves fewer bytes over PCIe than reading them in
    place: staging moves every cached token at most once, reading in place moves each row's selection."""
    return rows * select_width > cached_tokens


__all__ = ["plan_stage", "qsa_mark_pages", "staging_moves_less"]
