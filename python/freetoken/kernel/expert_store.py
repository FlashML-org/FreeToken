"""Read expert rows from FTW shards into pinned memory.

Each request specifies the file, offset, length and destination. Page-aligned
rows go straight into the destination. Short rows use a bounce buffer.
``flush`` waits for every staged read and can signal a captured CUDA stream
through the same ``signal`` the PLE store uses.
"""

from __future__ import annotations

import os

import torch

from freetoken.checkpoint.ftw import ExpertExtents
from freetoken.kernel import _row_store

ExpertStore = _row_store.ExpertStore

_IO_URING_ENV = "FREETOKEN_DISK_IO_URING"


def open_expert_store(extents: ExpertExtents, *, chunk_bytes: int = 4 << 20) -> ExpertStore:
    """An ``ExpertStore`` over the checkpoint's shard files; io_uring unless ``FREETOKEN_DISK_IO_URING=0``."""
    return ExpertStore(
        paths=list(extents.paths),
        use_io_uring=os.getenv(_IO_URING_ENV, "1") != "0",
        chunk_bytes=chunk_bytes,
    )


def stage_rows(store: ExpertStore, extents: ExpertExtents, items) -> int:
    """Stage ``(role, layer, expert, dst_addr)`` items; returns how many requests were queued.

    Builds the int64 ``[n, 5]`` request table once and hands its address to the store, so the
    per-row work stays in C++. Destinations for direct roles must be page-aligned."""
    items = list(items)
    if not items:
        return 0
    reqs = torch.tensor([extents.request(role, layer, expert, dst) for role, layer, expert, dst in items], dtype=torch.int64)
    store.stage(reqs.data_ptr(), len(items))
    return len(items)


__all__ = ["ExpertStore", "open_expert_store", "stage_rows"]
