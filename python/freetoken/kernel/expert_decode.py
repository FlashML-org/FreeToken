from __future__ import annotations

from functools import lru_cache

import torch

from .fast_index_copy import _skip_fast_index_copy_enabled
from . import jit

# columns of one bank's descriptor row, in the order expert_decode_copy.cuh reads them
DESC_COLS = ("dst", "src", "src_stride", "dst_row", "items", "offsets", "lut", "kind")
KIND_CODED, KIND_RAW = 0, 1


def desc_row(*, dst, src, src_stride, dst_row, items, kind, offsets=0, lut=0) -> list[int]:
    """One bank's descriptor row in ``DESC_COLS`` order; raw banks leave ``offsets`` and ``lut`` 0."""
    v = dict(dst=dst, src=src, src_stride=src_stride, dst_row=dst_row, items=items, offsets=offsets, lut=lut, kind=kind)
    return [int(v[c]) for c in DESC_COLS]


@lru_cache(maxsize=None)
def _module(load_batch: int, device: int):
    if torch.version.hip is not None:
        raise RuntimeError("expert_decode_copy requires CUDA")
    if type(load_batch) is not int or load_batch <= 0:
        raise ValueError("load_batch must be a positive integer")
    with torch.cuda.device(device):
        kernels = jit.load(
            "expert_decode_copy.cuh",
            [f"expert_codec::decode_copy_kernel<{idx}, {load_batch}>" for idx in ("int32_t", "int64_t")],
        )
        return jit.host().expert_decode_bind(*kernels, device)


def expert_decode_copy_jit(
    desc: torch.Tensor,
    dst_indices: torch.Tensor,
    src_indices: torch.Tensor,
    num_indices: torch.Tensor | None = None,
    *,
    max_blocks: int = 0,
    load_batch: int = 8,
) -> None:
    """Copy rows ``src_indices[i] -> dst_indices[i]`` for ``i < num_indices`` of every bank in
    ``desc``, decoding exp-huffman coded banks on the way.

    ``desc`` is an int64 ``[num_banks, 8]`` CPU tensor (columns ``DESC_COLS``) built once per
    layer by the offload cache; it is read on the host at launch, so a captured graph keeps the
    pointers it was captured with. ``max_blocks`` caps the grid (one warp per block); 0 uses
    every block the GPU can keep resident."""
    if _skip_fast_index_copy_enabled():
        return
    _module(load_batch, dst_indices.get_device())(desc, dst_indices, src_indices, num_indices, int(max_blocks))
