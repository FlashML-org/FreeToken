from __future__ import annotations

import functools
from typing import Callable, Tuple

import torch

from freetoken.utils.device import is_xpu

from . import jit
from .utils import KernelConfig

DEFAULT_INDEX_KERNEL_CONFIG = KernelConfig(num_threads=128, max_occupancy=1, use_pdl=False)


@functools.cache
def _index_fn(element_size: int) -> Callable[..., None]:
    config = DEFAULT_INDEX_KERNEL_CONFIG
    num_splits = num_splits_for(element_size)
    args = f"{config.template_args},{element_size},{num_splits}"
    names = [f"{kernel}<{args},std::int{bits}_t>" for kernel in ("index_kernel", "masked_index_kernel") for bits in (32, 64)]
    handles = jit.load("index.cu", names)
    return jit.host().index_bind(*handles, element_size, num_splits, config.num_threads, config.use_pdl)


def num_splits_for(element_size: int) -> int:
    """Split factor for a row of ``element_size`` bytes."""
    if element_size % 2048 == 0:
        return 4
    if element_size % 1024 == 0:
        return 2
    return 1


def indexing(
    weights: torch.Tensor,
    indices: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    vocab_range: Tuple[int, int] | None = None,  # (start, length)
) -> torch.Tensor:
    if output is None:
        output = weights.new_empty(indices.shape[0], weights.shape[1], device=indices.device)

    if is_xpu():
        return torch.index_select(weights, 0, indices, out=output)
    element_size = weights.shape[1] * weights.element_size()
    _index_fn(element_size)(weights, indices, output, vocab_range)
    return output
