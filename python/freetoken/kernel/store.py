from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Callable

from . import jit
from .utils import KernelConfig

if TYPE_CHECKING:
    import torch

DEFAULT_INDEX_KERNEL_CONFIG = KernelConfig(num_threads=128, max_occupancy=1, use_pdl=False)


@functools.cache
def _store_fn(element_size: int) -> Callable[..., None]:
    config = DEFAULT_INDEX_KERNEL_CONFIG
    names = [f"store_kv_cache<{config.template_args},{element_size},std::int{bits}_t>" for bits in (32, 64)]
    i32, i64 = jit.load("store.cu", names)
    return jit.host().store_bind(i32, i64, element_size, config.num_threads, config.use_pdl)


def store_cache(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> None:
    num_tokens = k_cache.shape[0]
    k_cache = k_cache.view(num_tokens, -1)
    v_cache = v_cache.view(num_tokens, -1)
    element_size = k_cache.shape[1] * k_cache.element_size()
    _store_fn(element_size)(k_cache, v_cache, indices, k, v)
