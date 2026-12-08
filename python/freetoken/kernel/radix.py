from __future__ import annotations

from typing import TYPE_CHECKING

from .jit import host

if TYPE_CHECKING:
    import torch


def fast_compare_key(x: torch.Tensor, y: torch.Tensor) -> int:
    # compare 2 1-D int cpu tensors for equality
    return host().fast_compare_key(x, y)
