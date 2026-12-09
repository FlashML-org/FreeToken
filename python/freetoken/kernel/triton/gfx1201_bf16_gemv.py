"""Single-token BF16 projections measured on Radeon AI PRO R9700."""

import torch
import triton
import triton.language as tl


# (out_features, in_features) -> (rows per program, warps per program).
# K is a power of two and each selected row tile divides out_features.
_TILES = {
    (256, 2048): (4, 4),
    (256, 8192): (16, 8),
    (272, 8192): (16, 8),
    (640, 2048): (2, 2),
    (1024, 2048): (4, 2),
    (2048, 512): (4, 2),
    (2048, 2048): (4, 2),
    (2048, 4096): (4, 4),
    (8192, 256): (4, 2),
    (8192, 2048): (4, 4),
    (9216, 2048): (4, 4),
    (12352, 2048): (4, 4),
}


@triton.jit
def _gemv(weight_ptr, x_ptr, output_ptr, K: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, K)
    x = tl.load(x_ptr + columns).to(tl.float32)
    weight = tl.load(weight_ptr + rows[:, None] * K + columns[None, :]).to(tl.float32)
    value = tl.sum(weight * x[None, :], axis=1)
    tl.store(output_ptr + rows, value)


def try_gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    tile = _TILES.get(tuple(weight.shape))
    if (
        tile is None
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.device != weight.device
        or x.ndim == 0
        or x.shape[-1] != weight.shape[1]
        or x.numel() != weight.shape[1]
        or not (x.is_contiguous() and weight.is_contiguous())
        or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
    ):
        return None
    n, k = weight.shape
    rows, warps = tile
    output = x.new_empty((*x.shape[:-1], n))
    _gemv[(n // rows,)](weight, x, output, k, rows, num_warps=warps)
    return output
