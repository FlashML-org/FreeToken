"""RMSNorm of weighted sums of the taps in feature rows ``[n, taps*hidden]``, several weightings per read of a row."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def mix_rmsnorm_tile(x, alpha_ptr, w_ptr, eps, t, h, t_ok, h_ok, HIDDEN: tl.constexpr):
    alpha = tl.load(alpha_ptr + t, mask=t_ok, other=0.0).to(tl.float32)
    mixed = tl.sum(x * alpha[:, None], axis=0)
    rstd = tl.rsqrt(tl.sum(mixed * mixed, axis=0) / HIDDEN + eps)
    return mixed * rstd * tl.load(w_ptr + h, mask=h_ok, other=0.0).to(tl.float32)


@triton.jit
def mix_rmsnorm_kernel(
    x_ptr, x_stride, alpha_ptr, w_ptr, out_ptr, num_rows, pick_ptr, pick_out_ptr, pick_out_stride, pick_rows_ptr, eps,
    TAPS: tl.constexpr, HIDDEN: tl.constexpr, MIXES: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    t = tl.arange(0, BLOCK_T)
    h = tl.arange(0, BLOCK_H)
    t_ok, h_ok = t < TAPS, h < HIDDEN
    mask = t_ok[:, None] & h_ok[None, :]
    if pid < num_rows:
        row = pid.to(tl.int64)
        x = tl.load(x_ptr + row * x_stride + t[:, None] * HIDDEN + h[None, :], mask=mask, other=0.0).to(tl.float32)
        for m in tl.static_range(MIXES):
            y = mix_rmsnorm_tile(x, alpha_ptr + m * TAPS, w_ptr + m * HIDDEN, eps, t, h, t_ok, h_ok, HIDDEN)
            tl.store(out_ptr + (m * num_rows + row) * HIDDEN + h, y.to(out_ptr.dtype.element_ty), mask=h_ok)
    else:
        b = pid - num_rows
        row = tl.load(pick_ptr + b).to(tl.int64)
        x = tl.load(x_ptr + row * x_stride + t[:, None] * HIDDEN + h[None, :], mask=mask, other=0.0).to(tl.float32)
        y = mix_rmsnorm_tile(x, alpha_ptr + MIXES * TAPS, w_ptr + MIXES * HIDDEN, eps, t, h, t_ok, h_ok, HIDDEN)
        dst = tl.load(pick_rows_ptr + b).to(tl.int64)
        tl.store(pick_out_ptr + dst * pick_out_stride + h, y.to(pick_out_ptr.dtype.element_ty), mask=h_ok)


def mix_rmsnorm(
    features: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float, mixes: int,
    pick: torch.Tensor | None = None, pick_out: torch.Tensor | None = None, pick_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[m] = rmsnorm(sum_t alpha[m, t] * features[:, t], weight[m])`` in fp32 for each of the first ``mixes`` rows of ``alpha [M, taps]``.

    Returns ``[mixes, n, hidden]`` in ``features.dtype``. With ``pick``, the same launch also writes mix ``mixes`` of the rows ``features[pick]`` into ``pick_out[pick_rows]``.
    """
    n, taps, hidden = features.shape[0], alpha.shape[1], weight.shape[1]
    assert features.stride(1) == 1 and features.shape[1] == taps * hidden
    assert alpha.is_contiguous() and weight.is_contiguous() and weight.shape[0] == alpha.shape[0]
    out = features.new_empty(mixes, n, hidden)
    picks = 0 if pick is None else pick.shape[0]
    if pick is not None:
        assert alpha.shape[0] > mixes and pick_out.stride(1) == 1 and pick_rows.shape[0] == picks
    if n + picks == 0:
        return out
    mix_rmsnorm_kernel[(n + picks,)](
        features, features.stride(0), alpha, weight, out, n,
        features if pick is None else pick, out if pick_out is None else pick_out, 0 if pick_out is None else pick_out.stride(0),
        features if pick_rows is None else pick_rows, eps,
        TAPS=taps, HIDDEN=hidden, MIXES=mixes, BLOCK_T=triton.next_power_of_2(taps), BLOCK_H=triton.next_power_of_2(hidden),
        num_warps=8,
    )
    return out
