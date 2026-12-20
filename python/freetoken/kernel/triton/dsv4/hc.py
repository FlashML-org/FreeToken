"""Fused manifold-constrained Hyper-Connections (mHC) stream mixing for DeepSeek-V4.

The residual stream is ``hc_mult`` parallel copies. Per block, ``hc_pre`` collapses
them to one stream (``y[d] = sum_h pre[h]*x[h,d]``) and ``hc_post`` re-expands the
sublayer output back to ``hc_mult`` streams (``y[h,d] = post[h]*a[d] +
sum_h' comb[h,h']*res[h',d]``). In eager torch these are broadcast (``[hc,hc,dim]``)
+ reduce chains that dominate the decode "tail"; here each is a single launch with
the tiny ``hc x hc`` mix in registers.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_TL = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}


@triton.jit
def _hc_pre_combine_kernel(
    x_ptr, pre_ptr, y_ptr, M, D,
    stride_xm, stride_xh, stride_pm, stride_ym,
    HC: tl.constexpr, BLOCK: tl.constexpr, OUT: tl.constexpr,
):
    m = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < D
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for h in tl.static_range(HC):
        xh = tl.load(x_ptr + m * stride_xm + h * stride_xh + offs, mask=mask, other=0.0).to(tl.float32)
        p = tl.load(pre_ptr + m * stride_pm + h).to(tl.float32)
        acc += p * xh
    tl.store(y_ptr + m * stride_ym + offs, acc.to(OUT), mask=mask)


@triton.jit
def _hc_post_combine_kernel(
    a_ptr, res_ptr, post_ptr, comb_ptr, y_ptr, M, D,
    stride_am, stride_rm, stride_rh, stride_pm, stride_cm, stride_ym, stride_yh,
    HC: tl.constexpr, BLOCK: tl.constexpr, OUT: tl.constexpr,
):
    m = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < D
    a = tl.load(a_ptr + m * stride_am + offs, mask=mask, other=0.0).to(tl.float32)
    # y[q,d] = post[q]*a[d] + sum_p comb[p,q]*res[p,d]  (reduction over comb's first axis)
    for q in tl.static_range(HC):
        acc = tl.load(post_ptr + m * stride_pm + q).to(tl.float32) * a
        for p in tl.static_range(HC):
            c = tl.load(comb_ptr + m * stride_cm + p * HC + q).to(tl.float32)
            r = tl.load(res_ptr + m * stride_rm + p * stride_rh + offs, mask=mask, other=0.0).to(tl.float32)
            acc += c * r
        tl.store(y_ptr + m * stride_ym + q * stride_yh + offs, acc.to(OUT), mask=mask)


def hc_pre_combine(x: torch.Tensor, pre: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """``y[m,d] = sum_h pre[m,h] * x[m,h,d]``. ``x``: [M,HC,D] (fp32), ``pre``: [M,HC]."""
    M, HC, D = x.shape
    x = x.contiguous()
    pre = pre.contiguous()
    y = torch.empty((M, D), dtype=out_dtype, device=x.device)
    BLOCK = 1024
    grid = (M, triton.cdiv(D, BLOCK))
    _hc_pre_combine_kernel[grid](
        x, pre, y, M, D, x.stride(0), x.stride(1), pre.stride(0), y.stride(0),
        HC=HC, BLOCK=BLOCK, OUT=_TL[out_dtype], num_warps=4,
    )
    return y


def hc_post_combine(a: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    """``y[m,h,d] = post[m,h]*a[m,d] + sum_h' comb[m,h,h']*residual[m,h',d]``.

    ``a``: [M,D], ``residual``: [M,HC,D], ``post``: [M,HC], ``comb``: [M,HC,HC]."""
    M, HC, D = residual.shape
    out_dtype = a.dtype
    a = a.contiguous()
    residual = residual.contiguous()
    post = post.contiguous()
    comb = comb.contiguous()
    y = torch.empty((M, HC, D), dtype=out_dtype, device=a.device)
    BLOCK = 1024
    grid = (M, triton.cdiv(D, BLOCK))
    _hc_post_combine_kernel[grid](
        a, residual, post, comb, y, M, D,
        a.stride(0), residual.stride(0), residual.stride(1), post.stride(0), comb.stride(0),
        y.stride(0), y.stride(1),
        HC=HC, BLOCK=BLOCK, OUT=_TL[out_dtype], num_warps=4,
    )
    return y


@triton.jit
def _hc_mix_partial_kernel(
    x_ptr, w_ptr, part_ptr, sq_ptr, N, K, stride_xm, S,
    BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    s = tl.program_id(0)
    m = tl.program_id(1)
    ks = s * BLOCK_K + tl.arange(0, BLOCK_K)
    ns = tl.arange(0, BLOCK_N)
    kmask = ks < K
    x = tl.load(x_ptr + m * stride_xm + ks, mask=kmask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + ns[:, None] * K + ks[None, :], mask=(ns[:, None] < N) & kmask[None, :], other=0.0)
    tl.store(part_ptr + (m * S + s) * BLOCK_N + ns, tl.sum(w * x[None, :], axis=1))
    tl.store(sq_ptr + m * S + s, tl.sum(x * x, axis=0))


@triton.jit
def _hc_mix_reduce_kernel(
    part_ptr, sq_ptr, out_ptr, N, K, S, eps,
    BLOCK_S: tl.constexpr, BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0)
    ss = tl.arange(0, BLOCK_S)
    ns = tl.arange(0, BLOCK_N)
    smask = ss < S
    part = tl.load(part_ptr + (m * S + ss[:, None]) * BLOCK_N + ns[None, :], mask=smask[:, None], other=0.0)
    sq = tl.sum(tl.load(sq_ptr + m * S + ss, mask=smask, other=0.0), axis=0)
    rsqrt = 1.0 / tl.sqrt(sq / K + eps)
    tl.store(out_ptr + m * N + ns, tl.sum(part, axis=0) * rsqrt, mask=ns < N)


def hc_mix(x: torch.Tensor, fn: torch.Tensor, eps: float) -> torch.Tensor:
    """``(x @ fn.T) * rsqrt(mean(x**2, -1) + eps)`` in fp32 for the few-row (decode) case.

    ``x``: [M,K], ``fn``: [N,K] fp32. The BLAS fp32 GEMM for this shape (N=24, K=16384, few rows) is a skinny-N
    kernel that runs ~0.2-0.9 ms on gfx1201 for 1.5 MB of weights; a split-K GEMV reads it at bandwidth. The
    partials are summed in a fixed order, so the result is deterministic."""
    M, K = x.shape
    N = fn.shape[0]
    if x.stride(1) != 1:
        x = x.contiguous()
    fn = fn.contiguous()
    BLOCK_K = 512
    BLOCK_N = max(16, triton.next_power_of_2(N))
    S = triton.cdiv(K, BLOCK_K)
    part = torch.empty((M, S, BLOCK_N), dtype=torch.float32, device=x.device)
    sq = torch.empty((M, S), dtype=torch.float32, device=x.device)
    out = torch.empty((M, N), dtype=torch.float32, device=x.device)
    _hc_mix_partial_kernel[(S, M)](x, fn, part, sq, N, K, x.stride(0), S, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N, num_warps=4)
    _hc_mix_reduce_kernel[(M,)](part, sq, out, N, K, S, eps, BLOCK_S=triton.next_power_of_2(S), BLOCK_N=BLOCK_N,
                                num_warps=4)
    return out


HC_MIX_MAX_ROWS = 64 if torch.version.hip else 32  # above this the BLAS GEMM wins (hipBLAS only later than cuBLAS); hc_mix's partials grow with M


__all__ = ["hc_pre_combine", "hc_post_combine", "hc_mix", "HC_MIX_MAX_ROWS"]
