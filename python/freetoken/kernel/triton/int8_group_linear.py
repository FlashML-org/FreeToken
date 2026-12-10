"""INT8 W8A16 dense linear with one bf16 scale per 32 input elements (ModelOpt ``INT8_PB_WO``).

``weight [N, K]`` int8, ``weight_scale [N, K//32]`` bf16, dequant ``w * scale``. Three paths by the number of rows M:
the rows kernel (M <= 2, CUDA-core FMA over a weight tile held in registers), a tensor-core GEMM template, and from M = 4096 cuBLAS on a dequantized copy (weights up to 2^26 elements).
On gfx12 a split-K FMA GEMV takes 2 to 4 rows, and one row at K = 512, where the rows kernel is slower there.
Every path rounds ``w * scale`` to x's dtype before the product.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from freetoken.utils.arch import get_rocm_gfx_arch, is_sm90_supported

GROUP = 32


def int8_group_dequant(weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """``w[n, k] * scale[n, k // 32]`` computed in ``dtype``, in one pass over the int8 weight."""
    assert weight.shape[-1] % GROUP == 0 and scale.shape[-1] == weight.shape[-1] // GROUP
    w = weight.view(*weight.shape[:-1], -1, GROUP)
    return (w * scale.to(dtype).unsqueeze(-1)).view(weight.shape)


# the rows kernel holds a whole BLOCK_N x K weight tile in registers and rereads x for every row, so it wins only at M <= 2 and M * K <= 8192
_ROWS_MAX_M = 2
_ROWS_MAX_MK = 8192
_ROWS_TILE_BYTES = 4096
_ROWS_WARPS = 8
# from here cuBLAS on a dequantized copy beats the template, whose scaled weight tile goes through shared memory; the cap bounds that copy
_DEQUANT_MIN_M = 4096
_DEQUANT_MAX_NK = 1 << 26
# the gfx12 FMA GEMV: tuned on gfx1201 up to 4 rows; its K loads are unmasked, so K must be a multiple of its BLOCK_K (256 or 1024)
_FMA_MAX_M = 4


@functools.cache
def _pdl_supported() -> bool:
    return is_sm90_supported()


@triton.jit
def _int8_gemv_rows_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, N, stride_xm, stride_wn, stride_sn, stride_ym,
    M: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr, launch_pdl: tl.constexpr,
):
    """One CTA owns BLOCK_N output rows over the whole K: the weight tile is loaded before the wait on the previous kernel."""
    K_PAD: tl.constexpr = triton.next_power_of_2(K)
    G: tl.constexpr = K_PAD // 32
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_k = tl.arange(0, K_PAD)
    k_mask = offs_k < K
    offs_g = tl.arange(0, G)
    rows = offs_n.to(tl.int64)[:, None]
    w = tl.load(w_ptr + rows * stride_wn + offs_k[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0)
    scale = tl.load(s_ptr + rows * stride_sn + offs_g[None, :], mask=n_mask[:, None] & (offs_g * 32 < K)[None, :], other=0.0)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    ws = tl.reshape(w.to(tl.float32), (BLOCK_N, G, 32)) * scale.to(tl.float32)[:, :, None]
    wf = tl.reshape(ws.to(y_ptr.dtype.element_ty).to(tl.float32), (BLOCK_N, K_PAD))
    for m in tl.static_range(M):
        x = tl.load(x_ptr + m * stride_xm + offs_k, mask=k_mask, other=0.0).to(tl.float32)
        y = tl.sum(wf * x[None, :], axis=1)
        tl.store(y_ptr + m * stride_ym + offs_n, y.to(y_ptr.dtype.element_ty), mask=n_mask)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def _rows_block_n(N: int, K: int) -> int:
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    bn = max(1, _ROWS_TILE_BYTES // triton.next_power_of_2(K))
    while bn > 1 and triton.cdiv(N, bn) < 2 * sms:
        bn //= 2
    return bn


def _gemv_rows(a: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    M, K = a.shape
    N = weight.shape[0]
    bn = _rows_block_n(N, K)
    out = torch.empty((M, N), dtype=out_dtype, device=a.device)
    _int8_gemv_rows_kernel[(triton.cdiv(N, bn),)](
        a, weight, scale, out, N, a.stride(0), weight.stride(0), scale.stride(0), out.stride(0),
        M=M, K=K, BLOCK_N=bn, launch_pdl=_pdl_supported(), num_warps=_ROWS_WARPS,
    )
    return out


@triton.jit
def _int8_gemv_fma_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, part_ptr, cnt_ptr, N, stride_xm, stride_wn, stride_sn, stride_ym,
    M: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, ITERS: tl.constexpr, SPLIT: tl.constexpr,
):
    """BN output rows over the k-th of SPLIT slices of K for each of the M <= 4 rows of x; with SPLIT > 1 the last program of a column tile sums the fp32 partials."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    rows = offs_n.to(tl.int64)[:, None]
    offs_k = tl.arange(0, BK)
    offs_g = tl.arange(0, BK // 32)
    # one accumulator per row: a [M, BN] accumulator costs a layout conversion per row on gfx1201
    acc0 = tl.zeros((BN,), dtype=tl.float32)
    acc1 = tl.zeros((BN,), dtype=tl.float32)
    acc2 = tl.zeros((BN,), dtype=tl.float32)
    acc3 = tl.zeros((BN,), dtype=tl.float32)
    for it in range(ITERS):
        k0 = (pid_k * ITERS + it) * BK
        w = tl.load(w_ptr + rows * stride_wn + k0 + offs_k[None, :], mask=n_mask[:, None], other=0)
        sc = tl.load(s_ptr + rows * stride_sn + k0 // 32 + offs_g[None, :], mask=n_mask[:, None], other=0.0)
        ws = tl.reshape(tl.reshape(w.to(tl.float32), (BN, BK // 32, 32)) * sc.to(tl.float32)[:, :, None], (BN, BK))
        wf = ws.to(y_ptr.dtype.element_ty).to(tl.float32)
        acc0 += tl.sum(wf * tl.load(x_ptr + k0 + offs_k).to(tl.float32)[None, :], axis=1)
        if M > 1:
            acc1 += tl.sum(wf * tl.load(x_ptr + stride_xm + k0 + offs_k).to(tl.float32)[None, :], axis=1)
        if M > 2:
            acc2 += tl.sum(wf * tl.load(x_ptr + 2 * stride_xm + k0 + offs_k).to(tl.float32)[None, :], axis=1)
        if M > 3:
            acc3 += tl.sum(wf * tl.load(x_ptr + 3 * stride_xm + k0 + offs_k).to(tl.float32)[None, :], axis=1)
    if SPLIT == 1:
        tl.store(y_ptr + offs_n, acc0.to(y_ptr.dtype.element_ty), mask=n_mask)
        if M > 1:
            tl.store(y_ptr + stride_ym + offs_n, acc1.to(y_ptr.dtype.element_ty), mask=n_mask)
        if M > 2:
            tl.store(y_ptr + 2 * stride_ym + offs_n, acc2.to(y_ptr.dtype.element_ty), mask=n_mask)
        if M > 3:
            tl.store(y_ptr + 3 * stride_ym + offs_n, acc3.to(y_ptr.dtype.element_ty), mask=n_mask)
    else:
        part = part_ptr + pid_k * M * N + offs_n
        tl.store(part, acc0, mask=n_mask)
        if M > 1:
            tl.store(part + N, acc1, mask=n_mask)
        if M > 2:
            tl.store(part + 2 * N, acc2, mask=n_mask)
        if M > 3:
            tl.store(part + 3 * N, acc3, mask=n_mask)
        tl.debug_barrier()
        if tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel") == SPLIT - 1:
            for m in tl.static_range(M):
                total = tl.zeros((BN,), dtype=tl.float32)
                for k in tl.static_range(SPLIT):
                    total += tl.load(part_ptr + (k * M + m) * N + offs_n, mask=n_mask, other=0.0, cache_modifier=".cg")
                tl.store(y_ptr + m * stride_ym + offs_n, total.to(y_ptr.dtype.element_ty), mask=n_mask)
            tl.store(cnt_ptr + pid_n, 0)


@functools.cache
def _fma_enabled() -> bool:
    return (get_rocm_gfx_arch() or "").startswith("gfx12")


def _fma_config(N: int, K: int) -> tuple[int, int, int, int]:
    """(BN, BK, SPLIT, num_warps), tuned with cold weights on gfx1201 (other warp counts hit 2-3x slower layouts); a long K is split until there are 256 programs."""
    if K <= 512:
        return 16, min(K, 256), 1, 2 if K <= 256 else 8
    bn, bk, split = 4, 1024, 1
    while triton.cdiv(N, bn) * split < 256 and (K // bk) % (2 * split) == 0:
        split *= 2
    return bn, bk, split, 2


def _gemv_fma(a: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    M, K = a.shape
    N = weight.shape[0]
    bn, bk, split, warps = _fma_config(N, K)
    iters = K // (bk * split)
    assert iters * bk * split == K, (K, bk, split)
    out = torch.empty((M, N), dtype=out_dtype, device=a.device)
    part = torch.empty((split, M, N), dtype=torch.float32, device=a.device) if split > 1 else out
    counters = out
    if split > 1:
        counters = _split_k_counters(a.device)
        assert triton.cdiv(N, bn) <= counters.numel()
    _int8_gemv_fma_kernel[(triton.cdiv(N, bn), split)](
        a, weight, scale, out, part, counters, N, a.stride(0), weight.stride(0), scale.stride(0), out.stride(0),
        M=M, K=K, BN=bn, BK=bk, ITERS=iters, SPLIT=split, num_warps=warps,
    )
    return out


@triton.jit
def _int8_gemm_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, part_ptr, cnt_ptr, M, N, stride_xm, stride_wn, stride_sn, stride_ym,
    K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    SPLIT_K: tl.constexpr, launch_pdl: tl.constexpr,
):
    """One (BLOCK_M, BLOCK_N) output tile over the k-th of SPLIT_K slices of K; tiles are visited GROUP_M rows at a time so the weight tile stays in L2.

    With SPLIT_K > 1 (one M tile only) every CTA writes its fp32 partial, and the last CTA of a column tile to arrive sums them in slice order and resets its counter.
    """
    KB32: tl.constexpr = BLOCK_K // 32
    KB_PER: tl.constexpr = tl.cdiv(tl.cdiv(K, BLOCK_K), SPLIT_K)
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group = GROUP_M * num_n
    first_m = (pid // group) * GROUP_M
    rows = tl.minimum(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group) % rows
    pid_n = (pid % group) // rows
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    x_rows = offs_m.to(tl.int64)[:, None]
    w_rows = offs_n.to(tl.int64)[:, None]
    m_mask = offs_m < M
    n_mask = offs_n < N
    offs_kk = tl.arange(0, BLOCK_K)
    offs_g = tl.arange(0, KB32)
    k_begin = pid_k * KB_PER * BLOCK_K
    k_end = tl.minimum(k_begin + KB_PER * BLOCK_K, K)
    w = tl.load(w_ptr + w_rows * stride_wn + (k_begin + offs_kk)[None, :], mask=n_mask[:, None] & (k_begin + offs_kk < K)[None, :], other=0)
    sc = tl.load(s_ptr + w_rows * stride_sn + (k_begin // 32 + offs_g)[None, :], mask=n_mask[:, None] & (k_begin + offs_g * 32 < K)[None, :], other=0.0)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_begin, k_end, BLOCK_K):
        x = tl.load(x_ptr + x_rows * stride_xm + (k0 + offs_kk)[None, :], mask=m_mask[:, None] & (k0 + offs_kk < K)[None, :], other=0.0)
        if x.dtype == tl.bfloat16:
            # q * s rounded once either way; the bf16 product skips the fp32 round trip
            ws = tl.reshape(tl.reshape(w.to(tl.bfloat16), (BLOCK_N, KB32, 32)) * sc[:, :, None], (BLOCK_N, BLOCK_K))
        else:
            ws = tl.reshape(tl.reshape(w.to(tl.float32), (BLOCK_N, KB32, 32)) * sc.to(tl.float32)[:, :, None], (BLOCK_N, BLOCK_K)).to(x.dtype)
        acc = tl.dot(x, tl.trans(ws), acc)
        nk = k0 + BLOCK_K
        more = nk < k_end
        w = tl.load(w_ptr + w_rows * stride_wn + (nk + offs_kk)[None, :], mask=n_mask[:, None] & ((nk + offs_kk < K) & more)[None, :], other=0)
        sc = tl.load(s_ptr + w_rows * stride_sn + (nk // 32 + offs_g)[None, :], mask=n_mask[:, None] & ((nk + offs_g * 32 < K) & more)[None, :], other=0.0)
    out_mask = m_mask[:, None] & n_mask[None, :]
    y_ptrs = y_ptr + x_rows * stride_ym + offs_n[None, :]
    if SPLIT_K == 1:
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=out_mask)
    else:
        tile = offs_m[:, None] * N + offs_n[None, :]
        tl.store(part_ptr + pid_k * BLOCK_M * N + tile, acc, mask=out_mask)
        tl.debug_barrier()
        if tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel") == SPLIT_K - 1:
            total = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k in tl.static_range(SPLIT_K):
                total += tl.load(part_ptr + k * BLOCK_M * N + tile, mask=out_mask, other=0.0, cache_modifier=".cg")
            tl.store(y_ptrs, total.to(y_ptr.dtype.element_ty), mask=out_mask)
            tl.store(cnt_ptr + pid_n, 0)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


# split-K arrival counters, one buffer per stream: launches on one stream run in order and each leaves them at zero, two streams can overlap
_COUNTERS: dict[tuple[int, int], torch.Tensor] = {}
# made inside a graph capture: their zero fill runs only on replay, so each use zeroes them until an eager call
_ZERO_ON_USE: set[tuple[int, int]] = set()


def _split_k_counters(device: torch.device) -> torch.Tensor:
    key = (device.index, torch.cuda.current_stream(device).cuda_stream)
    counters = _COUNTERS.get(key)
    capturing = torch.cuda.is_current_stream_capturing()
    if counters is None:
        # K is split only while the column tiles are fewer than 1.5x the SMs (see _gemm_config) or 256 (see _fma_config)
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        counters = _COUNTERS[key] = torch.zeros(max(2 * sms, 256), dtype=torch.int32, device=device)
        if capturing:
            _ZERO_ON_USE.add(key)
    elif key in _ZERO_ON_USE:
        counters.zero_()
        if not capturing:
            _ZERO_ON_USE.discard(key)
    return counters


def _gemm(a: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype, cfg) -> torch.Tensor:
    """``cfg`` = (BLOCK_M, BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages)."""
    M, K = a.shape
    N = weight.shape[0]
    bm, bn, bk, split, warps, stages = cfg
    out = torch.empty((M, N), dtype=out_dtype, device=a.device)
    part = torch.empty((split, bm, N), dtype=torch.float32, device=a.device) if split > 1 else out
    counters = out
    if split > 1:
        counters = _split_k_counters(a.device)
        assert triton.cdiv(N, bn) <= counters.numel()
    _int8_gemm_kernel[(triton.cdiv(M, bm) * triton.cdiv(N, bn), split)](
        a, weight, scale, out, part, counters, M, N, a.stride(0), weight.stride(0), scale.stride(0), out.stride(0),
        K=K, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8, SPLIT_K=split,
        launch_pdl=_pdl_supported(), num_warps=warps, num_stages=stages,
    )
    return out


def _gemm_config(M: int, N: int, K: int) -> tuple[int, int, int, int, int, int]:
    """(BLOCK_M, BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages), tuned with a cold L2 on sm_120.

    Decode (M <= 32) reads the weight once with 32-wide column tiles; larger M is compute bound and takes 64-128 row tiles.
    A grid short of 2 CTAs per SM first narrows the column tile, then splits K (one M tile only).
    """
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if M <= 32:
        bm, bn, bk = (16 if M <= 16 else 32), 32, 128
    else:
        bm, bn, bk = (64 if M <= 512 else 128), 64, (128 if M <= 256 else 64)
    m_tiles = triton.cdiv(M, bm)
    if bn > 32 and m_tiles * triton.cdiv(N, bn) < 2 * sms:
        bn = 32
    max_split = 16 if M <= 8 else 8
    split = 1
    # past 1.5 waves of column tiles the partials cost more than filling the tail gains
    while m_tiles == 1 and 2 * triton.cdiv(N, bn) < 3 * sms and triton.cdiv(N, bn) * split < 2 * sms and 2 * split <= min(triton.cdiv(K, bk), max_split):
        split *= 2
    # a split 32-row tile needs the extra warps to hide its partial store; an unsplit one streams fine with 4
    return bm, bn, bk, split, 8 if bm == 32 and split > 1 else 4, 2


def int8_group_linear(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """``y = x @ dequant(weight, scale)^T (+ bias)``."""
    *lead, K = x.shape
    N = weight.shape[0]
    M = x.numel() // K
    assert K % GROUP == 0 and scale.shape == (N, K // GROUP)
    assert weight.stride(1) == 1 and scale.stride(1) == 1
    x2 = x.reshape(M, K)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    if M >= _DEQUANT_MIN_M and N * K <= _DEQUANT_MAX_NK:
        b = bias.to(x.dtype) if bias is not None else None
        return torch.nn.functional.linear(x2, int8_group_dequant(weight, scale, x.dtype), b).reshape(*lead, N)
    if _fma_enabled() and (M > 1 or (M == 1 and K == 512)) and M <= _FMA_MAX_M and (K in (256, 512) or K % 1024 == 0):
        out = _gemv_fma(x2, weight, scale, x.dtype)
    elif M <= _ROWS_MAX_M and M * K <= _ROWS_MAX_MK:
        out = _gemv_rows(x2, weight, scale, x.dtype)
    else:
        out = _gemm(x2, weight, scale, x.dtype, _gemm_config(M, N, K))
    out = out.reshape(*lead, N)
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out
