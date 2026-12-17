"""INT8 W8A16 dense linear with one bf16 scale per 32 input elements (ModelOpt ``INT8_PB_WO``).

``weight [N, K]`` int8, ``weight_scale [N, K//32]`` bf16, dequant ``w * scale``. Paths by the number of rows M:
on Intel XPU with M <= 4 and K % 256 == 0 the XPU GEMV, unless its table keeps the rows kernel;
on gfx11 / gfx120 with bf16 ``x`` and M <= 8 the streaming kernel (dot2 on the raw int8 values, scale times each 8-element partial sum),
else the rows kernel (M <= 2, M <= 4 on gfx12, CUDA-core FMA over a weight tile held in registers), a tensor-core GEMM template, and from M = 4096 cuBLAS on a dequantized copy (weights up to 2^26 elements).
Every path but the streaming kernel rounds ``w * scale`` to x's dtype before the product.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from freetoken.utils.arch import get_rocm_gfx_arch, is_sm90_supported
from freetoken.utils.device import is_xpu

GROUP = 32


def int8_group_dequant(weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """``w[n, k] * scale[n, k // 32]`` computed in ``dtype``, in one pass over the int8 weight."""
    assert weight.shape[-1] % GROUP == 0 and scale.shape[-1] == weight.shape[-1] // GROUP
    w = weight.view(*weight.shape[:-1], -1, GROUP)
    return (w * scale.to(dtype).unsqueeze(-1)).view(weight.shape)


class _RowsRule(NamedTuple):
    max_k: int
    tile_bytes: int
    ctas_per_sm: int
    warps: int


# one rows kernel rule per M = 1, 2, ...; larger M goes to the template
# the rows kernel holds a whole BLOCK_N x K weight tile in registers and rereads x for every row, so it wins only at M <= 2 and M * K <= 8192
_ROWS_RULES = (_RowsRule(8192, 4096, 2, 8), _RowsRule(4096, 4096, 2, 8))
# gfx1201, cold weights: the template pads M to 16, so the rows kernel takes up to 4 rows, and 2 to 4 rows run faster on bigger tiles with fewer warps
_ROWS_RULES_GFX12 = (_RowsRule(8192, 4096, 2, 8),) + (_RowsRule(8192, 16384, 4, 4),) * 3


class _StreamTile(NamedTuple):
    elems: int
    max_block_k: int
    warps: int


class _StreamRule(NamedTuple):
    tile: _StreamTile
    wide: _StreamTile
    min_k: int


# one streaming kernel rule per M = 1, 2, ...: BLOCK_K is the largest power of two dividing K, capped at max_block_k; BLOCK_N = max(1, elems // BLOCK_K) rows per program
# with 5+ rows, outputs of N >= _STREAM_WIDE_N (vocab projections) run faster on 16 rows x 256 of K per program with 8 warps
_STREAM_WIDE_N = 1 << 16
_T1024 = _StreamTile(1024, 1024, 2)
_T512 = _StreamTile(512, 512, 2)
_WIDE = _StreamTile(4096, 256, 8)
# gfx1201, cold weights: the template is faster for K 256 from 6 rows and K 512 from 7 rows
_STREAM_RULES_GFX120 = (
    _StreamRule(_T1024, _T1024, 256),
    _StreamRule(_T1024, _T1024, 256),
    _StreamRule(_T1024, _T1024, 256),
    _StreamRule(_T1024, _T1024, 256),
    _StreamRule(_T1024, _WIDE, 256),
    _StreamRule(_T1024, _WIDE, 512),
    _StreamRule(_T512, _WIDE, 1024),
    _StreamRule(_T512, _WIDE, 1024),
)
# gfx1100, cold weights
_STREAM_RULES_GFX11 = (
    _StreamRule(_StreamTile(1024, 2048, 2), _StreamTile(1024, 2048, 2), 256),
    _StreamRule(_StreamTile(1024, 2048, 4), _StreamTile(1024, 2048, 4), 256),
    _StreamRule(_StreamTile(512, 1024, 2), _StreamTile(512, 1024, 2), 256),
    _StreamRule(_StreamTile(512, 1024, 2), _StreamTile(512, 1024, 2), 256),
    _StreamRule(_StreamTile(512, 1024, 2), _WIDE, 256),
    _StreamRule(_StreamTile(512, 1024, 2), _WIDE, 256),
    _StreamRule(_StreamTile(512, 1024, 2), _WIDE, 256),
    _StreamRule(_StreamTile(512, 1024, 2), _WIDE, 256),
)

# from here cuBLAS on a dequantized copy beats the template, whose scaled weight tile goes through shared memory; the cap bounds that copy
_DEQUANT_MIN_M = 4096
_DEQUANT_MAX_NK = 1 << 26


@functools.cache
def _pdl_supported() -> bool:
    return is_sm90_supported()


@functools.cache
def _rows_rules() -> tuple[_RowsRule, ...]:
    return _ROWS_RULES_GFX12 if (get_rocm_gfx_arch() or "").startswith("gfx12") else _ROWS_RULES


@functools.cache
def _stream_rules() -> tuple[_StreamRule, ...]:
    arch = get_rocm_gfx_arch() or ""
    if arch.startswith("gfx120"):
        return _STREAM_RULES_GFX120
    if arch.startswith("gfx11"):
        return _STREAM_RULES_GFX11
    return ()


@functools.cache
def _gfx120_wave_slots() -> int:
    if not (get_rocm_gfx_arch() or "").startswith("gfx120"):
        return 0
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.multi_processor_count * (props.max_threads_per_multi_processor // props.warp_size)


@triton.jit
def _int8_gemv_rows_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, N, stride_xm, stride_wn, stride_sn, stride_ym,
    M: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr, launch_pdl: tl.constexpr,
):
    """One CTA owns BLOCK_N output rows over the whole K: the weight tile is loaded before the wait on the previous kernel."""
    if not launch_pdl and tl.program_id(0) * BLOCK_N >= N:
        return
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


def _rows_block_n(N: int, K: int, rule: _RowsRule) -> int:
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    bn = max(1, rule.tile_bytes // triton.next_power_of_2(K))
    while bn > 1 and triton.cdiv(N, bn) < rule.ctas_per_sm * sms:
        bn //= 2
    return bn


def _rows_grid(N: int, bn: int, warps: int) -> int:
    grid = triton.cdiv(N, bn)
    slots = _gfx120_wave_slots()
    if slots == 0 or slots % warps != 0 or grid == 0:
        return grid
    # NOTE(jason-fxz): gfx1201 full-die dispatches stall ~10 us after wave completion when total waves land within max(16, 4 * warps) below a multiple of the wave slots; pad with early-returning blocks to move past it.
    # https://github.com/ROCm/TheRock/issues/8634
    # https://github.com/ROCm/TheRock/issues/9300
    waves = grid * warps
    k, past = divmod(waves, slots)
    if past + max(16, 4 * warps) > slots:
        k += 1
        past -= slots
    if k == 0:
        return grid
    want = min(256, 16 * k)
    return grid if past >= want else grid + triton.cdiv(want - past, warps)


def _gemv_rows(a: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype, rule: _RowsRule) -> torch.Tensor:
    M, K = a.shape
    N = weight.shape[0]
    bn = _rows_block_n(N, K, rule)
    out = torch.empty((M, N), dtype=out_dtype, device=a.device)
    _int8_gemv_rows_kernel[(_rows_grid(N, bn, rule.warps),)](
        a, weight, scale, out, N, a.stride(0), weight.stride(0), scale.stride(0), out.stride(0),
        M=M, K=K, BLOCK_N=bn, launch_pdl=_pdl_supported(), num_warps=rule.warps,
    )
    return out


@triton.jit
def _dot2(w, x, acc):
    return tl.inline_asm_elementwise("v_dot2_f32_bf16 $0, $1, $2, $3", "=v,v,v,v", [w, x, acc], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _split4(v, BLOCK_N: tl.constexpr, G: tl.constexpr):
    a, b = tl.split(tl.reshape(v, (BLOCK_N, G, 2, 2)))
    a0, a1 = tl.split(a)
    b0, b1 = tl.split(b)
    return a0, a1, b0, b1


@triton.jit
def _dot8(w, x, acc, scale):
    w0, w1, w2, w3 = w
    x0, x1, x2, x3 = x
    p = _dot2(w0, x0, tl.zeros_like(scale))
    p = _dot2(w1, x1, p)
    p = _dot2(w2, x2, p)
    p = _dot2(w3, x3, p)
    return acc + p * scale


@triton.jit
def _int8_gemv_stream_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, N, stride_xm, stride_wn, stride_sn, stride_ym,
    M: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """BLOCK_N output rows per program over all of K, BLOCK_K at a time, for up to 8 rows of x: v_dot2_f32_bf16 on bf16 pairs of the raw int8 values, scale times each 8-element sum.

    Weights load as int16 pairs and x as bf16x2 words in the same [BLOCK_N, BLOCK_K / 8, 4] shape, so both dot2 operands come out in one register layout with no shuffle through shared memory.
    """
    if tl.program_id(0) * BLOCK_N >= N:
        return
    G: tl.constexpr = BLOCK_K // 8
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    rows = offs_n.to(tl.int64)[:, None, None]
    offs_j = tl.arange(0, G)
    pairs = offs_j[None, :, None] * 4 + tl.arange(0, 4)[None, None, :]
    # x takes the weight tile's [BLOCK_N, G, 4] shape on purpose; the caller keeps both strides even
    x_pairs = pairs + rows * 0
    wi = w_ptr.to(tl.pointer_type(tl.int16))
    xi = x_ptr.to(tl.pointer_type(tl.uint32))
    a0 = tl.zeros((BLOCK_N, G), dtype=tl.float32)
    a1 = tl.zeros((BLOCK_N, G), dtype=tl.float32)
    a2 = tl.zeros((BLOCK_N, G), dtype=tl.float32)
    a3 = tl.zeros((BLOCK_N, G), dtype=tl.float32)
    a4 = tl.zeros((BLOCK_N, G), dtype=tl.float32)
    a5 = tl.zeros((BLOCK_N, G), dtype=tl.float32)
    a6 = tl.zeros((BLOCK_N, G), dtype=tl.float32)
    a7 = tl.zeros((BLOCK_N, G), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        w = tl.load(wi + rows * (stride_wn // 2) + k0 // 2 + pairs, mask=n_mask[:, None, None], other=0, cache_modifier=".cs").to(tl.int32)
        lo = ((w << 24) >> 24).to(tl.float32).to(tl.uint32, bitcast=True)
        hi = (w >> 8).to(tl.float32).to(tl.uint32, bitcast=True)
        wp = _split4((lo >> 16) | (hi & 0xFFFF0000), BLOCK_N, G)
        scale = tl.load(s_ptr + offs_n.to(tl.int64)[:, None] * stride_sn + k0 // 32 + offs_j[None, :] // 4, mask=n_mask[:, None], other=0.0).to(tl.float32)
        a0 = _dot8(wp, _split4(tl.load(xi + k0 // 2 + x_pairs), BLOCK_N, G), a0, scale)
        if M > 1:
            a1 = _dot8(wp, _split4(tl.load(xi + stride_xm // 2 + k0 // 2 + x_pairs), BLOCK_N, G), a1, scale)
        if M > 2:
            a2 = _dot8(wp, _split4(tl.load(xi + 2 * stride_xm // 2 + k0 // 2 + x_pairs), BLOCK_N, G), a2, scale)
        if M > 3:
            a3 = _dot8(wp, _split4(tl.load(xi + 3 * stride_xm // 2 + k0 // 2 + x_pairs), BLOCK_N, G), a3, scale)
        if M > 4:
            a4 = _dot8(wp, _split4(tl.load(xi + 4 * stride_xm // 2 + k0 // 2 + x_pairs), BLOCK_N, G), a4, scale)
        if M > 5:
            a5 = _dot8(wp, _split4(tl.load(xi + 5 * stride_xm // 2 + k0 // 2 + x_pairs), BLOCK_N, G), a5, scale)
        if M > 6:
            a6 = _dot8(wp, _split4(tl.load(xi + 6 * stride_xm // 2 + k0 // 2 + x_pairs), BLOCK_N, G), a6, scale)
        if M > 7:
            a7 = _dot8(wp, _split4(tl.load(xi + 7 * stride_xm // 2 + k0 // 2 + x_pairs), BLOCK_N, G), a7, scale)
    out_t = y_ptr.dtype.element_ty
    tl.store(y_ptr + offs_n, tl.sum(a0, axis=1).to(out_t), mask=n_mask)
    if M > 1:
        tl.store(y_ptr + stride_ym + offs_n, tl.sum(a1, axis=1).to(out_t), mask=n_mask)
    if M > 2:
        tl.store(y_ptr + 2 * stride_ym + offs_n, tl.sum(a2, axis=1).to(out_t), mask=n_mask)
    if M > 3:
        tl.store(y_ptr + 3 * stride_ym + offs_n, tl.sum(a3, axis=1).to(out_t), mask=n_mask)
    if M > 4:
        tl.store(y_ptr + 4 * stride_ym + offs_n, tl.sum(a4, axis=1).to(out_t), mask=n_mask)
    if M > 5:
        tl.store(y_ptr + 5 * stride_ym + offs_n, tl.sum(a5, axis=1).to(out_t), mask=n_mask)
    if M > 6:
        tl.store(y_ptr + 6 * stride_ym + offs_n, tl.sum(a6, axis=1).to(out_t), mask=n_mask)
    if M > 7:
        tl.store(y_ptr + 7 * stride_ym + offs_n, tl.sum(a7, axis=1).to(out_t), mask=n_mask)


def _stream_config(a: torch.Tensor, weight: torch.Tensor) -> tuple[int, int, int] | None:
    """(BLOCK_N, BLOCK_K, num_warps) of the streaming kernel, or None when it does not take this call."""
    M, K = a.shape
    N = weight.shape[0]
    rules = _stream_rules()
    if not 1 <= M <= len(rules) or a.dtype != torch.bfloat16 or K < rules[M - 1].min_k:
        return None
    # weights load as int16 pairs and x as 4-byte words
    if weight.stride(0) % 2 or weight.data_ptr() % 2 or a.stride(0) % 2 or a.data_ptr() % 4:
        return None
    rule = rules[M - 1]
    tile = rule.wide if N >= _STREAM_WIDE_N else rule.tile
    bk = min(tile.max_block_k, K & -K)
    if bk < 256:
        return None
    return max(1, tile.elems // bk), bk, tile.warps


def _gemv_stream(a: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, cfg: tuple[int, int, int]) -> torch.Tensor:
    M, K = a.shape
    N = weight.shape[0]
    bn, bk, warps = cfg
    out = torch.empty((M, N), dtype=a.dtype, device=a.device)
    _int8_gemv_stream_kernel[(_rows_grid(N, bn, warps),)](
        a, weight, scale, out, N, a.stride(0), weight.stride(0), scale.stride(0), out.stride(0),
        M=M, K=K, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps,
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
        # K is split only while the column tiles are fewer than 1.5x the SMs (see _gemm_config)
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        counters = _COUNTERS[key] = torch.zeros(2 * sms, dtype=torch.int32, device=device)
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


@triton.jit
def _gemv_xpu_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, N, K, stride_xm, stride_wn, stride_sn, stride_ym,
    M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """BLOCK_N rows per program, a K loop of BLOCK_K: keeps a streaming tile per step instead of the whole row in registers."""
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    rows = offs_n.to(tl.int64)[:, None]
    offs_k = tl.arange(0, BLOCK_K)
    offs_g = tl.arange(0, BLOCK_K // 32)
    acc0 = tl.zeros((BLOCK_N,), tl.float32)
    acc1 = tl.zeros((BLOCK_N,), tl.float32)
    acc2 = tl.zeros((BLOCK_N,), tl.float32)
    acc3 = tl.zeros((BLOCK_N,), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        w = tl.load(w_ptr + rows * stride_wn + k0 + offs_k[None, :], mask=n_mask[:, None], other=0)
        s = tl.load(s_ptr + rows * stride_sn + k0 // 32 + offs_g[None, :], mask=n_mask[:, None], other=0.0)
        wf = tl.reshape(tl.reshape(w.to(tl.float32), (BLOCK_N, BLOCK_K // 32, 32)) * s.to(tl.float32)[:, :, None], (BLOCK_N, BLOCK_K))
        # round w * scale to x's dtype first, like the other paths
        wf = wf.to(y_ptr.dtype.element_ty).to(tl.float32)
        acc0 += tl.sum(wf * tl.load(x_ptr + k0 + offs_k).to(tl.float32)[None, :], axis=1)
        if M > 1:
            acc1 += tl.sum(wf * tl.load(x_ptr + stride_xm + k0 + offs_k).to(tl.float32)[None, :], axis=1)
        if M > 2:
            acc2 += tl.sum(wf * tl.load(x_ptr + 2 * stride_xm + k0 + offs_k).to(tl.float32)[None, :], axis=1)
        if M > 3:
            acc3 += tl.sum(wf * tl.load(x_ptr + 3 * stride_xm + k0 + offs_k).to(tl.float32)[None, :], axis=1)
    tl.store(y_ptr + offs_n, acc0.to(y_ptr.dtype.element_ty), mask=n_mask)
    if M > 1:
        tl.store(y_ptr + stride_ym + offs_n, acc1.to(y_ptr.dtype.element_ty), mask=n_mask)
    if M > 2:
        tl.store(y_ptr + 2 * stride_ym + offs_n, acc2.to(y_ptr.dtype.element_ty), mask=n_mask)
    if M > 3:
        tl.store(y_ptr + 3 * stride_ym + offs_n, acc3.to(y_ptr.dtype.element_ty), mask=n_mask)


# Arc Pro B70, cold weights under graph replay: (BLOCK_N, BLOCK_K, num_warps, warp_size) by (N, K); None keeps the rows kernel
# The keys are the dense shapes of Qwen4-35B-A3B; other shapes take the defaults in _gemv_config_xpu.
_GEMV_M1_XPU: dict[tuple[int, int], tuple[int, int, int, int] | None] = {
    (248320, 2048): (32, 256, 8, 16),
    (12288, 2048): (4, 1024, 2, 16),
    (9216, 2048): (4, 1024, 2, 16),
    (2048, 4096): None,
    (1024, 2048): (8, 256, 8, 16),
    (2048, 512): (4, 512, 2, 16),
    (264, 8192): None,
    (8192, 256): (32, 256, 4, 16),
}
_GEMV_M2_4_XPU: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (2048, 4096): (2, 1024, 2, 32),
    (1024, 2048): (2, 1024, 2, 32),
    (2048, 512): (2, 256, 1, 16),
    (264, 8192): (2, 1024, 4, 16),
}


def _gemv_config_xpu(M: int, N: int, K: int) -> tuple[int, int, int, int] | None:
    if not is_xpu() or M > 4 or K % 256:
        return None
    if M == 1:
        return _GEMV_M1_XPU.get((N, K), (8, 1024, 4, 16))
    return _GEMV_M2_4_XPU.get((N, K), (32, 256, 4, 16))


def _gemv_xpu(a: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, cfg: tuple[int, int, int, int]) -> torch.Tensor:
    M, K = a.shape
    N = weight.shape[0]
    bn, bk, warps, warp_size = cfg
    out = torch.empty((M, N), dtype=a.dtype, device=a.device)
    _gemv_xpu_kernel[(triton.cdiv(N, bn),)](
        a, weight, scale, out, N, K, a.stride(0), weight.stride(0), scale.stride(0), out.stride(0),
        M=M, BLOCK_N=bn, BLOCK_K=min(bk, K & -K), num_warps=warps, warp_size=warp_size,
    )
    return out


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
    rules = _rows_rules()
    stream = _stream_config(x2, weight)
    xpu = _gemv_config_xpu(M, N, K)
    if xpu is not None:
        out = _gemv_xpu(x2, weight, scale, xpu)
    elif stream is not None:
        out = _gemv_stream(x2, weight, scale, stream)
    elif M <= len(rules) and K <= rules[M - 1].max_k:
        out = _gemv_rows(x2, weight, scale, x.dtype, rules[M - 1])
    else:
        out = _gemm(x2, weight, scale, x.dtype, _gemm_config(M, N, K))
    out = out.reshape(*lead, N)
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out
