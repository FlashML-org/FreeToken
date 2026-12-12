# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
# Adapted from vLLM (vllm/models/inkling2/nvidia/ops/ll_gemm_sm120.py) and SGLang (kernels/ops/gemm/sm12x_bf16_gemv.py)
"""Low-M bf16 projections: ``bf16_linear``, a split-K ``x @ weight.T`` over row blocks of 16 or 32, and ``bf16_qkv_linear``, three linears over column bands of one stacked weight in one launch.

Both fall back to torch where their kernels do not apply or cuBLAS is faster, so callers never check."""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from freetoken.utils.arch import get_rocm_gfx_arch, is_rocm, is_sm90_supported

# row limits from cold-L2 timings against cuBLAS on sm_86, sm_89 and sm_120 at M = 1..128, on real model shapes
LINEAR_MAX_M = 128
# a K this short makes rereading the weight per row block cheap at any M
SHORT_K = 64
# three or more row blocks that each loop over more K than this lose to cuBLAS even within one wave
LONG_K_PER_PROGRAM = 2048
QKV_MAX_M = 64
# column tile of the 3-input kernel: its band bounds must be multiples of it
QKV_BLOCK_N = 32
MAX_SPLIT_TILES = 4096
# gfx1201 against hipBLASLt, cold weights, N 64..10240 and K 64..8192: split-K wins up to one 16-row block of at most 640 programs that each loop over at most 256 of K
GFX12_MAX_M = 16
GFX12_MAX_PROGRAMS = 640
GFX12_MAX_K_PER_PROGRAM = 256
# gfx1100 against hipBLASLt, cold weights, N 64..2048 and K 256..8192: the gfx12 config and limits win from 1024 of K, hipBLASLt below it
GFX11_MIN_K = 1024
INT32_LIMIT = 2**31


def fits_one_wave(m: int, cfg: SplitKConfig, programs: int, sms: int) -> bool:
    """The grid fits one wave of the SMs, short of three or more row blocks each looping over a long K."""
    return programs <= sms and (m <= 64 or cfg.k_per_split <= LONG_K_PER_PROGRAM)


def sm12x_takes(m: int, k: int, cfg: SplitKConfig, programs: int, sms: int) -> bool:
    return m <= 32 or k <= SHORT_K or fits_one_wave(m, cfg, programs, sms)


def sm86_takes(m: int, k: int, cfg: SplitKConfig, programs: int, sms: int) -> bool:
    return m <= 32 or k <= SHORT_K or fits_one_wave(m, cfg, programs, sms)


def sm89_takes(m: int, k: int, cfg: SplitKConfig, programs: int, sms: int) -> bool:
    # NOTE: one row past one wave stays on cuBLAS, whose GEMV is as fast there
    return 2 <= m <= 32 or k <= SHORT_K or fits_one_wave(m, cfg, programs, sms)


def gfx12_takes(m: int, k: int, cfg: SplitKConfig, programs: int, sms: int) -> bool:
    return m <= GFX12_MAX_M and programs <= GFX12_MAX_PROGRAMS and cfg.k_per_split <= GFX12_MAX_K_PER_PROGRAM


def gfx11_takes(m: int, k: int, cfg: SplitKConfig, programs: int, sms: int) -> bool:
    return k >= GFX11_MIN_K and gfx12_takes(m, k, cfg, programs, sms)


def is_gfx11() -> bool:
    return (get_rocm_gfx_arch() or "").startswith("gfx11")


def is_gfx12() -> bool:
    return (get_rocm_gfx_arch() or "").startswith("gfx12")


@functools.cache
def arch_rule(device_index: int):
    """Whether ``bf16_linear`` runs a call on Triton on this GPU, as a function of its shape; None where only torch is timed."""
    # NOTE: the kernels are plain Triton, but each rule comes from timings against cuBLAS on its own architecture
    if is_rocm():
        if is_gfx12():
            return gfx12_takes
        return gfx11_takes if is_gfx11() else None
    major, minor = torch.cuda.get_device_capability(device_index)
    if major == 12:
        return sm12x_takes
    if (major, minor) == (8, 6):
        return sm86_takes
    if (major, minor) == (8, 9):
        return sm89_takes
    return None


def triton_path_enabled(device_index: int) -> bool:
    return arch_rule(device_index) is not None


@functools.cache
def pdl_enabled() -> bool:
    return is_sm90_supported()


@functools.cache
def num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@triton.jit
def bf16_linear_kernel(
    X,
    W,
    Bias,
    Y,
    P,
    C,
    M,
    N,
    K,
    SXB,
    SXM,
    SWB,
    SWN,
    SYB,
    SYM,
    M_BLOCKS,
    BN: tl.constexpr,
    BK: tl.constexpr,
    K_PER_SPLIT: tl.constexpr,
    SPLIT: tl.constexpr,
    MP: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Program `(n, bm, s)` computes column tile `n` of row block `bm % M_BLOCKS` of batch `bm // M_BLOCKS` over K range `s`.
    With `SPLIT > 1` it writes fp32 partials to `P` `[SPLIT, B * M_BLOCKS, MP, N]`; the last of the tile's programs to finish (counted in `C`, reset to 0 after) sums them in split order, so results are deterministic."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    bm = tl.program_id(1)
    s = tl.program_id(2)
    b = bm // M_BLOCKS
    block_rows = tl.arange(0, MP)
    rows = (bm % M_BLOCKS) * MP + block_rows
    cols = pid_n * BN + tl.arange(0, BN)
    ks = s * K_PER_SPLIT + tl.arange(0, BK)
    x_ptrs = X + (b * SXB + rows[:, None] * SXM + ks[None, :])
    w_ptrs = W + (b * SWB + cols[None, :] * SWN + ks[:, None])
    acc = tl.zeros((MP, BN), tl.float32)
    for _ in range(0, tl.minimum(K - s * K_PER_SPLIT, K_PER_SPLIT), BK):
        # Issuing W's copies before X's measured faster.
        w = tl.load(w_ptrs, (cols[None, :] < N) & (ks[:, None] < K), other=0)
        x = tl.load(x_ptrs, (rows[:, None] < M) & (ks[None, :] < K), other=0)
        acc += tl.dot(x, w)
        x_ptrs += BK
        w_ptrs += BK
        ks += BK

    is_last = True
    if SPLIT > 1:
        num_bm = tl.num_programs(1)
        tile = bm * tl.num_programs(0) + pid_n
        offs = block_rows[:, None] * N + cols[None, :]
        mask = (rows[:, None] < M) & (cols < N)[None, :]
        tl.store(P + ((s * num_bm + bm) * MP * N + offs), acc, mask)
        tl.debug_barrier()
        is_last = tl.atomic_add(C + tile, 1, sem="acq_rel", scope="gpu") == SPLIT - 1
        if is_last:
            acc = tl.zeros((MP, BN), tl.float32)
            for i in tl.static_range(SPLIT):
                acc += tl.load(
                    P + ((i * num_bm + bm) * MP * N + offs),
                    mask,
                    cache_modifier=".cg",
                )
            tl.atomic_xchg(C + tile, 0, sem="relaxed", scope="gpu")
    if is_last:
        if Bias is not None:
            acc += tl.load(Bias + cols, cols < N, other=0).to(tl.float32)[None, :]
        tl.store(
            Y + (b * SYB + rows[:, None] * SYM + cols[None, :]),
            acc.to(Y.dtype.element_ty),
            (rows[:, None] < M) & (cols[None, :] < N),
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


class SplitKConfig(NamedTuple):
    bn: int
    bk: int
    split: int
    k_per_split: int
    num_warps: int
    num_stages: int


def max_split_k(block_m: int) -> int:
    # NOTE: 32-row blocks split 18 ways spill on sm_120; 16 ways measured as fast
    return 32 if block_m <= 16 else 16


@functools.cache
def split_k_config(nb: int, n: int, k: int, sms: int, max_split: int) -> SplitKConfig:
    """Split K into about one wave of programs when that gives at least 3
    splits, preferring 16-column tiles; otherwise one 32-column tile over all
    of K. gfx11 and gfx12 always take 16 columns and up to 16 splits of 64-wide K tiles."""
    if is_gfx11() or is_gfx12():
        # many small 2-warp programs keep gfx11 and gfx12 memory busier than one wave of large ones
        k_tiles = triton.cdiv(k, 64)
        tiles_per_split = triton.cdiv(k_tiles, 16)
        return SplitKConfig(16, 64, triton.cdiv(k_tiles, tiles_per_split), tiles_per_split * 64, 2, 2)
    bk = min(128, max(16, triton.next_power_of_2(k)))
    k_tiles = triton.cdiv(k, bk)
    for bn in (16, 32):
        split = min(max_split, k_tiles, sms // (nb * triton.cdiv(n, bn)))
        if split >= 3:
            tiles_per_split = triton.cdiv(k_tiles, split)
            split = triton.cdiv(k_tiles, tiles_per_split)
            return SplitKConfig(bn, bk, split, tiles_per_split * bk, 4, 4)
    bk = min(256, max(16, triton.next_power_of_2(k)))
    return SplitKConfig(32, bk, 1, triton.cdiv(k, bk) * bk, 4, 3)


split_k_counters: dict[tuple[int, int], torch.Tensor] = {}
# NOTE: a counter first allocated inside a graph capture holds pool memory until zeroed, so each capture before the first eager call zeroes it too
counters_zeroed_by_replay: set[tuple[int, int]] = set()


def split_k_counter(device: torch.device) -> torch.Tensor:
    """Split-K tile counters of the current stream; every launch leaves them zeroed."""
    key = (device.index, torch.cuda.current_stream(device).cuda_stream)
    counter = split_k_counters.get(key)
    capturing = torch.cuda.is_current_stream_capturing()
    if counter is None:
        counter = split_k_counters[key] = torch.zeros(MAX_SPLIT_TILES, dtype=torch.int32, device=device)
        if capturing:
            counters_zeroed_by_replay.add(key)
    elif key in counters_zeroed_by_replay:
        counter.zero_()
        if not capturing:
            counters_zeroed_by_replay.discard(key)
    return counter


def split_k_block_m(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None, out_stride0: int) -> int:
    """Rows per program for ``x`` ``[B, M, K]``, ``w`` ``[B, N, K]`` and an output of batch stride ``out_stride0``, or 0 when the kernel does not take them or cuBLAS is faster."""
    nb, m, k = x.shape
    if not (
        0 < m <= LINEAR_MAX_M
        and nb == w.shape[0]
        and k == w.shape[2]
        and x.dtype == w.dtype == torch.bfloat16
        and x.is_cuda
        and w.device == x.device
        and x.stride(2) == w.stride(2) == 1
        and (bias is None or (bias.dtype == torch.bfloat16 and bias.stride(0) == 1))
        and nb * max(x.stride(0), w.stride(0), out_stride0) < INT32_LIMIT
        and (rule := arch_rule(x.device.index)) is not None
    ):
        return 0
    block_m = 16 if m <= 16 else 32
    sms = num_sms(x.device.index)
    num_bm = nb * triton.cdiv(m, block_m)
    cfg = split_k_config(num_bm, w.shape[1], k, sms, max_split_k(block_m))
    return block_m if rule(m, k, cfg, triton.cdiv(w.shape[1], cfg.bn) * num_bm * cfg.split, sms) else 0


def launch_split_k_linear(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor, block_m: int) -> None:
    nb, m, k = x.shape
    n = w.shape[1]
    num_bm = nb * triton.cdiv(m, block_m)
    cfg = split_k_config(num_bm, n, k, num_sms(x.device.index), max_split_k(block_m))
    n_tiles = triton.cdiv(n, cfg.bn)
    partials = counter = None
    if cfg.split > 1:
        assert num_bm * n_tiles <= MAX_SPLIT_TILES
        partials = torch.empty((cfg.split, num_bm, block_m, n), dtype=torch.float32, device=x.device)
        counter = split_k_counter(x.device)
    pdl = pdl_enabled()
    bf16_linear_kernel[(n_tiles, num_bm, cfg.split)](
        x, w, bias, out, partials, counter, m, n, k,
        x.stride(0), x.stride(1), w.stride(0), w.stride(1), out.stride(0), out.stride(1), num_bm // nb,
        BN=cfg.bn, BK=cfg.bk, K_PER_SPLIT=cfg.k_per_split, SPLIT=cfg.split, MP=block_m, USE_PDL=pdl,
        num_warps=cfg.num_warps, num_stages=cfg.num_stages, **({"launch_pdl": True} if pdl else {}),
    )


def bf16_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """``x @ weight.T (+ bias [N])`` with fp32 accumulation, in ``out_dtype`` (``x``'s by default).
    ``weight`` ``[N, K]`` takes ``x`` ``[..., K]``; ``weight`` ``[B, N, K]`` takes ``x`` ``[B, M, K]``."""
    out_dtype = out_dtype or x.dtype
    n = weight.shape[-2]
    if weight.ndim == 3:
        nb, m = x.shape[0], x.shape[1]
        if block_m := split_k_block_m(x, weight, bias, m * n):
            out = x.new_empty((nb, m, n), dtype=out_dtype)
            launch_split_k_linear(x, weight, bias, out, block_m)
            return out
        out = torch.bmm(x, weight.transpose(1, 2), out_dtype=out_dtype)
        return out if bias is None else out.add_(bias)
    x2 = x.reshape(-1, x.shape[-1])
    m = x2.shape[0]
    if block_m := split_k_block_m(x2[None], weight[None], bias, m * n):
        out = x2.new_empty((m, n), dtype=out_dtype)
        launch_split_k_linear(x2[None], weight[None], bias, out[None], block_m)
        return out.view(*x.shape[:-1], n)
    if out_dtype == x.dtype:
        return F.linear(x, weight, bias)
    out = torch.mm(x2, weight.t(), out_dtype=out_dtype)
    if bias is not None:
        out.add_(bias)
    return out.view(*x.shape[:-1], n)


@triton.jit
def bf16_qkv_linear_kernel(
    Xq,
    Xk,
    Xv,
    W,
    Y,
    M,
    N,
    K,
    SXq,
    SXk,
    SXv,
    SW,
    SY,
    K_LO,
    V_LO,
    V_HI,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0).to(tl.int64)
    col0 = pid * BN
    cols = col0 + tl.arange(0, BN)
    rows = tl.program_id(1) * MP + tl.arange(0, MP)
    rows_i64 = rows[:, None].to(tl.int64)
    use_k = (col0 >= K_LO) & (col0 < V_LO)
    use_v = (col0 >= V_LO) & (col0 < V_HI)
    X = tl.where(use_k, Xk, tl.where(use_v, Xv, Xq))
    SX = tl.where(use_k, SXk, tl.where(use_v, SXv, SXq))
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :] * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0,
        )
        x = tl.load(
            X + rows_i64 * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w)
    tl.store(
        Y + rows_i64 * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


def qkv_kernel_applies(xs: tuple[torch.Tensor, ...], weight: torch.Tensor, bounds: tuple[int, ...]) -> bool:
    xq = xs[0]
    return (
        xq.ndim == 2
        and 0 < xq.shape[0] <= QKV_MAX_M
        and all(x.shape == xq.shape and x.dtype == torch.bfloat16 and x.stride(1) == 1 and x.device == xq.device for x in xs)
        and weight.dtype == torch.bfloat16
        and weight.stride(1) == 1
        and weight.device == xq.device
        and all(b % QKV_BLOCK_N == 0 for b in bounds)
        and xq.is_cuda
        # NOTE: the 3-input kernel is timed only on CUDA
        and not is_rocm()
        and triton_path_enabled(xq.device.index)
    )


def launch_qkv_linear(xq, xk, xv, weight, out, bounds, block_m: int) -> None:
    m, k = xq.shape
    n = weight.shape[0]
    pdl = pdl_enabled()
    bf16_qkv_linear_kernel[(triton.cdiv(n, QKV_BLOCK_N), triton.cdiv(m, block_m))](
        xq, xk, xv, weight, out, m, n, k,
        xq.stride(0), xk.stride(0), xv.stride(0), weight.stride(0), out.stride(0), *bounds,
        BN=QKV_BLOCK_N, BK=256, MP=block_m, USE_PDL=pdl, num_warps=4, **({"launch_pdl": True} if pdl else {}),
    )


def bf16_qkv_linear(
    xq: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor, weight: torch.Tensor, k_start: int, v_start: int, v_end: int
) -> torch.Tensor:
    """``[M, N]`` ``x @ weight.T`` with fp32 accumulation, where columns ``[k_start, v_start)`` read ``xk``, ``[v_start, v_end)`` read ``xv`` and all other columns ``xq``."""
    if all(x.data_ptr() == xq.data_ptr() and x.shape == xq.shape and x.stride() == xq.stride() for x in (xk, xv)):
        return bf16_linear(xq, weight)
    m = xq.shape[0]
    n = weight.shape[0]
    assert 0 <= k_start <= v_start <= v_end <= n
    out = xq.new_empty((m, n))
    if qkv_kernel_applies((xq, xk, xv), weight, (k_start, v_start, v_end)):
        # NOTE: 16 rows in a 16-row block spill on sm_120; a 32-row block is as fast there
        launch_qkv_linear(xq, xk, xv, weight, out, (k_start, v_start, v_end), 16 if m < 16 else 32 if m <= 32 else 64)
        return out
    for x, lo, hi in ((xq, 0, k_start), (xk, k_start, v_start), (xv, v_start, v_end), (xq, v_end, n)):
        if hi > lo:
            torch.mm(x, weight[lo:hi].t(), out=out[:, lo:hi])
    return out


__all__ = ["bf16_linear", "bf16_qkv_linear"]
