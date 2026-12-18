"""Hyper-connection mix of up to ``MAX_TOKENS`` decode tokens in two kernels, with the tokens padded to 16 for ``tl.dot`` on CUDA.

``_hc_mix_down_kernel`` applies the pending combine, the grouped RMSNorm and the down projection (split-K, the last
program of a row group reduces); ``_hc_mix_up_kernel`` runs the up projection and the sigmoid-gated stream mean.
The down and up projections are each bf16, or int8 with one bf16 scale per 32 input elements (ModelOpt ``INT8_PB_WO``), rounded to bf16
before the dot; the inject rows follow the lora rows in the down weight, or sit bf16 in their own tensor.
On gfx12 the products are fp32 multiply-reduces over the tokens padded to a power of two, up to 8 tokens.
On Intel XPU ``_hc_mix_down_rows_kernel`` and ``_hc_mix_up_reduce_kernel`` run instead, without split-K.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.hc import _pdl_supported
from freetoken.kernel.utils import _is_rocm
from freetoken.utils.arch import get_rocm_gfx_arch
from freetoken.utils.device import is_xpu

# on ROCm the per-token FMA trails the unfused chain past 8 tokens
MAX_TOKENS = 8 if _is_rocm() or is_xpu() else 16
K_SLICE = 256  # K slice of one down program, inside one stream
DOWN_ROWS = 32  # down rows of one program
SCALE_GROUP = tl.constexpr(32)  # input elements per int8 scale
# Arc Pro B70, cold weights: (rows per program, warps, launch options) of the down kernel at one token and at more
DOWN_LAUNCH_XPU = ((2, 4, {}), (8, 8, {"warp_size": 16}))
UP_LAUNCH_XPU = (2, 1, {"warp_size": 16})  # (columns per program, warps, launch options)


@triton.jit
def load_rows(W_ptr, WS_ptr, stride_w, stride_ws, rows, rmask, k0, N: tl.constexpr, K: tl.constexpr, KN: tl.constexpr, W8: tl.constexpr, FMA: tl.constexpr):
    """bf16 weights of ``N`` rows over ``K`` inputs from ``k0`` (``KN`` of them real); int8 rows times their scales when ``W8``."""
    offs_k = tl.arange(0, K)
    mask = rmask[:, None] & (offs_k < KN)[None, :]
    if W8:
        q = tl.load(W_ptr + rows[:, None] * stride_w + k0 + offs_k[None, :], mask=mask, other=0)
        offs_g = tl.arange(0, K // SCALE_GROUP)
        smask = rmask[:, None] & (offs_g < KN // SCALE_GROUP)[None, :]
        sc = tl.load(WS_ptr + rows[:, None] * stride_ws + k0 // SCALE_GROUP + offs_g[None, :], mask=smask, other=0.0)
        if FMA:
            # ROCm truncates a bf16 product, so multiply in fp32 and round to nearest
            w = (tl.reshape(q.to(tl.float32), (N, K // SCALE_GROUP, SCALE_GROUP)) * sc.to(tl.float32)[:, :, None]).to(tl.bfloat16)
        else:
            # int8 is exact in bf16 and the bf16 product rounds once, as an fp32 product would; an fp32 tile spills the down kernel on sm_89
            w = tl.reshape(q.to(tl.bfloat16), (N, K // SCALE_GROUP, SCALE_GROUP)) * sc.to(tl.bfloat16)[:, :, None]
        return tl.reshape(w, (N, K))
    else:
        return tl.load(W_ptr + rows[:, None] * stride_w + k0 + offs_k[None, :], mask=mask, other=0.0)


@triton.jit
def rows_dot(w, x, offs_t, N: tl.constexpr, TP: tl.constexpr, FMA: tl.constexpr):
    """``w [N, K] @ x [TP, K].T`` in fp32: ``tl.dot`` (TP >= 16), or one fp32 multiply-reduce per token with ``FMA``."""
    if not FMA:
        return tl.dot(w, tl.trans(x))
    wf = w.to(tl.float32)
    acc = tl.zeros((N, TP), dtype=tl.float32)
    for t in tl.static_range(TP):
        xt = tl.sum(tl.where((offs_t == t)[:, None], x.to(tl.float32), 0.0), axis=0)
        acc += tl.where((offs_t == t)[None, :], tl.sum(wf * xt[None, :], axis=1)[:, None], 0.0)
    return acc


@triton.jit(do_not_specialize=["T"])
def _hc_mix_down_kernel(
    W_ptr, WS_ptr, stride_w, stride_ws, WI_ptr, stride_wi, rows,
    R_ptr, stride_R, Y_ptr, stride_y, S_ptr, stride_s, YS_ptr, stride_ys, G_ptr, stride_g,
    NORM_ptr, ROUT_ptr, stride_Rout,
    PART_ptr, SS_ptr, CNT_ptr,
    LORA_ptr, SOUT_ptr, RS_ptr,
    T, eps,
    HIDDEN: tl.constexpr, HC: tl.constexpr, LR: tl.constexpr, SPLIT: tl.constexpr, KS: tl.constexpr,
    BR: tl.constexpr, TP: tl.constexpr, W8: tl.constexpr, INJ_APART: tl.constexpr, COMBINE: tl.constexpr, GATED: tl.constexpr, FMA: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    g = tl.program_id(0)
    split = tl.program_id(1)
    groups = tl.num_programs(0)
    row0 = g * BR
    offs_r = tl.arange(0, BR)
    offs_k = tl.arange(0, KS)
    offs_t = tl.arange(0, TP)
    k0 = split * KS
    # the weights do not depend on the kernel before: load them ahead of the wait
    if INJ_APART and row0 >= LR:
        w = load_rows(WI_ptr, WI_ptr, stride_wi, stride_wi, row0 - LR + offs_r, (row0 + offs_r) < rows, k0, BR, KS, KS, False, FMA)
    else:
        w = load_rows(W_ptr, WS_ptr, stride_w, stride_ws, row0 + offs_r, (row0 + offs_r) < rows, k0, BR, KS, KS, W8, FMA)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    c = k0 // HIDDEN
    h0 = k0 - c * HIDDEN
    tmask = offs_t < T
    r = tl.load(R_ptr + offs_t[:, None] * stride_R + k0 + offs_k[None, :], mask=tmask[:, None], other=0.0).to(tl.float32)
    if COMBINE:
        s = tl.load(S_ptr + offs_t * stride_s + c, mask=tmask, other=0.0)
        inj = 2.0 * tl.sigmoid(s / HC)
        y = tl.load(Y_ptr + offs_t[:, None] * stride_y + h0 + offs_k[None, :], mask=tmask[:, None], other=0.0).to(tl.float32)
        if GATED:
            sh = tl.load(YS_ptr + offs_t[:, None] * stride_ys + h0 + offs_k[None, :], mask=tmask[:, None], other=0.0).to(tl.float32)
            gt = tl.load(G_ptr + offs_t * stride_g, mask=tmask, other=0.0)
            y = (y + gt[:, None] * sh).to(tl.bfloat16).to(tl.float32)
        rb = (r + y * inj[:, None]).to(tl.bfloat16)
        if g == 0:
            tl.store(ROUT_ptr + offs_t[:, None] * stride_Rout + k0 + offs_k[None, :], rb, mask=tmask[:, None])
        r = rb.to(tl.float32)
    ss = tl.sum(r * r, axis=1)
    wn = tl.load(NORM_ptr + k0 + offs_k).to(tl.float32)
    # 1 / rms is applied after the split-K reduce, once the whole stream is summed
    x = (r + r * wn[None, :]).to(tl.bfloat16)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    acc = rows_dot(w, x, offs_t, BR, TP, FMA)
    # real tokens only: the padding would multiply the split-K traffic by 16 at one token
    tl.store(PART_ptr + (split * TP + offs_t[None, :]) * (groups * BR) + row0 + offs_r[:, None], acc, mask=tmask[None, :])
    tl.store(SS_ptr + (g * SPLIT + split) * TP + offs_t, ss, mask=tmask)
    tl.debug_barrier()
    if tl.atomic_add(CNT_ptr + g, 1, sem="acq_rel", scope="gpu") == SPLIT - 1:
        SPS: tl.constexpr = SPLIT // HC
        v = tl.zeros((BR, TP), dtype=tl.float32)
        for cc in tl.static_range(HC):
            ssum = tl.zeros((TP,), dtype=tl.float32)
            part = tl.zeros((BR, TP), dtype=tl.float32)
            for k in tl.static_range(SPS):
                kk = cc * SPS + k
                ssum += tl.load(SS_ptr + (g * SPLIT + kk) * TP + offs_t, mask=tmask, other=0.0, cache_modifier=".cg")
                part += tl.load(
                    PART_ptr + (kk * TP + offs_t[None, :]) * (groups * BR) + row0 + offs_r[:, None],
                    mask=tmask[None, :], other=0.0, cache_modifier=".cg",
                )
            rs = tl.rsqrt(ssum / HIDDEN + eps)
            v += part * rs[None, :]
            if g == 0:
                tl.store(RS_ptr + offs_t * HC + cc, rs, mask=tmask)
        v = v.to(tl.bfloat16).to(tl.float32)
        ridx = row0 + offs_r
        if row0 < LR:
            xx = v / HC
            lo = (xx * tl.sigmoid(xx)).to(tl.bfloat16)
            tl.store(LORA_ptr + offs_t[None, :] * LR + ridx[:, None], lo, mask=tmask[None, :] & (ridx[:, None] < LR))
        else:
            tl.store(SOUT_ptr + offs_t[None, :] * HC + (ridx[:, None] - LR), v, mask=tmask[None, :] & (ridx[:, None] < rows))
        tl.store(CNT_ptr + g, 0)


@triton.jit(do_not_specialize=["T"])
def _hc_mix_up_kernel(
    W_ptr, WS_ptr, stride_w, stride_ws, LORA_ptr, RS_ptr, R_ptr, stride_R, NORM_ptr, X_ptr, stride_x, T,
    HIDDEN: tl.constexpr, HC: tl.constexpr, LR: tl.constexpr, LRP: tl.constexpr, BC: tl.constexpr, TP: tl.constexpr,
    W8: tl.constexpr, FMA: tl.constexpr, launch_pdl: tl.constexpr,
):
    d0 = tl.program_id(0) * BC
    offs_m = tl.arange(0, HC * BC)  # row m: stream m // BC, column d0 + m % BC
    offs_l = tl.arange(0, LRP)
    offs_t = tl.arange(0, TP)
    lmask = offs_l < LR
    col = (offs_m // BC) * HIDDEN + d0 + offs_m % BC
    w = load_rows(W_ptr, WS_ptr, stride_w, stride_ws, col, col >= 0, 0, HC * BC, LRP, LR, W8, FMA)
    wn = tl.load(NORM_ptr + col).to(tl.float32)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    tmask = offs_t < T
    lora = tl.load(LORA_ptr + offs_t[:, None] * LR + offs_l[None, :], mask=tmask[:, None] & lmask[None, :], other=0.0)
    r = tl.load(R_ptr + offs_t[None, :] * stride_R + col[:, None], mask=tmask[None, :], other=0.0).to(tl.float32)
    rs = tl.load(RS_ptr + offs_t[None, :] * HC + (offs_m // BC)[:, None], mask=tmask[None, :], other=0.0)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    gate = rows_dot(w, lora, offs_t, HC * BC, TP, FMA).to(tl.bfloat16).to(tl.float32)
    xn = r * rs
    xn = (xn + xn * wn[:, None]).to(tl.bfloat16).to(tl.float32)
    x = tl.sum(tl.reshape(tl.sigmoid(gate) * xn, (HC, BC, TP)), axis=0) / HC
    tl.store(X_ptr + offs_t[None, :] * stride_x + d0 + tl.arange(0, BC)[:, None], x.to(tl.bfloat16), mask=tmask[None, :])


@triton.jit(do_not_specialize=["T"])
def _hc_mix_down_rows_kernel(
    W_ptr, WS_ptr, stride_w, stride_ws, WI_ptr, stride_wi, rows,
    R_ptr, stride_R, Y_ptr, stride_y, S_ptr, stride_s, YS_ptr, stride_ys, G_ptr, stride_g,
    NORM_ptr, ROUT_ptr, stride_Rout, PART_ptr, SS_ptr, T,
    HIDDEN: tl.constexpr, HC: tl.constexpr, LR: tl.constexpr, BR: tl.constexpr, RP: tl.constexpr, TP: tl.constexpr,
    W8: tl.constexpr, INJ_APART: tl.constexpr, COMBINE: tl.constexpr, GATED: tl.constexpr,
):
    """Program (row block, stream c): BR down rows over the whole of stream c, so no split-K; the up kernel applies 1 / rms."""
    rb = tl.program_id(0)
    c = tl.program_id(1)
    row0 = rb * BR
    offs_r = row0 + tl.arange(0, BR)
    offs_k = tl.arange(0, HIDDEN)
    col = c * HIDDEN + offs_k
    if INJ_APART and row0 >= LR:
        w = load_rows(WI_ptr, WI_ptr, stride_wi, stride_wi, offs_r - LR, offs_r < rows, c * HIDDEN, BR, HIDDEN, HIDDEN, False, True)
    else:
        w = load_rows(W_ptr, WS_ptr, stride_w, stride_ws, offs_r, offs_r < rows, c * HIDDEN, BR, HIDDEN, HIDDEN, W8, True)
    w = w.to(tl.float32)
    wn = tl.load(NORM_ptr + col).to(tl.float32)
    for t in tl.static_range(TP):
        live = t < T
        r = tl.load(R_ptr + t * stride_R + col, mask=live, other=0.0).to(tl.float32)
        if COMBINE:
            inj = 2.0 * tl.sigmoid(tl.load(S_ptr + t * stride_s + c, mask=live, other=0.0) / HC)
            y = tl.load(Y_ptr + t * stride_y + offs_k, mask=live, other=0.0).to(tl.float32)
            if GATED:
                sh = tl.load(YS_ptr + t * stride_ys + offs_k, mask=live, other=0.0).to(tl.float32)
                y = (y + tl.load(G_ptr + t * stride_g, mask=live, other=0.0) * sh).to(tl.bfloat16).to(tl.float32)
            rb16 = (r + y * inj).to(tl.bfloat16)
            if rb == 0:
                tl.store(ROUT_ptr + t * stride_Rout + col, rb16, mask=live)
            r = rb16.to(tl.float32)
        x = (r + r * wn).to(tl.bfloat16).to(tl.float32)
        tl.store(PART_ptr + (c * TP + t) * RP + offs_r, tl.sum(w * x[None, :], axis=1), mask=(offs_r < rows) & live)
        if rb == 0:
            tl.store(SS_ptr + c * TP + t, tl.sum(r * r, axis=0), mask=live)


@triton.jit(do_not_specialize=["T"])
def _hc_mix_up_reduce_kernel(
    W_ptr, WS_ptr, stride_w, stride_ws, PART_ptr, SS_ptr, R_ptr, stride_R, NORM_ptr, X_ptr, stride_x, SOUT_ptr, T, eps,
    HIDDEN: tl.constexpr, HC: tl.constexpr, LR: tl.constexpr, LRP: tl.constexpr, RP: tl.constexpr, BC: tl.constexpr, TP: tl.constexpr,
    W8: tl.constexpr, INJ: tl.constexpr,
):
    """Every program reduces the streams of the down partials, applies 1 / rms and silu, then runs BC up columns and the gated stream mean."""
    pid = tl.program_id(0)
    d0 = pid * BC
    offs_m = tl.arange(0, HC * BC)
    stream = offs_m // BC
    col = stream * HIDDEN + d0 + offs_m % BC
    offs_l = tl.arange(0, LRP)
    lmask = offs_l < LR
    w = load_rows(W_ptr, WS_ptr, stride_w, stride_ws, col, col >= 0, 0, HC * BC, LRP, LR, W8, True).to(tl.float32)
    wn = tl.load(NORM_ptr + col).to(tl.float32)
    for t in tl.static_range(TP):
        live = t < T
        v = tl.zeros((LRP,), dtype=tl.float32)
        rs_m = tl.zeros((HC * BC,), dtype=tl.float32)
        for cc in tl.static_range(HC):
            rs = tl.rsqrt(tl.load(SS_ptr + cc * TP + t, mask=live, other=0.0) / HIDDEN + eps)
            v += tl.load(PART_ptr + (cc * TP + t) * RP + offs_l, mask=live & lmask, other=0.0) * rs
            rs_m = tl.where(stream == cc, rs, rs_m)
        xx = v.to(tl.bfloat16).to(tl.float32) / HC
        lo = (xx * tl.sigmoid(xx)).to(tl.bfloat16).to(tl.float32)
        gate = tl.sum(w * lo[None, :], axis=1).to(tl.bfloat16).to(tl.float32)
        xn = tl.load(R_ptr + t * stride_R + col, mask=live, other=0.0).to(tl.float32) * rs_m
        xn = (xn + xn * wn).to(tl.bfloat16).to(tl.float32)
        xo = tl.sum(tl.reshape(tl.sigmoid(gate) * xn, (HC, BC)), axis=0) / HC
        tl.store(X_ptr + t * stride_x + d0 + tl.arange(0, BC), xo.to(tl.bfloat16), mask=live)
        if INJ:
            if pid == 0:
                offs_j = tl.arange(0, HC)
                vj = tl.zeros((HC,), dtype=tl.float32)
                for cc in tl.static_range(HC):
                    rs = tl.rsqrt(tl.load(SS_ptr + cc * TP + t, mask=live, other=0.0) / HIDDEN + eps)
                    vj += tl.load(PART_ptr + (cc * TP + t) * RP + LR + offs_j, mask=live, other=0.0) * rs
                tl.store(SOUT_ptr + t * HC + offs_j, vj.to(tl.bfloat16).to(tl.float32), mask=live)


def up_cols(lowrank: int) -> int:
    # 64 x 256 bf16 weights per up program at 4 warps; halve the columns for a longer padded low rank
    return max(1, 16 * 256 // triton.next_power_of_2(lowrank))


def supported(hidden: int, lowrank: int, hc: int) -> bool:
    """Whether ``hc_mix`` takes this shape."""
    return (
        (not _is_rocm() or (get_rocm_gfx_arch() or "").startswith("gfx12"))
        and hc & (hc - 1) == 0
        and (not is_xpu() or hidden & (hidden - 1) == 0)  # one XPU tile spans a whole stream
        and hidden % K_SLICE == 0
        and lowrank % DOWN_ROWS == 0
        and hidden % up_cols(lowrank) == 0
        and hc * up_cols(lowrank) >= 16
    )


@functools.cache
def rows_scratch(device: torch.device, hc: int, padded_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    # one set per device: the kernels of one stream run in order
    return (torch.empty(hc * MAX_TOKENS * padded_rows, dtype=torch.float32, device=device),
            torch.empty(hc * MAX_TOKENS, dtype=torch.float32, device=device))


def _hc_mix_xpu(R, w_norm, w_down, w_up, eps, hc, lowrank, pending, shared, down_scale, up_scale, w_inject):
    T, dim = R.shape
    hidden = dim // hc
    rows = w_down.shape[0] + (w_inject.shape[0] if w_inject is not None else 0)
    br, down_warps, down_opts = DOWN_LAUNCH_XPU[T > 1]
    bc, up_warps, up_opts = UP_LAUNCH_XPU
    rp = triton.cdiv(rows, br) * br
    part, ss = rows_scratch(R.device, hc, rp)
    R_out = torch.empty_like(R) if pending is not None else R
    y, s_prev = pending if pending is not None else (R, ss)
    y_shared, gate = shared if shared is not None else (R, ss)
    s = torch.empty(T, hc, dtype=torch.float32, device=R.device)
    x = torch.empty(T, hidden, dtype=R.dtype, device=R.device)
    tp = triton.next_power_of_2(max(T, 1))
    ds = down_scale if down_scale is not None else w_down
    wi = w_inject if w_inject is not None else w_down
    _hc_mix_down_rows_kernel[(rp // br, hc)](
        w_down, ds, w_down.stride(0), ds.stride(0), wi, wi.stride(0), rows,
        R, R.stride(0), y, y.stride(0), s_prev, s_prev.stride(0), y_shared, y_shared.stride(0), gate, gate.stride(0),
        w_norm, R_out, R_out.stride(0), part, ss, T,
        HIDDEN=hidden, HC=hc, LR=lowrank, BR=br, RP=rp, TP=tp, W8=down_scale is not None, INJ_APART=w_inject is not None,
        COMBINE=pending is not None, GATED=shared is not None, num_warps=down_warps, **down_opts,
    )
    us = up_scale if up_scale is not None else w_up
    _hc_mix_up_reduce_kernel[(hidden // bc,)](
        w_up, us, w_up.stride(0), us.stride(0), part, ss, R_out, R_out.stride(0), w_norm, x, x.stride(0), s, T, eps,
        HIDDEN=hidden, HC=hc, LR=lowrank, LRP=triton.next_power_of_2(lowrank), RP=rp, BC=bc, TP=tp,
        W8=up_scale is not None, INJ=rows > lowrank, num_warps=up_warps, **up_opts,
    )
    return R_out, x, (s if rows > lowrank else None)


@functools.cache
def split_k_scratch(device: torch.device, groups: int, split: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # one set per device: the kernels of one stream run in order and the last program of a group zeroes its counter
    partial = torch.empty(split * MAX_TOKENS * groups * DOWN_ROWS, dtype=torch.float32, device=device)
    ss = torch.empty(groups * split * MAX_TOKENS, dtype=torch.float32, device=device)
    return partial, ss, torch.zeros(groups, dtype=torch.int32, device=device)


def hc_mix(
    R: torch.Tensor,
    w_norm: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc: int,
    lowrank: int,
    pending: tuple[torch.Tensor, torch.Tensor] | None = None,
    shared: tuple[torch.Tensor, torch.Tensor] | None = None,
    down_scale: torch.Tensor | None = None,
    up_scale: torch.Tensor | None = None,
    w_inject: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return ``(R', x, s)``: ``R`` with the pending ``(y, s)`` combine applied, the block input, the raw inject logits.

    ``w_down`` holds the ``lowrank`` lora rows, then the ``hc`` inject rows if there is a combine (``s`` is None otherwise).
    ``shared = (y_shared, gate)`` makes the pending block output ``y + gate[:, None] * y_shared``, as ``shared_gate_mul_add`` writes it.
    ``down_scale`` / ``up_scale`` are the bf16 group scales of an int8 ``w_down`` / ``w_up``; None for bf16 weights.
    ``w_inject`` holds the bf16 inject rows when ``w_down`` has only the lora rows.
    """
    if is_xpu():
        return _hc_mix_xpu(R, w_norm, w_down, w_up, eps, hc, lowrank, pending, shared, down_scale, up_scale, w_inject)
    T, dim = R.shape
    hidden = dim // hc
    rows = w_down.shape[0] + (w_inject.shape[0] if w_inject is not None else 0)
    split = dim // K_SLICE
    groups = triton.cdiv(rows, DOWN_ROWS)
    partial, ss, counter = split_k_scratch(R.device, groups, split)
    R_out = torch.empty_like(R) if pending is not None else R
    y, s_prev = pending if pending is not None else (R, ss)
    y_shared, gate = shared if shared is not None else (R, ss)
    lora = torch.empty(T, lowrank, dtype=torch.bfloat16, device=R.device)
    s = torch.empty(T, hc, dtype=torch.float32, device=R.device)
    rs = torch.empty(T, hc, dtype=torch.float32, device=R.device)
    pdl = _pdl_supported()
    assert T <= MAX_TOKENS, (T, MAX_TOKENS)
    # gfx1201: the dot over tokens padded to 16 is about 2x slower than an FMA over the tokens padded to a power of two
    fma = _is_rocm()
    tp = triton.next_power_of_2(max(T, 1)) if fma else MAX_TOKENS
    ds = down_scale if down_scale is not None else w_down
    wi = w_inject if w_inject is not None else w_down
    _hc_mix_down_kernel[(groups, split)](
        w_down, ds, w_down.stride(0), ds.stride(0), wi, wi.stride(0), rows,
        R, R.stride(0), y, y.stride(0), s_prev, s_prev.stride(0), y_shared, y_shared.stride(0), gate, gate.stride(0),
        w_norm, R_out, R_out.stride(0),
        partial, ss, counter, lora, s, rs, T, eps,
        HIDDEN=hidden, HC=hc, LR=lowrank, SPLIT=split, KS=K_SLICE, BR=DOWN_ROWS, TP=tp, W8=down_scale is not None, INJ_APART=w_inject is not None,
        COMBINE=pending is not None, GATED=shared is not None, FMA=fma, launch_pdl=pdl, num_warps=4,
    )
    x = torch.empty(T, hidden, dtype=R.dtype, device=R.device)
    # the FMA path reads its up rows fastest in narrow programs of one warp
    bc, up_warps = (2, 1) if fma else (up_cols(lowrank), 4)
    us = up_scale if up_scale is not None else w_up
    _hc_mix_up_kernel[(hidden // bc,)](
        w_up, us, w_up.stride(0), us.stride(0), lora, rs, R_out, R_out.stride(0), w_norm, x, x.stride(0), T,
        HIDDEN=hidden, HC=hc, LR=lowrank, LRP=triton.next_power_of_2(lowrank), BC=bc, TP=tp,
        W8=up_scale is not None, FMA=fma, launch_pdl=pdl, num_warps=up_warps,
    )
    return R_out, x, (s if rows > lowrank else None)


__all__ = ["MAX_TOKENS", "hc_mix", "supported"]
