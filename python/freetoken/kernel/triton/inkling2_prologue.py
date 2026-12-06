# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM (vllm/models/inkling2/nvidia/ops/sconv.py, ops/norm.py)
"""Inkling 2 attention prologue of decode and verify batches in one launch.

Per (token tile, KV head) one program runs the key and one the value short convolution (``short_conv`` with the L2-clip / RMSNorm epilogue), keeps each token's inputs in its conv-state row and writes K and V to the KV pool.
One program per ``QR_TOKENS`` tokens clips q (``q_prep``) and copies the sinks, and one program per ``BLOCK_C`` columns clips the relative state and builds those columns of its ``decode_bias`` row.
Every value is computed as the unfused kernels compute it, reductions included, so both paths give the same bits.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.e4m3_compat import e4m3_f32_to_u8, e4m3_native_cx, f32_to_e4m3, round_e4m3
from freetoken.kernel.triton.inkling2 import _DECODE_MIN_BLOCK_KV, _clip_rows, decode_bias_width, decode_row_span
from freetoken.kvcache.format import KVFormat
from freetoken.utils.arch import is_sm90_supported

# NOTE: these tiles give the per-head reductions the thread layout of short_conv's and q_prep's, so the sums round alike
PROLOGUE_BLOCK_T = 8
Q_CLIP_HEADS = 4
REL_CLIP_HEADS = 8
PROLOGUE_BLOCK_C = 128


@triton.jit
def conv_state_tap(rows_ptr, stride_row, row_map_ptr, kv_indices_ptr, base, pos, local, mask_t, offs_c, LAG: tl.constexpr):
    """The input of the token LAG back when it comes before this batch's rows of the request: its conv-state row, or zero before the sequence."""
    before = mask_t & (local < LAG) & (pos >= LAG)
    slot = tl.load(kv_indices_ptr + base + pos - LAG, mask=before, other=0).to(tl.int64)
    row = tl.load(row_map_ptr + slot, mask=before, other=0)
    return tl.load(rows_ptr + row[:, None] * stride_row + offs_c[None, :], mask=before[:, None], other=0.0).to(tl.float32)


@triton.jit
def add_conv_lag(acc, x_ptr, stride_x, w_ptr, dyn_rows, offs_t, local, mask_t, offs_c, tap, LAG: tl.constexpr, K: tl.constexpr,
              DYNAMIC: tl.constexpr):
    in_batch = local >= LAG
    prev = tl.load(x_ptr + (offs_t - LAG)[:, None] * stride_x + offs_c[None, :], mask=(mask_t & in_batch)[:, None], other=0.0)
    prev = tl.where(in_batch[:, None], prev.to(tl.float32), tap)
    w = tl.load(w_ptr + offs_c * K + LAG)[None, :]
    if DYNAMIC:
        w = w + tl.load(dyn_rows + LAG, mask=mask_t, other=0.0).to(tl.float32)[:, None]
    return tl.fma(prev, w, acc)


@triton.jit
def encode_kv_tile_rows(x, FMT: tl.constexpr):
    """``kv_rows._encode_row`` for each row of a ``[rows, D]`` fp32 tile."""
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
    if FMT == "fp8_per_token_head":
        scale = amax / 448.0
        q = tl.clamp(x / scale[:, None], -448.0, 448.0)
        if e4m3_native_cx():
            codes = f32_to_e4m3(q).to(tl.uint8, bitcast=True)
        else:
            codes = e4m3_f32_to_u8(round_e4m3(q))
    else:
        scale = amax / 127.0
        q = x / scale[:, None]
        codes = tl.clamp(tl.where(q >= 0, q + 0.5, q - 0.5), -128.0, 127.0).to(tl.int8)
    return codes, scale


@triton.jit
def kv_conv_program(
    ks_ptr, vs_ptr, wk_ptr, wv_ptr, k_rows_ptr, v_rows_ptr, row_map_ptr, kv_indices_ptr, indptr_ptr, q_to_req_ptr, cu_q_ptr,
    prefix_lens_ptr, out_loc_ptr, swa_map_ptr, k_cache_ptr, v_cache_ptr, k_scale_ptr, v_scale_ptr,
    T, stride_ks, stride_vs, stride_row, stride_kc, stride_vc, stride_kss, stride_vss, dyn_off, conv_scale, k_clip, v_eps,
    D: tl.constexpr, K: tl.constexpr, DYNAMIC: tl.constexpr, DECODE: tl.constexpr, SWA: tl.constexpr, KV_FMT: tl.constexpr,
    BT: tl.constexpr, launch_pdl: tl.constexpr,
):
    offs_t = tl.program_id(0) * BT + tl.arange(0, BT)
    head = tl.program_id(1)
    is_v = tl.program_id(2) == 1
    mask_t = offs_t < T
    offs_d = tl.arange(0, D)
    offs_c = head * D + offs_d
    if is_v:
        x_ptr, stride_x, w_ptr, rows_ptr = vs_ptr, stride_vs, wv_ptr, v_rows_ptr
        cache_ptr, stride_cache, scale_ptr, stride_scale = v_cache_ptr, stride_vc, v_scale_ptr, stride_vss
    else:
        x_ptr, stride_x, w_ptr, rows_ptr = ks_ptr, stride_ks, wk_ptr, k_rows_ptr
        cache_ptr, stride_cache, scale_ptr, stride_scale = k_cache_ptr, stride_kc, k_scale_ptr, stride_kss
    if DECODE:
        req = offs_t
        local = tl.zeros((BT,), dtype=tl.int32)
    else:
        req = tl.load(q_to_req_ptr + offs_t, mask=mask_t, other=0)
        local = offs_t - tl.load(cu_q_ptr + req, mask=mask_t, other=0)
    pos = tl.load(prefix_lens_ptr + req, mask=mask_t, other=0) + local
    base = tl.load(indptr_ptr + req, mask=mask_t, other=0).to(tl.int64)
    # the taps of earlier steps and the slots come from metadata and older steps, so they load before the wait
    tl.static_assert(K == 4)
    tap1 = conv_state_tap(rows_ptr, stride_row, row_map_ptr, kv_indices_ptr, base, pos, local, mask_t, offs_c, 1)
    tap2 = conv_state_tap(rows_ptr, stride_row, row_map_ptr, kv_indices_ptr, base, pos, local, mask_t, offs_c, 2)
    tap3 = conv_state_tap(rows_ptr, stride_row, row_map_ptr, kv_indices_ptr, base, pos, local, mask_t, offs_c, 3)
    own_slot = tl.load(kv_indices_ptr + base + pos, mask=mask_t, other=0).to(tl.int64)
    own_row = tl.load(row_map_ptr + own_slot, mask=mask_t, other=0)
    kv_slot = tl.load(out_loc_ptr + offs_t, mask=mask_t, other=0).to(tl.int64)
    if SWA:
        kv_slot = tl.load(swa_map_ptr + kv_slot, mask=mask_t, other=0).to(tl.int64)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    mask = mask_t[:, None]
    x_raw = tl.load(x_ptr + offs_t[:, None] * stride_x + offs_c[None, :], mask=mask, other=0.0)
    x = x_raw.to(tl.float32)
    dyn_rows = x_ptr + dyn_off + offs_t * stride_x + head * K
    acc = x * (tl.load(w_ptr + offs_c * K)[None, :] + 1.0)
    if DYNAMIC:
        acc = tl.fma(x, tl.load(dyn_rows, mask=mask_t, other=0.0).to(tl.float32)[:, None], acc)
    acc = add_conv_lag(acc, x_ptr, stride_x, w_ptr, dyn_rows, offs_t, local, mask_t, offs_c, tap1, 1, K, DYNAMIC)
    acc = add_conv_lag(acc, x_ptr, stride_x, w_ptr, dyn_rows, offs_t, local, mask_t, offs_c, tap2, 2, K, DYNAMIC)
    acc = add_conv_lag(acc, x_ptr, stride_x, w_ptr, dyn_rows, offs_t, local, mask_t, offs_c, tap3, 3, K, DYNAMIC)
    tl.store(rows_ptr + own_row[:, None] * stride_row + offs_c[None, :], x_raw.to(rows_ptr.dtype.element_ty),
             mask=mask & (own_row > 0)[:, None])

    y = (acc * conv_scale).to(tl.bfloat16).to(tl.float32)
    if is_v:
        y = y * (1.0 / tl.sqrt(tl.sum(y * y, axis=1) / D + v_eps))[:, None]
    else:
        norm = tl.sqrt(tl.sum(y * y, axis=1))[:, None]
        y = y * tl.minimum(k_clip / (norm + 1e-6), 1.0)
    y = y.to(tl.bfloat16)
    dst = cache_ptr + kv_slot[:, None] * stride_cache + offs_c[None, :]
    if KV_FMT == "none":
        tl.store(dst, y, mask=mask)
    else:
        codes, scale = encode_kv_tile_rows(y.to(tl.float32), KV_FMT)
        tl.store(dst, codes, mask=mask)
        tl.store(scale_ptr + kv_slot * stride_scale + head, scale, mask=mask_t)


@triton.jit
def q_clip_program(
    qs_ptr, q_scale_ptr, pos_ptr, q_out_ptr, sink_out_ptr, t0, T, stride_qs, sink_off, q_clip, n_floor, alpha,
    HQ: tl.constexpr, D: tl.constexpr, LOG_SCALE: tl.constexpr, QR_TOKENS: tl.constexpr, BLOCK_HQ: tl.constexpr,
    CLIP_HEADS: tl.constexpr,
):
    offs_d = tl.arange(0, D)[None, :]
    sink_heads = tl.arange(0, BLOCK_HQ)
    for i in tl.static_range(QR_TOKENS):
        t = (t0 + i).to(tl.int64)
        if t < T:
            row = qs_ptr + t * stride_qs
            if LOG_SCALE:
                tau = 1.0 + alpha * tl.log(tl.maximum((tl.load(pos_ptr + t).to(tl.float32) + 1.0) / n_floor, 1.0))
            for h0 in tl.static_range(0, HQ, CLIP_HEADS):
                heads = h0 + tl.arange(0, CLIP_HEADS)[:, None]
                h_mask = heads < HQ
                q = tl.load(row + heads * D + offs_d, mask=h_mask, other=0.0).to(tl.float32)
                q = q * tl.load(q_scale_ptr + heads * D + offs_d, mask=h_mask, other=0.0).to(tl.float32)
                q = _clip_rows(q, q_clip)
                if LOG_SCALE:
                    q = (q.to(tl.float32) * tau).to(tl.bfloat16)
                tl.store(q_out_ptr + (t * HQ + heads) * D + offs_d, q, mask=h_mask)
            sinks = tl.load(row + sink_off + sink_heads, mask=sink_heads < HQ, other=0.0).to(tl.float32)
            tl.store(sink_out_ptr + t * HQ + sink_heads, sinks, mask=sink_heads < HQ)


@triton.jit
def rel_bias_program(
    qs_ptr, rel_scale_ptr, pos_ptr, rel_proj_ptr, rel_out_ptr, bias_out_ptr, indptr_ptr, q_to_req_ptr, cu_q_ptr, t0, chunk, T,
    width, stride_qs, rel_off, rel_clip, n_floor, alpha,
    HQ: tl.constexpr, DR: tl.constexpr, E: tl.constexpr, LOG_SCALE: tl.constexpr, QR_TOKENS: tl.constexpr,
    BLOCK_HQ: tl.constexpr, BLOCK_C: tl.constexpr, CLIP_HEADS: tl.constexpr, DECODE: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr, MIN_BLOCK_KV: tl.constexpr,
):
    offs_r = tl.arange(0, DR)[None, :]
    cols = chunk * BLOCK_C + tl.arange(0, BLOCK_C)
    all_heads = tl.arange(0, BLOCK_HQ)[:, None]
    for i in tl.static_range(QR_TOKENS):
        t = (t0 + i).to(tl.int64)
        if t < T:
            if DECODE:
                req = t
                r = 0
                q_len = 1
            else:
                req = tl.load(q_to_req_ptr + t)
                q_start = tl.load(cu_q_ptr + req)
                r = (t - q_start).to(tl.int32)
                q_len = tl.load(cu_q_ptr + req + 1) - q_start
            kv_len = tl.load(indptr_ptr + req + 1) - tl.load(indptr_ptr + req)
            first, _, base = decode_row_span(kv_len, q_len, SLIDING_WINDOW, E, MIN_BLOCK_KV)
            dist = first + r - base - cols
            proj = tl.load(rel_proj_ptr + tl.trans(offs_r) * E + dist[None, :], mask=((dist >= 0) & (dist < E))[None, :], other=0.0)
            row = qs_ptr + t * stride_qs + rel_off
            if LOG_SCALE:
                tau = 1.0 + alpha * tl.log(tl.maximum((tl.load(pos_ptr + t).to(tl.float32) + 1.0) / n_floor, 1.0))
            for h0 in tl.static_range(0, HQ, CLIP_HEADS):
                heads = h0 + tl.arange(0, CLIP_HEADS)[:, None]
                h_mask = heads < HQ
                rel = tl.load(row + heads * DR + offs_r, mask=h_mask, other=0.0).to(tl.float32)
                rel = rel * tl.load(rel_scale_ptr + heads * DR + offs_r, mask=h_mask, other=0.0).to(tl.float32)
                rel = _clip_rows(rel, rel_clip)
                if LOG_SCALE:
                    rel = (rel.to(tl.float32) * tau).to(tl.bfloat16)
                tl.store(rel_out_ptr + (t * HQ + heads) * DR + offs_r, rel, mask=h_mask)
            # NOTE: the clip runs in row tiles laid out like q_prep's and goes through memory into the dot operand; every bias program of the token stores the same bits
            tl.debug_barrier()
            rel = tl.load(rel_out_ptr + (t * HQ + all_heads) * DR + offs_r, mask=all_heads < HQ, other=0.0)
            bias = tl.dot(rel, proj)
            tl.store(bias_out_ptr + (t * HQ + all_heads) * width + cols[None, :], bias.to(bias_out_ptr.dtype.element_ty),
                     mask=(all_heads < HQ) & (cols < width)[None, :])


@triton.jit(do_not_specialize_on_alignment=["T"])
def attn_prologue_kernel(
    qs_ptr, ks_ptr, vs_ptr, q_scale_ptr, rel_scale_ptr, pos_ptr, rel_proj_ptr, wk_ptr, wv_ptr,
    k_rows_ptr, v_rows_ptr, row_map_ptr, kv_indices_ptr, indptr_ptr, q_to_req_ptr, cu_q_ptr, prefix_lens_ptr,
    out_loc_ptr, swa_map_ptr, k_cache_ptr, v_cache_ptr, k_scale_ptr, v_scale_ptr,
    q_out_ptr, rel_out_ptr, bias_out_ptr, sink_out_ptr,
    T, width, stride_qs, stride_ks, stride_vs, stride_row, stride_kc, stride_vc, stride_kss, stride_vss,
    rel_off, sink_off, dyn_off, conv_scale, q_clip, rel_clip, v_eps, n_floor, alpha,
    HQ: tl.constexpr, D: tl.constexpr, DR: tl.constexpr, E: tl.constexpr, K: tl.constexpr, DYNAMIC: tl.constexpr,
    DECODE: tl.constexpr, LOG_SCALE: tl.constexpr, SWA: tl.constexpr, KV_FMT: tl.constexpr, BT: tl.constexpr,
    QR_TOKENS: tl.constexpr, BLOCK_HQ: tl.constexpr, BLOCK_C: tl.constexpr, Q_HEADS: tl.constexpr, REL_HEADS: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr, MIN_BLOCK_KV: tl.constexpr, launch_pdl: tl.constexpr,
):
    # programs (tile, head, 0 | 1): the K | V conv of one KV head; (tile, slot, 2): q of QR_TOKENS of the tile's tokens; (tile, slot, 3 + c): their bias columns c
    kind = tl.program_id(2)
    if kind < 2:
        kv_conv_program(
            ks_ptr, vs_ptr, wk_ptr, wv_ptr, k_rows_ptr, v_rows_ptr, row_map_ptr, kv_indices_ptr, indptr_ptr, q_to_req_ptr,
            cu_q_ptr, prefix_lens_ptr, out_loc_ptr, swa_map_ptr, k_cache_ptr, v_cache_ptr, k_scale_ptr, v_scale_ptr,
            T, stride_ks, stride_vs, stride_row, stride_kc, stride_vc, stride_kss, stride_vss, dyn_off, conv_scale, q_clip,
            v_eps, D, K, DYNAMIC, DECODE, SWA, KV_FMT, BT, launch_pdl,
        )
    else:
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        if tl.program_id(1) * QR_TOKENS < BT:
            t0 = tl.program_id(0) * BT + tl.program_id(1) * QR_TOKENS
            if kind == 2:
                q_clip_program(qs_ptr, q_scale_ptr, pos_ptr, q_out_ptr, sink_out_ptr, t0, T, stride_qs, sink_off, q_clip, n_floor,
                               alpha, HQ, D, LOG_SCALE, QR_TOKENS, BLOCK_HQ, Q_HEADS)
            else:
                rel_bias_program(qs_ptr, rel_scale_ptr, pos_ptr, rel_proj_ptr, rel_out_ptr, bias_out_ptr, indptr_ptr, q_to_req_ptr,
                                 cu_q_ptr, t0, kind - 3, T, width, stride_qs, rel_off, rel_clip, n_floor, alpha, HQ, DR, E, LOG_SCALE,
                                 QR_TOKENS, BLOCK_HQ, BLOCK_C, REL_HEADS, DECODE, SLIDING_WINDOW, MIN_BLOCK_KV)


def attention_prologue(
    q_side: torch.Tensor,
    k_side: torch.Tensor,
    v_side: torch.Tensor,
    q_scale: torch.Tensor,
    rel_scale: torch.Tensor,
    rel_proj: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    positions: torch.Tensor,
    k_rows: torch.Tensor,
    v_rows: torch.Tensor,
    row_map: torch.Tensor,
    kv_indices: torch.Tensor,
    indptr: torch.Tensor,
    prefix_lens: torch.Tensor,
    out_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    decode: bool,
    max_q_len: int,
    sliding_window: int | None,
    q_to_req: torch.Tensor | None,
    cu_q: torch.Tensor | None,
    swa_map: torch.Tensor | None,
    kv_format: KVFormat,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    rel_off: int,
    sink_off: int,
    conv_scale: float,
    q_clip: float,
    rel_clip: float,
    v_eps: float,
    log_scaling: tuple[float, float] | None,
    dynamic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``q_prep``, the two ``short_conv`` (K: L2 clip to ``q_clip``, V: RMSNorm), ``store_kv`` and ``decode_bias`` of a decode or verify batch: returns ``(q [T, Hq, D], bias [T, Hq, decode_bias_width], sinks [T, Hq] fp32)``.

    ``k_side`` / ``v_side`` are ``[T, Hkv * D]``, followed on global layers (``dynamic``) by the ``[Hkv, K]`` per-token taps.
    The conv rows, ``row_map`` and metadata are those ``short_conv`` takes; K and V go to slot ``out_loc``, or on window layers to ``swa_map[out_loc]``.
    ``k_cache`` / ``v_cache`` are ``[slots, Hkv, D]`` in ``kv_format``.
    ``bias`` is what ``decode_bias`` gives for the same ``indptr``, ``cu_q``, ``sliding_window`` and ``max_q_len`` (1 in decode).
    """
    T = q_side.shape[0]
    Hq, D = q_scale.shape
    DR, E = rel_proj.shape
    C, K = k_conv.shape
    Hkv = C // D
    dev = q_side.device
    q = torch.empty((T, Hq, D), dtype=torch.bfloat16, device=dev)
    rel = torch.empty((T, Hq, DR), dtype=torch.bfloat16, device=dev)
    width = decode_bias_width(E, max_q_len)
    bias = torch.empty((T, Hq, width), dtype=rel_proj.dtype, device=dev)
    sinks = torch.empty((T, Hq), dtype=torch.float32, device=dev)
    if T == 0:
        return q, bias, sinks
    assert v_conv.shape == (C, K) and k_rows.shape[1] == v_rows.shape[1] == C and k_rows.stride() == v_rows.stride()
    assert k_side.shape[1] == v_side.shape[1] == C + (Hkv * K if dynamic else 0) and k_side.stride(1) == v_side.stride(1) == 1
    assert q_side.stride(1) == 1 and k_rows.stride(1) == 1 and rel_proj.is_contiguous()
    assert k_cache.shape[1:] == (Hkv, D) and k_cache.stride() == v_cache.stride() and k_cache.stride(2) == 1
    assert Hq % REL_CLIP_HEADS == 0 and Hq % Q_CLIP_HEADS == 0
    if kv_format.quantized:
        assert kv_format.name in ("fp8_per_token_head", "int8_per_token_head") and k_cache.dtype == v_cache.dtype == kv_format.elem_store_dtype
        assert k_scale.shape[:2] == (k_cache.shape[0], Hkv) and k_scale.stride() == v_scale.stride()
        scale_args = (k_scale, v_scale, k_scale.stride(0), v_scale.stride(0))
    else:
        assert k_cache.dtype == v_cache.dtype == torch.bfloat16
        scale_args = (q_side, q_side, 0, 0)
    n_floor, alpha = log_scaling if log_scaling is not None else (1.0, 0.0)
    qr_tokens = triton.cdiv(PROLOGUE_BLOCK_T, Hkv)
    grid = (triton.cdiv(T, PROLOGUE_BLOCK_T), Hkv, 3 + triton.cdiv(width, PROLOGUE_BLOCK_C))
    attn_prologue_kernel[grid](
        q_side, k_side, v_side, q_scale, rel_scale, positions, rel_proj, k_conv, v_conv,
        k_rows, v_rows, row_map, kv_indices, indptr, prefix_lens if decode else q_to_req, prefix_lens if decode else cu_q,
        prefix_lens, out_loc, swa_map if swa_map is not None else out_loc, k_cache, v_cache, scale_args[0], scale_args[1],
        q, rel, bias, sinks,
        T, width, q_side.stride(0), k_side.stride(0), v_side.stride(0), k_rows.stride(0), k_cache.stride(0), v_cache.stride(0),
        scale_args[2], scale_args[3], rel_off, sink_off, C, conv_scale, q_clip, rel_clip, v_eps, float(n_floor), float(alpha),
        HQ=Hq, D=D, DR=DR, E=E, K=K, DYNAMIC=dynamic, DECODE=decode, LOG_SCALE=log_scaling is not None,
        SWA=swa_map is not None, KV_FMT=kv_format.name, BT=PROLOGUE_BLOCK_T, QR_TOKENS=qr_tokens,
        BLOCK_HQ=max(triton.next_power_of_2(Hq), 16), BLOCK_C=PROLOGUE_BLOCK_C, Q_HEADS=Q_CLIP_HEADS, REL_HEADS=REL_CLIP_HEADS,
        SLIDING_WINDOW=sliding_window or 0, MIN_BLOCK_KV=_DECODE_MIN_BLOCK_KV, launch_pdl=is_sm90_supported(), num_warps=4,
    )
    return q, bias, sinks


__all__ = ["attention_prologue"]
