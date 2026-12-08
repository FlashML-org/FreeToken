# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM (vllm/models/qwen4_exp/nvidia/ops/qsa.py and ops/qsa_pre_indexer.py)
"""One launch for a QSA layer's work between its projections and the index score.

Per token row: q/k zero-centered RMSNorm + partial NeoX rope, output-gate split, K/V store, index
query norm + rope, pending-ring store, and the closing group's mean + norm + rope into the
compressed slab (scratch row when no group closes).
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.fp4_codec import e4m3_codes, fp4_e4m3_scale, fp4_pack_pairs
from freetoken.kernel.triton.kv_rows import _encode_row
from freetoken.utils.arch import is_sm90_supported

FUSED_KV_FORMATS = frozenset({"none", "fp8_per_token_head", "int8_per_token_head", "nvfp4"})


@functools.cache
def pdl_enabled() -> bool:
    return is_sm90_supported()


@triton.jit
def pdl_wait(USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        # NOTE: trigger only after the wait, so a dependent that reads before its own wait still sees every kernel before this one done
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def rope_operands(row_ptr, dims, ROTARY_HALF: tl.constexpr):
    in_rotary = dims < 2 * ROTARY_HALF
    pair = dims % ROTARY_HALF
    cos = tl.load(row_ptr + pair, mask=in_rotary, other=1.0)
    sin = tl.load(row_ptr + ROTARY_HALF + pair, mask=in_rotary, other=0.0)
    partner = tl.where(dims < ROTARY_HALF, dims + ROTARY_HALF, dims - ROTARY_HALF)
    partner = tl.where(in_rotary, partner, dims)
    sign = tl.where(dims < ROTARY_HALF, -1.0, 1.0)
    return cos, sin, partner, sign, in_rotary


@triton.jit
def norm_rope(x, x_partner, weight, weight_partner, cos, sin, sign, in_rotary, eps, D: tl.constexpr, ROUND_NORM: tl.constexpr):
    rrms = tl.rsqrt(tl.sum(x * x, axis=-1, keep_dims=True) / D + eps)
    y = x * rrms * weight
    y_partner = x_partner * rrms * weight_partner
    if ROUND_NORM:
        # QSAAttentionInputs rounds the normed q/k to the model dtype before the rope
        y = y.to(tl.bfloat16).to(tl.float32)
        y_partner = y_partner.to(tl.bfloat16).to(tl.float32)
    return tl.where(in_rotary, y * cos + sign * y_partner * sin, y)


@triton.jit
def store_fp4_row(x, dst, scale_dst, D: tl.constexpr):
    """Store one fp32 ``[D]`` row as nvfp4: e2m1 pairs (even channel in the low nibble) and one e4m3 scale per 16 channels."""
    NG: tl.constexpr = D // 16
    xe, xo = tl.split(tl.reshape(x, [NG, 8, 2]))
    amax = tl.maximum(tl.max(tl.abs(xe), axis=1), tl.max(tl.abs(xo), axis=1))
    s = fp4_e4m3_scale(amax)
    tl.store(scale_dst + tl.arange(0, NG), e4m3_codes(s))
    tl.store(dst + tl.arange(0, D // 2), tl.reshape(fp4_pack_pairs(xe, xo, s), [D // 2]))


@triton.jit
def index_codes(x, OUT_FP8: tl.constexpr):
    out = x.to(tl.bfloat16)
    if OUT_FP8:
        # keep the bf16 rounding: the codes must equal an e4m3 cast of the bf16 rows
        out = e4m3_codes(tl.clamp(out.to(tl.float32), -448.0, 448.0))
    return out


@triton.jit
def qsa_prepare_kernel(
    qkv_ptr,
    stride_qkv,
    q_out_ptr,
    gate_out_ptr,
    q_norm_ptr,
    k_norm_ptr,
    eps,
    k_cache_ptr,
    v_cache_ptr,
    stride_kv_slot,
    stride_kv_head,
    k_scale_ptr,
    v_scale_ptr,
    stride_scale_slot,
    stride_scale_head,
    out_loc_ptr,
    index_q_ptr,
    stride_index_q_row,
    stride_index_q_head,
    index_k_ptr,
    stride_index_k_row,
    index_q_norm_ptr,
    index_k_norm_ptr,
    index_eps,
    q_index_ptr,
    slab_ptr,
    stride_slab_row,
    ring_ptr,
    stride_ring_slot,
    stride_ring_row,
    positions_ptr,
    token_to_req_ptr,
    cu_seqlens_ptr,
    ring_slots_ptr,
    cmp_rows_ptr,
    ring_rows_ptr,
    cos_sin_ptr,
    stride_cos_sin,
    q_rope_ptr,
    k_rope_ptr,
    num_rows,
    num_ring_slots,
    num_requests,
    NUM_Q: tl.constexpr,
    NUM_KV: tl.constexpr,
    D: tl.constexpr,
    INDEX_HEADS: tl.constexpr,
    INDEX_D: tl.constexpr,
    ROTARY_HALF: tl.constexpr,
    RATIO: tl.constexpr,
    RING: tl.constexpr,
    KV_FMT: tl.constexpr,
    INDEX_FP8: tl.constexpr,
    HAS_ROPE_ROWS: tl.constexpr,
    STORE_RING: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Program (t, u): u < NUM_Q is q head u, u == NUM_Q all K/V heads, u == NUM_Q + 1 the indexer."""
    t = tl.program_id(0)
    unit = tl.program_id(1)
    position = tl.load(positions_ptr + t).to(tl.int64)
    if HAS_ROPE_ROWS:
        q_cos_sin = q_rope_ptr + t.to(tl.int64) * (2 * ROTARY_HALF)
    else:
        q_cos_sin = cos_sin_ptr + position * stride_cos_sin
    qkv_row = qkv_ptr + t.to(tl.int64) * stride_qkv

    if unit < NUM_Q + 1:
        dims = tl.arange(0, D)
        cos, sin, partner, sign, in_rotary = rope_operands(q_cos_sin, dims, ROTARY_HALF)
        if unit < NUM_Q:
            weight = tl.load(q_norm_ptr + dims).to(tl.float32) + 1.0
            weight_partner = tl.load(q_norm_ptr + partner).to(tl.float32) + 1.0
            pdl_wait(USE_PDL)
            src = qkv_row + unit * (2 * D)
            x = tl.load(src + dims).to(tl.float32)
            x_partner = tl.load(src + partner).to(tl.float32)
            q = norm_rope(x, x_partner, weight, weight_partner, cos, sin, sign, in_rotary, eps, D, True)
            out = t.to(tl.int64) * (NUM_Q * D) + unit * D + dims
            tl.store(q_out_ptr + out, q.to(tl.bfloat16))
            tl.store(gate_out_ptr + out, tl.load(src + D + dims))
        else:
            weight = tl.load(k_norm_ptr + dims).to(tl.float32) + 1.0
            weight_partner = tl.load(k_norm_ptr + partner).to(tl.float32) + 1.0
            slot = tl.load(out_loc_ptr + t).to(tl.int64)
            pdl_wait(USE_PDL)
            for head in tl.static_range(NUM_KV):
                src = qkv_row + (2 * NUM_Q + head) * D
                x = tl.load(src + dims).to(tl.float32)
                x_partner = tl.load(src + partner).to(tl.float32)
                k = norm_rope(x, x_partner, weight, weight_partner, cos, sin, sign, in_rotary, eps, D, True).to(tl.bfloat16)
                v = tl.load(src + NUM_KV * D + dims)
                if KV_FMT == "none":
                    dst = slot * stride_kv_slot + head * stride_kv_head + dims
                    tl.store(k_cache_ptr + dst, k)
                    tl.store(v_cache_ptr + dst, v)
                elif KV_FMT == "nvfp4":
                    row = slot * stride_kv_slot + head * stride_kv_head
                    scale_row = slot * stride_scale_slot + head * stride_scale_head
                    store_fp4_row(k.to(tl.float32), k_cache_ptr + row, k_scale_ptr + scale_row, D)
                    store_fp4_row(v.to(tl.float32), v_cache_ptr + row, v_scale_ptr + scale_row, D)
                else:
                    dst = slot * stride_kv_slot + head * stride_kv_head + dims
                    k_codes, k_scale = _encode_row(k.to(tl.float32), KV_FMT)
                    v_codes, v_scale = _encode_row(v.to(tl.float32), KV_FMT)
                    tl.store(k_cache_ptr + dst, k_codes)
                    tl.store(v_cache_ptr + dst, v_codes)
                    tl.store(k_scale_ptr + slot * stride_scale_slot + head * stride_scale_head, k_scale)
                    tl.store(v_scale_ptr + slot * stride_scale_slot + head * stride_scale_head, v_scale)
        return

    dims = tl.arange(0, INDEX_D)
    heads = tl.arange(0, INDEX_HEADS)
    cos, sin, partner, sign, in_rotary = rope_operands(q_cos_sin, dims, ROTARY_HALF)
    q_weight = tl.load(index_q_norm_ptr + dims).to(tl.float32) + 1.0
    q_weight_partner = tl.load(index_q_norm_ptr + partner).to(tl.float32) + 1.0
    k_weight = tl.load(index_k_norm_ptr + dims).to(tl.float32) + 1.0
    k_weight_partner = tl.load(index_k_norm_ptr + partner).to(tl.float32) + 1.0

    request = tl.load(token_to_req_ptr + t)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_row_start = tl.load(cu_seqlens_ptr + safe_request, mask=valid_request, other=0)
    query_row_end = tl.load(cu_seqlens_ptr + safe_request + 1, mask=valid_request, other=0)
    chunk_start_position = position - (t - query_row_start)
    ring_slot = tl.load(ring_slots_ptr + safe_request, mask=valid_request, other=-1)
    valid_ring_slot = (ring_slot >= 0) & (ring_slot < num_ring_slots)
    valid_row = valid_request & (t >= query_row_start) & (t < query_row_end) & (position >= RATIO - 1)
    if HAS_ROPE_ROWS:
        k_cos_sin = k_rope_ptr + t.to(tl.int64) * (2 * ROTARY_HALF)
    else:
        first_position = tl.where(valid_row, position - RATIO + 1, 0)
        k_cos_sin = cos_sin_ptr + first_position * stride_cos_sin
    k_cos, k_sin, _, _, _ = rope_operands(k_cos_sin, dims, ROTARY_HALF)
    cmp_row = tl.load(cmp_rows_ptr + t).to(tl.int64)
    ring_row = tl.load(ring_rows_ptr + t)
    pdl_wait(USE_PDL)

    q_rows = index_q_ptr + t.to(tl.int64) * stride_index_q_row + heads[:, None] * stride_index_q_head
    x = tl.load(q_rows + dims[None, :]).to(tl.float32)
    x_partner = tl.load(q_rows + partner[None, :]).to(tl.float32)
    q = norm_rope(x, x_partner, q_weight[None, :], q_weight_partner[None, :], cos[None, :], sin[None, :], sign[None, :], in_rotary[None, :], index_eps, INDEX_D, False)
    q_out = q_index_ptr + t.to(tl.int64) * (INDEX_HEADS * INDEX_D) + heads[:, None] * INDEX_D + dims[None, :]
    tl.store(q_out, index_codes(q, INDEX_FP8))

    # A group can span the pending ring (older members) and this forward's raw rows; members are summed in order, as the unfused compress did.
    acc = tl.zeros((INDEX_D,), dtype=tl.float32)
    acc_partner = tl.zeros((INDEX_D,), dtype=tl.float32)
    ring_base = ring_ptr + tl.maximum(ring_slot, 0).to(tl.int64) * stride_ring_slot
    for offset in tl.static_range(RATIO):
        member = position - (RATIO - 1 - offset)
        use_raw = member >= chunk_start_position
        raw_row = query_row_start + member - chunk_start_position
        raw_ok = valid_row & use_raw & (raw_row >= query_row_start) & (raw_row < query_row_end) & (raw_row < num_rows)
        ring_ok = valid_row & ~use_raw & valid_ring_slot
        raw = index_k_ptr + raw_row.to(tl.int64) * stride_index_k_row
        ring = ring_base + (member % RING) * stride_ring_row
        acc += tl.where(use_raw, tl.load(raw + dims, mask=raw_ok, other=0.0).to(tl.float32), tl.load(ring + dims, mask=ring_ok, other=0.0).to(tl.float32))
        acc_partner += tl.where(use_raw, tl.load(raw + partner, mask=raw_ok, other=0.0).to(tl.float32), tl.load(ring + partner, mask=ring_ok, other=0.0).to(tl.float32))
    pooled = (acc / RATIO).to(tl.bfloat16).to(tl.float32)
    pooled_partner = (acc_partner / RATIO).to(tl.bfloat16).to(tl.float32)
    # NOTE: norm the key in the [INDEX_HEADS, INDEX_D] query tile; a 1-D tile sums the squares in another order and moves slab values by 1 ulp
    pooled = tl.broadcast_to(pooled[None, :], (INDEX_HEADS, INDEX_D))
    pooled_partner = tl.broadcast_to(pooled_partner[None, :], (INDEX_HEADS, INDEX_D))
    k = norm_rope(pooled, pooled_partner, k_weight[None, :], k_weight_partner[None, :], k_cos[None, :], k_sin[None, :], sign[None, :], in_rotary[None, :], index_eps, INDEX_D, False)
    tl.store(slab_ptr + cmp_row * stride_slab_row + dims[None, :] + heads[:, None] * 0, index_codes(k, INDEX_FP8), mask=heads[:, None] == 0)

    if STORE_RING:
        if ring_row >= 0:
            row = tl.load(index_k_ptr + t.to(tl.int64) * stride_index_k_row + dims)
            dst = ring_ptr + (ring_row // RING).to(tl.int64) * stride_ring_slot + (ring_row % RING) * stride_ring_row
            tl.store(dst + dims, row)


def qsa_prepare(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    eps: float,
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    index_k_norm_weight: torch.Tensor,
    index_eps: float,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    q_rope: torch.Tensor | None,
    k_rope: torch.Tensor | None,
    out_loc: torch.Tensor,
    token_to_req: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ring_slots: torch.Tensor,
    cmp_rows: torch.Tensor,
    ring_rows: torch.Tensor,
    ring: torch.Tensor,
    slab: torch.Tensor,
    q_index: torch.Tensor,
    ratio: int,
    store_ring: bool,
    kv_format: str,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(q [T, num_q, D], gate [T, num_q * D])`` and write K/V, the index rows and the slab.

    ``qkv`` is the raw ``[q_0 | gate_0 | ... | k | v]`` projection. ``q_rope`` / ``k_rope`` are per-row
    ``[cos | sin]`` (mrope), else rows of ``cos_sin`` at ``positions`` / the group start. ``k_cache`` /
    ``v_cache`` are slot-flat ``[slots, num_kv, elem]``; ``k_scale`` / ``v_scale`` ``[slots, num_kv, groups]``.
    """
    rows = qkv.shape[0]
    head_dim = q_norm_weight.numel()
    index_heads, index_dim = q_index.shape[1:]
    rotary_dim = cos_sin.shape[1]
    assert qkv.shape[1] == 2 * (num_q_heads + num_kv_heads) * head_dim and qkv.stride(1) == 1
    assert head_dim & (head_dim - 1) == 0 and index_dim & (index_dim - 1) == 0 and index_heads & (index_heads - 1) == 0
    assert rotary_dim % 2 == 0 and rotary_dim <= min(head_dim, index_dim) and cos_sin.stride(1) == 1
    assert index_q.shape == (rows, index_heads, index_dim) and index_q.stride(2) == 1
    assert index_k.shape == (rows, index_dim) and index_k.stride(1) == 1
    assert ring.ndim == 3 and ring.shape[1] >= ratio and ring.stride(2) == 1 and slab.stride(1) == 1
    assert q_index.is_contiguous()
    assert (q_rope is None) == (k_rope is None)
    assert kv_format in FUSED_KV_FORMATS, kv_format
    q = qkv.new_empty(rows, num_q_heads, head_dim)
    gate = qkv.new_empty(rows, num_q_heads * head_dim)
    if not rows:
        return q, gate
    assert k_cache.stride(2) == v_cache.stride(2) == 1 and k_cache.stride() == v_cache.stride()
    kv_strides = (k_cache.stride(0), k_cache.stride(1))
    if kv_format == "none":
        k_scale = v_scale = k_cache
        scale_strides = (0, 0)
    else:
        assert k_scale.stride() == v_scale.stride() and k_scale.stride(2) == 1
        scale_strides = (k_scale.stride(0), k_scale.stride(1))
    if q_rope is None:
        q_rope = k_rope = cos_sin
    else:
        assert q_rope.is_contiguous() and k_rope.is_contiguous() and q_rope.shape[1] == rotary_dim
    pdl = pdl_enabled()
    qsa_prepare_kernel[(rows, num_q_heads + 2)](
        qkv, qkv.stride(0), q, gate, q_norm_weight, k_norm_weight, eps,
        k_cache, v_cache, *kv_strides, k_scale, v_scale, *scale_strides,
        out_loc,
        index_q, index_q.stride(0), index_q.stride(1), index_k, index_k.stride(0),
        index_q_norm_weight, index_k_norm_weight, index_eps, q_index,
        slab, slab.stride(0), ring, ring.stride(0), ring.stride(1),
        positions, token_to_req, cu_seqlens, ring_slots, cmp_rows, ring_rows,
        cos_sin, cos_sin.stride(0), q_rope, k_rope,
        rows, ring.shape[0], cu_seqlens.shape[0] - 1,
        NUM_Q=num_q_heads, NUM_KV=num_kv_heads, D=head_dim,
        INDEX_HEADS=index_heads, INDEX_D=index_dim, ROTARY_HALF=rotary_dim // 2,
        RATIO=ratio, RING=ring.shape[1],
        KV_FMT=kv_format,
        INDEX_FP8=q_index.dtype == torch.uint8,
        HAS_ROPE_ROWS=q_rope is not cos_sin,
        STORE_RING=store_ring,
        USE_PDL=pdl,
        num_warps=2,
        **({"launch_pdl": True} if pdl else {}),
    )
    return q, gate


__all__ = ["FUSED_KV_FORMATS", "qsa_prepare"]
