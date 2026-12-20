from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language import target_info

from freetoken.kernel.triton.e4m3_compat import (
    e4m3_f32_to_u8,
    e4m3_native_cx,
    e4m3_u8_to_f32,
    f32_to_e4m3,
    round_e4m3,
)
from freetoken.kernel.triton.fp4_codec import e4m3_codes, fp4_e4m3_scale, fp4_nibble_to_f32, fp4_pack_pairs
from freetoken.kvcache.format import FP4_E4M3_B16, KVFormat


@triton.jit
def _kv_tile_gfx12_bf16(ptrs, mask, TRANSPOSE: tl.constexpr):
    # Force VOP3 (e64): LLVM's word-0 packed intrinsic selects an invalid VOP1 on gfx12.
    # Recheck plain FP8 casts when upgrading Triton (triton-lang/triton#11809).
    codes = tl.load(ptrs, mask=mask, other=0, cache_modifier=".cg")
    lo = tl.inline_asm_elementwise(
        "v_cvt_pk_f32_fp8_e64 $0, $1 op_sel:[0,0]", "=v,v", [codes],
        dtype=tl.uint64, is_pure=True, pack=1)
    hi = tl.inline_asm_elementwise(
        "v_cvt_pk_f32_fp8_e64 $0, $1 op_sel:[1,0]", "=v,v", [codes],
        dtype=tl.uint64, is_pure=True, pack=1)
    # Every finite E4M3FN value is exactly representable in BF16.
    a = (lo >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    b = (lo >> 48).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    c = (hi >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    d = (hi >> 48).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    if TRANSPOSE:
        a, b, c, d = tl.trans(a), tl.trans(b), tl.trans(c), tl.trans(d)
    values = tl.interleave(tl.interleave(a, c), tl.interleave(b, d))
    if TRANSPOSE:
        values = tl.trans(values)
    return values


@triton.jit
def _kv_tile_gfx11_f16(ptrs, mask):
    """E4M3FN codes as fp16 holding ``value / 256``, exact for every finite code; ``kv_row_scale(F16=True)`` restores the 256."""
    codes = tl.load(ptrs, mask=mask, other=0).to(tl.uint16)
    bits = ((codes & 0x80) << 8) | ((codes & 0x7F) << 7)
    # keep the decode in the load layout: Triton otherwise repeats it for every dot-operand replica
    bits = tl.inline_asm_elementwise("v_mov_b32 $0, $1", "=v,v", [bits], dtype=tl.uint16, is_pure=False, pack=2)
    return bits.to(tl.float16, bitcast=True)


@triton.jit
def kv_tile(ptrs, mask, FMT: tl.constexpr):
    """One K or V tile in the dtype ``tl.dot`` takes."""
    if FMT == "none":
        tile = tl.load(ptrs, mask=mask, other=0.0)
    elif FMT == "fp8_per_token_head":
        codes = tl.load(ptrs, mask=mask, other=0)
        if e4m3_native_cx():
            tile = codes.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        else:
            tile = e4m3_u8_to_f32(codes).to(tl.bfloat16)
    elif FMT == "int8_per_token_head":
        tile = tl.load(ptrs, mask=mask, other=0).to(tl.bfloat16)
    return tile


@triton.jit
def kv_tile_fp4(rows, scale_rows, mask, D: tl.constexpr):
    """nvfp4 (FP4_E4M3_B16) rows as a bf16 ``[T, D]`` tile; ``rows`` / ``scale_rows`` are ``[T, 1]`` code / scale row bases."""
    codes = tl.load(rows + tl.arange(0, D // 2)[None, :], mask=mask[:, None], other=0)
    values = fp4_nibble_to_f32(tl.interleave(codes & 0xF, codes >> 4))
    scale_codes = tl.load(scale_rows + tl.arange(0, D // 16)[None, :], mask=mask[:, None], other=0)
    if e4m3_native_cx():
        scales = scale_codes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    else:
        scales = e4m3_u8_to_f32(scale_codes)
    values = tl.reshape(values, (values.shape[0], D // 16, 16)) * scales[:, :, None]
    return tl.reshape(values, (values.shape[0], D)).to(tl.bfloat16)


@triton.jit
def kv_tile_rows(
    ptr, slots, head, stride_slot, stride_head, row_mask,
    D: tl.constexpr, BLOCK_D: tl.constexpr, TRANSPOSE: tl.constexpr,
):
    """Read four E4M3FN codes per uint32 load and return a BF16 K or V tile."""
    tl.static_assert(D % 4 == 0)
    base = (ptr + head * stride_head).to(tl.pointer_type(tl.uint32))
    row_stride = stride_slot // 4
    dims = tl.arange(0, BLOCK_D // 4)
    if TRANSPOSE:
        ptrs = base + slots[None, :] * row_stride + dims[:, None]
        mask = row_mask[None, :] & (dims[:, None] < D // 4)
    else:
        ptrs = base + slots[:, None] * row_stride + dims[None, :]
        mask = row_mask[:, None] & (dims[None, :] < D // 4)
    return _kv_tile_gfx12_bf16(ptrs, mask, TRANSPOSE)


@triton.jit
def stage_tile(x):
    if target_info.is_hip():
        return x
    # Triton moves a dot operand's conversion back to its load past any side-effect-free op, so every warp would decode the whole tile; this asm stops that
    return tl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=False, pack=1)


@triton.jit
def kv_tile_staged(ptrs, mask, FMT: tl.constexpr):
    """kv_tile for a tile that every warp of the CTA reads in full: on NVIDIA it decodes once per CTA and hands the bf16 tile to the MMA through shared memory; on HIP it is kv_tile."""
    if FMT == "none":
        tile = tl.load(ptrs, mask=mask, other=0.0)
    else:
        codes = tl.load(ptrs, mask=mask, other=0)
        if FMT == "fp8_per_token_head":
            if e4m3_native_cx():
                x = codes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            else:
                x = e4m3_u8_to_f32(codes)
        else:
            x = codes.to(tl.float32)
        tile = stage_tile(x).to(tl.bfloat16)
    return tile


@triton.jit
def kv_row_scale(ptrs, mask, FMT: tl.constexpr, F16: tl.constexpr = False):
    """Row scales of a tile; all ones without row scales, so the caller's multiply folds away. ``F16`` pairs with ``_kv_tile_gfx11_f16``."""
    if FMT == "none" or FMT == "nvfp4":
        scale = tl.full(mask.shape, 1.0, tl.float32)
    else:
        scale = tl.load(ptrs, mask=mask, other=0.0)
        if F16:
            scale = scale * 256.0
    return scale


def kv_scale_args(
    kv_format: KVFormat,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    placeholder: torch.Tensor,
    shape: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Scale pointers and slot strides for a launch; a format without scales never reads them. ``shape`` is ``(slots, heads)`` when the caches are paged."""
    if not kv_format.quantized:
        assert k_cache.is_floating_point() and v_cache.is_floating_point()
        return placeholder, placeholder, 0, 0
    assert k_cache.dtype == v_cache.dtype == kv_format.elem_store_dtype
    assert k_scale.dtype == v_scale.dtype == kv_format.scale_store_dtype
    shape = tuple(k_cache.shape[:2]) if shape is None else shape
    assert tuple(k_scale.shape[:2]) == tuple(v_scale.shape[:2]) == shape
    assert k_scale.stride(1) == v_scale.stride(1) == math.prod(k_scale.shape[2:])
    return k_scale, v_scale, k_scale.stride(0), v_scale.stride(0)


@triton.jit
def encode_row(x, FMT: tl.constexpr):
    """One fp32 row -> per-row scaled fp8 / int8 codes and the row scale."""
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-10)
    if FMT == "fp8_per_token_head":
        scale = amax / 448.0
        q = tl.clamp(x / scale, -448.0, 448.0)
        if e4m3_native_cx():
            codes = f32_to_e4m3(q).to(tl.uint8, bitcast=True)
        else:
            codes = e4m3_f32_to_u8(round_e4m3(q))
    elif FMT == "int8_per_token_head":
        scale = amax / 127.0
        q = x / scale
        # the int8 cast truncates, so round half away from zero first
        codes = tl.clamp(tl.where(q >= 0, q + 0.5, q - 0.5), -128.0, 127.0).to(tl.int8)
    return codes, scale


@triton.jit
def _kv_store_kernel(
    k_src,
    v_src,
    k_dst,
    v_dst,
    k_scale_dst,
    v_scale_dst,
    slots,
    stride_kt,
    stride_vt,
    stride_kd,
    stride_vd,
    stride_ks,
    stride_vs,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    FMT: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slots + token).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    row = head * D + offs

    k_row = tl.load(k_src + token * stride_kt + row, mask=mask, other=0.0).to(tl.float32)
    v_row = tl.load(v_src + token * stride_vt + row, mask=mask, other=0.0).to(tl.float32)
    k_codes, k_scale = encode_row(k_row, FMT)
    v_codes, v_scale = encode_row(v_row, FMT)

    tl.store(k_dst + slot * stride_kd + row, k_codes, mask=mask)
    tl.store(v_dst + slot * stride_vd + row, v_codes, mask=mask)
    tl.store(k_scale_dst + slot * stride_ks + head, k_scale)
    tl.store(v_scale_dst + slot * stride_vs + head, v_scale)


@triton.jit
def store_fp4_pairs(xe, xo, dst, scale_dst):
    """Store the even / odd channels ``[groups, 8]`` of 16-channel groups as nvfp4: e4m3 scale codes ``[groups]`` at ``scale_dst``, e2m1 pairs (even channel in the low nibble) at ``dst``."""
    NG: tl.constexpr = xe.shape[0]
    amax = tl.maximum(tl.max(tl.abs(xe), axis=1), tl.max(tl.abs(xo), axis=1))
    s = fp4_e4m3_scale(amax)
    tl.store(scale_dst + tl.arange(0, NG), e4m3_codes(s))
    tl.store(dst + tl.arange(0, NG * 8), tl.reshape(fp4_pack_pairs(xe, xo, s), [NG * 8]))


@triton.jit
def _store_fp4_row(src, dst, scale_dst, D: tl.constexpr):
    NG: tl.constexpr = D // 16
    offs_h = tl.arange(0, D // 2)
    xe = tl.reshape(tl.load(src + 2 * offs_h).to(tl.float32), [NG, 8])
    xo = tl.reshape(tl.load(src + 2 * offs_h + 1).to(tl.float32), [NG, 8])
    store_fp4_pairs(xe, xo, dst, scale_dst)


@triton.jit
def _kv_store_fp4_kernel(
    k_src,
    v_src,
    k_dst,
    v_dst,
    k_scale_dst,
    v_scale_dst,
    slots,
    stride_kt,
    stride_vt,
    stride_kd,
    stride_vd,
    stride_ks,
    stride_vs,
    D: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slots + token).to(tl.int64)
    _store_fp4_row(k_src + token * stride_kt + head * D, k_dst + slot * stride_kd + head * (D // 2), k_scale_dst + slot * stride_ks + head * (D // 16), D)
    _store_fp4_row(v_src + token * stride_vt + head * D, v_dst + slot * stride_vd + head * (D // 2), v_scale_dst + slot * stride_vs + head * (D // 16), D)


def store_kv_rows(
    fmt: KVFormat,
    k: torch.Tensor,
    v: torch.Tensor,
    out_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    """Quantize ``[tokens, heads * head_dim]`` K and V rows and write codes and scales to the ``out_loc`` slots."""
    tokens = k.shape[0]
    if tokens == 0:
        return
    _, heads, elem_dim = k_cache.shape
    head_dim = k.shape[1] // heads
    assert k.shape == v.shape == (tokens, heads * head_dim) and elem_dim == fmt.elem_dim(head_dim), (k.shape, v.shape, k_cache.shape)
    assert k.stride(1) == v.stride(1) == 1 and k_cache.stride(1) == v_cache.stride(1) == elem_dim
    assert k_cache.dtype == v_cache.dtype == fmt.elem_store_dtype
    assert k_scale.dtype == v_scale.dtype == fmt.scale_store_dtype
    assert k_scale.shape[:2] == k_cache.shape[:2] and v_scale.shape[:2] == v_cache.shape[:2]
    assert k_scale.stride(1) == v_scale.stride(1) == fmt.scale_dim(head_dim)
    if fmt is FP4_E4M3_B16:
        assert head_dim & (head_dim - 1) == 0 and head_dim >= 16, head_dim
        _kv_store_fp4_kernel[(tokens, heads)](
            k,
            v,
            k_cache,
            v_cache,
            k_scale,
            v_scale,
            out_loc,
            k.stride(0),
            v.stride(0),
            k_cache.stride(0),
            v_cache.stride(0),
            k_scale.stride(0),
            v_scale.stride(0),
            D=head_dim,
            num_warps=1,
        )
        return
    _kv_store_kernel[(tokens, heads)](
        k,
        v,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        out_loc,
        k.stride(0),
        v.stride(0),
        k_cache.stride(0),
        v_cache.stride(0),
        k_scale.stride(0),
        v_scale.stride(0),
        D=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        FMT=fmt.name,
        num_warps=1,
    )



@triton.jit
def _latent_store_kernel(
    c_src,
    r_src,
    dst,
    scale_dst,
    slots,
    stride_ct,
    stride_cd,
    stride_rt,
    stride_rd,
    stride_d,
    stride_s,
    D_V: tl.constexpr,
    D_R: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_R: tl.constexpr,
    FMT: tl.constexpr,
):
    token = tl.program_id(0)
    slot = tl.load(slots + token).to(tl.int64)
    offs_v = tl.arange(0, BLOCK_V)
    mask_v = offs_v < D_V
    latent = tl.load(c_src + token * stride_ct + offs_v * stride_cd, mask=mask_v, other=0.0).to(tl.float32)
    codes, scale = encode_row(latent, FMT)
    tl.store(dst + slot * stride_d + offs_v, codes, mask=mask_v)
    tl.store(scale_dst + slot * stride_s, scale)
    if D_R > 0:
        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < D_R
        rope = tl.load(r_src + token * stride_rt + offs_r * stride_rd, mask=mask_r, other=0.0).to(tl.float32)
        codes, scale = encode_row(rope, FMT)
        tl.store(dst + slot * stride_d + D_V + offs_r, codes, mask=mask_r)
        tl.store(scale_dst + slot * stride_s + 1, scale)


def store_latent_rows(
    fmt: KVFormat,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    out_loc: torch.Tensor,
    rows: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    """Quantize MLA latent rows ``c_kv | k_rope`` into the ``[slots, latent_dim]`` pool, each part with its own scale."""
    tokens = c_kv.shape[0]
    if tokens == 0:
        return
    d_v, d_r = c_kv.shape[-1], k_rope.shape[-1]
    assert k_rope.shape[0] == tokens and rows.shape[1] == d_v + d_r and rows.stride(1) == 1
    assert rows.dtype == fmt.elem_store_dtype and scale.dtype == fmt.scale_store_dtype
    assert scale.shape == (rows.shape[0], 2) and scale.stride(1) == 1
    _latent_store_kernel[(tokens,)](
        c_kv,
        k_rope,
        rows,
        scale,
        out_loc,
        c_kv.stride(0),
        c_kv.stride(1),
        k_rope.stride(0),
        k_rope.stride(1),
        rows.stride(0),
        scale.stride(0),
        D_V=d_v,
        D_R=d_r,
        BLOCK_V=triton.next_power_of_2(d_v),
        BLOCK_R=triton.next_power_of_2(max(d_r, 1)),
        FMT=fmt.name,
        num_warps=1,
    )
