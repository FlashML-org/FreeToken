"""e2m1 (fp4) and e4m3 encode / decode helpers shared by the DeepSeek-V4 row formats and the nvfp4 KV format."""

from __future__ import annotations

import triton
import triton.language as tl

from freetoken.kernel.triton.e4m3_compat import e4m3_f32_to_u8, e4m3_native_cx, f32_to_e4m3, round_e4m3


@triton.jit
def round_fp4(x):
    """Round to nearest float4_e2m1fn value in {0,.5,1,1.5,2,3,4,6} (signed), in FP32.

    Matches the hardware ``float4_e2m1fn`` cast: round-to-nearest, ties-to-even on the
    grid magnitudes. Even-magnitude grid points are {0, 1.0, 2.0, 4.0} (even mantissa
    bit), so the odd-magnitude midpoints (0.75, 1.75, 3.5) round UP to the even neighbor
    while the even-magnitude midpoints (0.25, 1.25, 2.5, 5.0) round toward the even one.
    Verified against the tilelang reference fp4 cast (probe: 0.75->1, 1.75->2, 3.5->4)."""
    sign = tl.where(x < 0, -1.0, 1.0)
    a = tl.abs(x)
    r = tl.where(
        a <= 0.25, 0.0,          # 0.25 tie -> 0.0 (even)
        tl.where(a < 0.75, 0.5,  # 0.75 tie -> 1.0 (even)
        tl.where(a <= 1.25, 1.0, # 1.25 tie -> 1.0 (even)
        tl.where(a < 1.75, 1.5,  # 1.75 tie -> 2.0 (even)
        tl.where(a <= 2.5, 2.0,  # 2.5 tie -> 2.0 (even)
        tl.where(a < 3.5, 3.0,   # 3.5 tie -> 4.0 (even)
        tl.where(a <= 5.0, 4.0, 6.0)))))))
    return sign * r


@triton.jit
def fp4_nibble_to_f32(nib):
    """e2m1 code (uint8, 0..15) -> fp32: bit 3 sign, bits 2-1 exponent, bit 0 mantissa;
    codes 0/1 are the subnormals 0 and 0.5, the rest ``(1 + m/2) * 2^(e-1)``."""
    c = (nib & 7).to(tl.int32)
    neg = (nib & 8) != 0
    sub = c.to(tl.float32) * 0.5
    normal = (1.0 + 0.5 * (c & 1).to(tl.float32)) * tl.exp2(((c >> 1) - 1).to(tl.float32))
    mag = tl.where(c < 2, sub, normal)
    return tl.where(neg, -mag, mag)


@triton.jit
def fp4_f32_to_nibble(q):
    """fp32 value already on the e2m1 grid ({0, .5, 1, 1.5, 2, 3, 4, 6}, signed) -> e2m1 code.
    Thresholds sit between grid points, so a value a hair off the grid still maps to its point."""
    a = tl.abs(q)
    c = tl.where(
        a < 1.75,
        tl.where(a < 0.75, tl.where(a < 0.25, 0, 1), tl.where(a < 1.25, 2, 3)),
        tl.where(a < 3.5, tl.where(a < 2.5, 4, 5), tl.where(a < 5.0, 6, 7)),
    )
    return (c + tl.where(q < 0, 8, 0)).to(tl.uint8)


@triton.jit
def e4m3_codes(q):
    """fp32 (|q| <= 448) -> e4m3 bit pattern, RNE."""
    if e4m3_native_cx():
        return f32_to_e4m3(q).to(tl.uint8, bitcast=True)
    else:
        return e4m3_f32_to_u8(round_e4m3(q))


@triton.jit
def e4m3_round(q):
    """fp32 -> nearest e4m3 value, as fp32."""
    if e4m3_native_cx():
        return f32_to_e4m3(q).to(tl.float32)
    else:
        return round_e4m3(q)


@triton.jit
def fp4_e4m3_scale(amax):
    """Per-group scale of the e4m3-scaled fp4 format: ``e4m3(clamp(amax / 6, 2^-9, 448))``, as fp32."""
    amax = tl.maximum(amax, 6.0 * (2.0 ** -9))
    if e4m3_native_cx():
        s = amax * (1.0 / 6.0)
    else:
        # Round before the emulated magic-add; fusing it changes subnormal ties.
        s = tl.math.div_rn(amax, 6.0)
    return e4m3_round(tl.minimum(s, 448.0))


@triton.jit
def fp4_pack_pairs(xe, xo, s):
    """Even / odd channels ``[groups, n]`` scaled by ``s [groups]`` -> e2m1 bytes, even channel in the low nibble."""
    # IEEE division: the reference's CUDA ``x / s`` is correctly rounded, and with an e4m3
    # (non power-of-two) scale triton's default approximate div would land a hair off the
    # e2m1 midpoints and flip their round-to-even
    qe = fp4_f32_to_nibble(round_fp4(tl.clamp(tl.math.div_rn(xe, s[:, None]), -6.0, 6.0)))
    qo = fp4_f32_to_nibble(round_fp4(tl.clamp(tl.math.div_rn(xo, s[:, None]), -6.0, 6.0)))
    return qe | (qo << 4)


__all__ = [
    "e4m3_codes",
    "e4m3_round",
    "fp4_e4m3_scale",
    "fp4_f32_to_nibble",
    "fp4_nibble_to_f32",
    "fp4_pack_pairs",
    "round_fp4",
]
