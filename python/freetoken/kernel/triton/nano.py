"""Row-local Nano reductions with a fixed FP32 reduction tree for decode and verify."""
import torch
import triton
import triton.language as tl


@triton.jit
def _residual_write(X, U, Retain, Write, Y, sx, sc, su, H: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    update = tl.load(U + row * su + col).to(tl.float32)
    for i in tl.static_range(3):
        stream = tl.load(X + row * sx + i * sc + col).to(tl.float32)
        r = tl.load(Retain + i)
        w = tl.load(Write + i)
        tl.store(Y + (row * 3 + i) * H + col, stream * r + update * w)


def nano_residual_write(streams, update, retention, write):
    # The first layer has a zero stream stride (expanded embeddings).
    # Preserve the two rounded FP32 products before the sum.
    t, n, h = streams.shape
    assert n == 3 and h % 256 == 0 and update.shape == (t, h)
    assert streams.stride(-1) == update.stride(-1) == 1
    out = streams.new_empty((t, n, h), dtype=torch.float32)
    _residual_write[(t, h // 256)](
        streams, update, retention, write, out, streams.stride(0), streams.stride(1),
        update.stride(0), h, 256, enable_fp_fusion=False,
    )
    return out


@triton.jit
def _norm(X, W, Out, stride, eps: tl.constexpr, H: tl.constexpr, HEADS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * stride + col, col < H, other=0.).to(tl.float32)
    w = tl.load(W + (row % HEADS) * H + col, col < H, other=0.).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, 0) / H + eps)
    tl.store(Out + row * H + col, x * scale * w, col < H)


def nano_rms(x, weight, eps):
    h = x.size(-1)
    assert x.stride(-1) == 1 and weight.is_contiguous() and weight.size(-1) == h
    rows = x.view(-1, h)
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    _norm[(len(rows),)](rows, weight, out, rows.stride(0), eps, h, weight.numel() // h,
                        triton.next_power_of_2(h), num_warps=4)
    return out


@triton.jit
def _weighted_sum(X, W, Out, K: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for i in tl.static_range(K):
        scale = tl.load(W + row * K + i).to(tl.float32)
        x = tl.load(X + (row * K + i) * H + col, col < H, other=0.).to(tl.float32)
        acc += x * scale
    tl.store(Out + row * H + col, acc, col < H)


def nano_weighted_sum(x, weights):
    t, k, h = x.shape
    out = x.new_empty((t, h), dtype=torch.float32)
    _weighted_sum[(t, triton.cdiv(h, 128))](x.contiguous(), weights.contiguous(), out, k, h, 128)
    return out
