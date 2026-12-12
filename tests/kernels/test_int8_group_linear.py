"""INT8_PB_WO linears against an fp64 dequant reference, at every M the streaming kernel takes on RDNA3 / RDNA4 and at the edges where it hands over.

The streaming kernel scales fp32 sums of the exact int8 values, so it only rounds its bf16 output; the other paths round ``w * scale`` to bf16 first."""

from __future__ import annotations

import pytest
import torch

if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("CUDA required", allow_module_level=True)

from freetoken.kernel.triton import int8_group_linear as igl

DEV = "cuda"
BF16_ULP = 2**-7


def make_operands(*shape_x, n, seed=0, row_pad=0, w_row_pad=0, dtype=torch.bfloat16):
    g = torch.Generator(device=DEV).manual_seed(seed)
    *lead, k = shape_x
    x = torch.randn(*lead, k + row_pad, device=DEV, generator=g).to(dtype)[..., :k]
    q = torch.randint(-127, 128, (n, k + w_row_pad), device=DEV, generator=g, dtype=torch.int8)[:, :k]
    s = (torch.rand(n, k // 32, device=DEV, generator=g) * 0.002 + 0.001).bfloat16()
    return x, q, s


def assert_matches(got, x, q, s, bias, streamed):
    w = q.double().view(q.shape[0], -1, 32) * s.double()[:, :, None]
    w = w.view(q.shape)
    ref = x.double() @ w.T
    scale = x.double().abs() @ w.abs().T
    tol = scale * 1e-5 + ref.abs() * BF16_ULP if streamed else scale * BF16_ULP
    if bias is not None:
        # the bias is added to the rounded output and rounded again
        ref = ref + bias.double()
        tol = tol + ref.abs() * BF16_ULP
    assert got.dtype == x.dtype and got.shape == ref.shape
    err = (got.double() - ref).abs()
    assert (err <= tol).all(), (err - tol).max().item()


# N 1000 leaves a partial row block; K 256 crosses gfx1201's minimum K at 6 rows; 9 rows and fp16 go to the other paths
@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 6, 7, 8, 9])
@pytest.mark.parametrize("N,K", [(1000, 1024), (2048, 4096), (520, 256)])
def test_linear_matches_the_reference(M, N, K):
    x, q, s = make_operands(M, K, n=N, seed=M)
    streamed = igl._stream_config(x, q) is not None
    assert_matches(igl.int8_group_linear(x, q, s), x, q, s, None, streamed)


# with 5+ rows a vocab-sized N takes the wide tile
def test_wide_output_matches_the_reference():
    x, q, s = make_operands(5, 512, n=igl._STREAM_WIDE_N + 96)
    streamed = igl._stream_config(x, q) is not None
    assert_matches(igl.int8_group_linear(x, q, s), x, q, s, None, streamed)


# a column slice of x with an odd row stride falls back; a row-padded weight view and leading dims stream
@pytest.mark.parametrize("row_pad,w_row_pad,lead", [(1, 0, (4,)), (32, 64, (2, 3)), (0, 0, (2, 3))])
def test_strided_operands_and_bias(row_pad, w_row_pad, lead):
    x, q, s = make_operands(*lead, 2048, n=768, seed=7, row_pad=row_pad, w_row_pad=w_row_pad)
    bias = torch.randn(768, device=DEV).bfloat16()
    x2 = x.reshape(-1, 2048)
    streamed = igl._stream_config(x2 if x2.stride(1) == 1 else x2.contiguous(), q) is not None
    if row_pad == 1:
        assert not streamed
    got = igl.int8_group_linear(x, q, s, bias).reshape(-1, 768)
    assert_matches(got, x2, q, s, bias, streamed)


def test_fp16_input_takes_the_other_paths():
    x, q, s = make_operands(4, 1024, n=512, dtype=torch.float16)
    assert igl._stream_config(x, q) is None
    assert_matches(igl.int8_group_linear(x, q, s), x, q, s, None, False)
