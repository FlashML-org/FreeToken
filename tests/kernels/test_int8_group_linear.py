"""INT8_PB_WO linears against an fp64 dequant reference, over the rows the RDNA3 / RDNA4 streaming kernel takes and the ones it hands back."""

from __future__ import annotations

import pytest
import torch

if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("CUDA required", allow_module_level=True)

from freetoken.kernel.triton import int8_group_linear as igl

DEV = "cuda"
BF16_ULP = 2**-7


def check(x, q, s):
    w = (q.double().view(q.shape[0], -1, 32) * s.double()[:, :, None]).view(q.shape)
    ref = x.double() @ w.T
    # the streaming kernel rounds only its output; the other paths round w * scale to bf16 first
    if igl._stream_config(x, q) is not None:
        tol = (x.double().abs() @ w.abs().T) * 1e-5 + ref.abs() * BF16_ULP
    else:
        tol = (x.double().abs() @ w.abs().T) * BF16_ULP
    err = (igl.int8_group_linear(x, q, s).double() - ref).abs()
    assert (err <= tol).all(), (err - tol).max().item()


def operands(M, N, K, row_pad=0, dtype=torch.bfloat16):
    g = torch.Generator(device=DEV).manual_seed(M)
    x = torch.randn(M, K + row_pad, device=DEV, generator=g).to(dtype)[:, :K]
    q = torch.randint(-127, 128, (N, K), device=DEV, generator=g, dtype=torch.int8)
    s = (torch.rand(N, K // 32, device=DEV, generator=g) * 0.002 + 0.001).bfloat16()
    return x, q, s


# N 1000 leaves a partial row block, K 256 crosses gfx1201's K limit, N 65600 takes the wide tile from 5 rows; 9 rows go back to main's paths
@pytest.mark.parametrize("M", range(1, 10))
@pytest.mark.parametrize("N,K", [(1000, 2048), (520, 256), (65600, 512)])
def test_matches_the_dequant_reference(M, N, K):
    check(*operands(M, N, K))


# an odd row stride of x and fp16 x fall back to main's paths
@pytest.mark.parametrize("row_pad,dtype", [(1, torch.bfloat16), (0, torch.float16)])
def test_fallbacks_match_the_dequant_reference(row_pad, dtype):
    x, q, s = operands(4, 768, 2048, row_pad, dtype)
    assert igl._stream_config(x, q) is None
    check(x, q, s)
