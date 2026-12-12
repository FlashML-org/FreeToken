"""INT8_PB_WO linears against an fp64 dequant reference, over the rows the RDNA3 / RDNA4 streaming kernel takes and the ones it hands back."""

from __future__ import annotations

import pytest
import torch

if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("CUDA required", allow_module_level=True)

from freetoken.kernel.triton import int8_group_linear as igl

DEV = "cuda"


def check(x, q, s):
    w = (q.double().view(q.shape[0], -1, 32) * s.double()[:, :, None]).view(q.shape)
    ref = x.double() @ w.T
    scale = x.double().abs() @ w.abs().T
    half_ulp = 2**-8 if x.dtype == torch.bfloat16 else 2**-11
    if igl._stream_config(x, q) is not None:
        # fp32 sums of exact products, one rounding of the output
        tol = scale * 1e-5 + ref.abs() * half_ulp
    else:
        # w * scale rounded to x's dtype (truncated in ROCm's bf16 product: a full ulp), then the output
        tol = scale * 2 * half_ulp + ref.abs() * half_ulp
    err = (igl.int8_group_linear(x, q, s).double() - ref).abs()
    assert (err <= tol).all(), (err - tol).max().item()


def operands(M, N, K, row_pad=0, w_row_pad=0, dtype=torch.bfloat16):
    g = torch.Generator(device=DEV).manual_seed(M)
    x = torch.randn(M, K + row_pad, device=DEV, generator=g).to(dtype)[:, :K]
    q = torch.randint(-128, 128, (N, K + w_row_pad), device=DEV, generator=g, dtype=torch.int8)[:, :K]
    s = (torch.rand(N, K // 32, device=DEV, generator=g) * 0.002 + 0.001).bfloat16()
    return x, q, s


# 521 and 65601 leave a partial row block, K 256 crosses gfx1201's K limit, N 65601 takes the wide tile from 5 rows; 9 rows go back to main's paths
@pytest.mark.parametrize("M", range(1, 10))
@pytest.mark.parametrize("N,K", [(1000, 2048), (521, 256), (65601, 512)])
def test_matches_the_dequant_reference(M, N, K):
    check(*operands(M, N, K))


# x and weight row strides other than K; an odd x stride and fp16 x go back to main's paths
@pytest.mark.parametrize("row_pad,w_row_pad,dtype", [(2, 64, torch.bfloat16), (1, 0, torch.bfloat16), (0, 0, torch.float16)])
def test_strided_and_fallback_inputs_match_the_dequant_reference(row_pad, w_row_pad, dtype):
    check(*operands(4, 777, 2048, row_pad, w_row_pad, dtype))
