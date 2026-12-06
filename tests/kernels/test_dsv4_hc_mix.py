"""DeepSeek-V4 hyper-connection mixes: the split-K ``hc_mix`` matches the fp32 ``F.linear * rsqrt`` it replaces in decode."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _reference(x, fn, eps):
    xd = x.double()
    return (xd @ fn.double().T) * torch.rsqrt(xd.square().mean(-1, keepdim=True) + eps)


@pytest.mark.parametrize("rows", [1, 3, 8, 64])
@pytest.mark.parametrize("n", [24, 4])  # Block mixes (2+hc)*hc; head mixes hc
def test_hc_mix_matches_fp32_reference(rows, n):
    from freetoken.kernel.triton.dsv4.hc import hc_mix

    g = torch.Generator(device="cpu").manual_seed(rows * 100 + n)
    x = (torch.randn(rows, 4 * 4096, generator=g) * 3).cuda()
    fn = (torch.randn(n, 4 * 4096, generator=g) * 0.01).cuda()
    got = hc_mix(x, fn, 1e-6)
    want = _reference(x, fn, 1e-6)
    torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-5 * float(want.abs().max()))
    # fixed-order reduction: bit-identical across calls
    assert torch.equal(got, hc_mix(x, fn, 1e-6))


def test_model_mix_uses_hc_mix_for_decode_rows_and_blas_for_prefill():
    from freetoken.models.deepseek_v4.model import _mix

    g = torch.Generator(device="cpu").manual_seed(0)
    fn = (torch.randn(24, 16384, generator=g) * 0.01).cuda()
    for shape in [(8, 1, 16384), (1, 300, 16384)]:  # decode [B,1,K]; prefill [1,T,K] -> F.linear path
        x = torch.randn(*shape, generator=g).cuda()
        want = F.linear(x, fn) * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        got = _mix(x, fn, 1e-6)
        assert got.shape == (*shape[:2], 24)
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4 * float(want.abs().max()))
