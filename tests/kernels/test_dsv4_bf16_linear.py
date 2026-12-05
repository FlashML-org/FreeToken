"""DeepSeek-V4 ``bf16_linear_fp32``: the GEMV path (decode batches) matches fp32 ``F.linear`` on the bf16 weight."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("lead", [(1,), (1, 1), (3,), (8, 1), (16,), (17,)])  # 17 rows: the F.linear fallback
@pytest.mark.parametrize("n", [256, 1024, 5])
def test_bf16_linear_fp32_matches_fp32_linear(lead, n):
    from freetoken.kernel.triton.dsv4.bf16_linear import bf16_linear_fp32

    g = torch.Generator(device="cpu").manual_seed(n)
    x = torch.randn(*lead, 4096, generator=g).to(torch.bfloat16).cuda()
    w = (torch.randn(n, 4096, generator=g) * 0.02).to(torch.bfloat16).cuda()
    got = bf16_linear_fp32(x, w)
    want = F.linear(x.double(), w.double())
    assert got.dtype == torch.float32 and got.shape == (*lead, n)
    torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-5 * float(want.abs().max()))


def test_bf16_linear_fp32_reads_strided_rows():
    from freetoken.kernel.triton.dsv4.bf16_linear import bf16_linear_fp32

    x = torch.randn(4, 2, 4096, device="cuda").to(torch.bfloat16)[:, 0]  # row stride 8192
    w = torch.randn(64, 4096, device="cuda").to(torch.bfloat16)
    torch.testing.assert_close(bf16_linear_fp32(x, w), F.linear(x.float(), w.float()), rtol=1e-5, atol=1e-3)
