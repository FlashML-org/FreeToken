"""The DSpark draft kernels on Inkling-2-Mini shapes: the feature mixes against fp64 math."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEV = torch.device("cuda")
HIDDEN, TAPS, LAYERS = 2304, 4, 3
EPS = 1e-6


def rms_norm_ref(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    x = x.double()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w.double()


def test_mix_rmsnorm_matches_fp64_and_writes_the_picked_rows():
    """Every layer's mix of every row, and the last mix of the picked rows scattered to their own output rows, in one launch."""
    from freetoken.kernel.triton.dspark import mix_rmsnorm

    torch.manual_seed(0)
    n = 37
    features = torch.randn(n, TAPS * HIDDEN, device=DEV, dtype=torch.bfloat16)
    # unequal taps, so a tap stride or alpha row mixup shows
    features.view(n, TAPS, HIDDEN).mul_(torch.tensor([0.5, 1.0, 2.0, 4.0], device=DEV, dtype=torch.bfloat16)[:, None])
    alpha = torch.softmax(torch.randn(LAYERS + 1, TAPS, device=DEV) * 2, dim=-1).to(torch.bfloat16)
    weight = (1 + 0.5 * torch.randn(LAYERS + 1, HIDDEN, device=DEV)).to(torch.bfloat16)
    pick = torch.tensor([36, 0, 5], device=DEV)
    rows = torch.tensor([2, 0, 7], device=DEV)
    f_rnn = torch.full((9, HIDDEN), -7.0, device=DEV, dtype=torch.bfloat16)

    out = mix_rmsnorm(features, alpha, weight, EPS, LAYERS, pick, f_rnn, rows)

    taps = features.view(n, TAPS, HIDDEN).double()
    mixes = torch.einsum("mt,nth->mnh", alpha.double(), taps)
    ref = rms_norm_ref(mixes[:LAYERS], weight[:LAYERS, None, :])
    torch.testing.assert_close(out.double(), ref, atol=1e-2, rtol=1e-2)
    ref_pick = rms_norm_ref(torch.einsum("t,nth->nh", alpha[LAYERS].double(), taps[pick]), weight[LAYERS])
    torch.testing.assert_close(f_rnn[rows].double(), ref_pick, atol=1e-2, rtol=1e-2)
    untouched = torch.ones(9, dtype=torch.bool, device=DEV)
    untouched[rows] = False
    assert bool((f_rnn[untouched] == -7.0).all())
