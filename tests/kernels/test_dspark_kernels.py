"""The DSpark draft kernels on Inkling-2-Mini shapes: the feature mixes and q/k norm + RoPE against fp64 math."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEV = torch.device("cuda")
HIDDEN, TAPS, LAYERS = 2304, 4, 3
HEADS, KV_HEADS, HEAD_DIM = 24, 8, 128
EPS = 1e-6


def rms_norm_ref(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    x = x.double()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w.double()


def cos_sin_table(max_pos: int) -> torch.Tensor:
    inv_freq = 1.0 / (1e6 ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float, device=DEV) / HEAD_DIM))
    freqs = torch.arange(max_pos, dtype=torch.float, device=DEV)[:, None] * inv_freq[None, :]
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1)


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


@pytest.mark.parametrize("num_q_heads", [HEADS, 0])
def test_norm_rope_matches_fp64_in_place(num_q_heads):
    """q and k heads normed with their own weights and rotated at their own positions; the v heads after them stay as they were."""
    from freetoken.kernel.triton.dspark import norm_rope_

    torch.manual_seed(0)
    n = 13
    heads = num_q_heads + 2 * KV_HEADS
    x = torch.randn(n, heads * HEAD_DIM, device=DEV, dtype=torch.bfloat16) * 3
    positions = torch.randint(0, 5000, (n,), device=DEV, dtype=torch.int32)
    cos_sin = cos_sin_table(5000)
    q_weight = (1 + 0.5 * torch.randn(HEAD_DIM, device=DEV)).to(torch.bfloat16)
    k_weight = (1 + 0.5 * torch.randn(HEAD_DIM, device=DEV)).to(torch.bfloat16)
    before = x.clone()

    norm_rope_(x, positions, cos_sin, q_weight if num_q_heads else None, k_weight, num_q_heads, KV_HEADS, EPS)

    h = before.view(n, heads, HEAD_DIM)
    normed = torch.cat([rms_norm_ref(h[:, :num_q_heads], q_weight), rms_norm_ref(h[:, num_q_heads : num_q_heads + KV_HEADS], k_weight)], dim=1)
    half = HEAD_DIM // 2
    angle = positions.double()[:, None] * (1.0 / (1e6 ** (torch.arange(0, HEAD_DIM, 2, device=DEV).double() / HEAD_DIM)))[None, :]
    cos, sin = angle.cos()[:, None], angle.sin()[:, None]
    x1, x2 = normed[..., :half], normed[..., half:]
    ref = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    got = x.view(n, heads, HEAD_DIM)
    torch.testing.assert_close(got[:, : num_q_heads + KV_HEADS].double(), ref, atol=2e-2, rtol=1e-2)
    assert torch.equal(got[:, num_q_heads + KV_HEADS :], h[:, num_q_heads + KV_HEADS :])
