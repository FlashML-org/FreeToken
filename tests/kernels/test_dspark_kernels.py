"""The DSpark draft kernels on Inkling-2-Mini shapes: the feature mixes and q/k norm + RoPE against fp64 math, the Markov gate and step logits bit for bit against the torch op sequence they replace."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEV = torch.device("cuda")
HIDDEN, TAPS, LAYERS = 2304, 4, 3
HEADS, KV_HEADS, HEAD_DIM = 24, 8, 128
RANK, VOCAB, SOFTCAP = 256, 201024, 30.0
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


def markov_gate_torch(raw: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The bf16 torch op sequence of the reference's GRU gate, on ``raw`` already rounded to bf16."""
    rnd = lambda t: t.to(torch.bfloat16).float()  # noqa: E731
    gate, cand, out = raw[:, :RANK], raw[:, RANK : 2 * RANK], raw[:, 2 * RANK :]
    gate, cand = rnd(torch.sigmoid(gate)), rnd(torch.tanh(cand))
    new_state = (rnd(gate * state.float()) + rnd(rnd(1.0 - gate) * cand)).to(torch.bfloat16)
    return new_state, torch.tanh(out).to(torch.bfloat16)


def test_markov_gate_is_bitwise_the_torch_sequence():
    from freetoken.kernel.triton.dspark import markov_gate

    torch.manual_seed(0)
    bs, steps = 9, 7
    proj = torch.randn(bs, 3 * RANK, device=DEV) * 3
    context = torch.randn(bs, steps, 3 * RANK, device=DEV) * 3
    inputs = torch.randn(bs, 2 * RANK, device=DEV).to(torch.bfloat16).float()
    state = inputs[:, :RANK].to(torch.bfloat16)
    want_state, want_latent = markov_gate_torch((context[:, 3] + proj).to(torch.bfloat16).float(), state)
    tail = inputs[:, RANK:].clone()

    latent = markov_gate(proj, context[:, 3], inputs[:, :RANK], torch.bfloat16)

    assert torch.equal(latent, want_latent)
    assert torch.equal(inputs[:, :RANK], want_state.float())
    assert torch.equal(inputs[:, RANK:], tail)


def step_logits_torch(base: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    x = (base.float() + bias.float()).to(torch.bfloat16).float()
    return (torch.tanh(x / SOFTCAP) * SOFTCAP).to(torch.bfloat16)


@pytest.fixture(scope="module")
def markov_step():
    torch.manual_seed(0)
    bs, steps = 5, 7
    logits = torch.randn(bs, steps, VOCAB, device=DEV).mul_(8).to(torch.bfloat16)
    # saturated ties in different vocab blocks of row 1, and in one block of row 3: the lowest index must win
    logits[1, 2, [70000, 190001, 150]] = 500.0
    logits[3, 2, [9, 7]] = 500.0
    latent = torch.tanh(torch.randn(bs, RANK, device=DEV)).to(torch.bfloat16)
    fold_weight = (torch.randn(VOCAB, RANK, device=DEV) * 0.1).to(torch.bfloat16)
    fold_bias = torch.randn(VOCAB, device=DEV).to(torch.bfloat16)
    embed = torch.randn(VOCAB + 64, RANK, device=DEV).to(torch.bfloat16)
    return logits[:, 2], latent, fold_weight, fold_bias, embed


def test_markov_logits_is_bitwise_the_torch_sequence(markov_step):
    from freetoken.kernel.triton.dspark import markov_logits

    base, latent, fold_weight, fold_bias, _ = markov_step
    bias = torch.addmm(fold_bias, latent, fold_weight.T)
    assert torch.equal(markov_logits(base, bias, SOFTCAP), step_logits_torch(base, bias))


@pytest.mark.parametrize("fold", [False, True])
def test_markov_argmax_picks_the_first_maximum(markov_step, monkeypatch, fold):
    """Through cuBLAS the bias is bitwise the reference's, so the token is exact; folded into the kernel the bias may move by a bf16 ulp."""
    from freetoken.kernel.triton.dspark import markov
    from freetoken.kernel.triton.dspark import markov_argmax

    monkeypatch.setattr(markov, "fold_in_kernel", lambda weight: fold)
    base, latent, fold_weight, fold_bias, embed = markov_step
    bs = base.shape[0]
    tokens = torch.full((bs, 7), -1, dtype=torch.int64, device=DEV)
    inputs = torch.zeros(bs, 2 * RANK, device=DEV)

    markov_argmax(base, latent, fold_weight, fold_bias, SOFTCAP, tokens[:, 4], embed, inputs)

    ref = step_logits_torch(base, latent.double().matmul(fold_weight.double().T).add(fold_bias.double()).to(torch.bfloat16)).float()
    got = tokens[:, 4]
    assert got[1] == 150 and got[3] == 7
    if fold:
        gap = ref.max(-1).values - ref.gather(1, got[:, None]).squeeze(1)
        assert bool((gap <= 0.125).all()), gap
    else:
        assert torch.equal(got, step_logits_torch(base, torch.addmm(fold_bias, latent, fold_weight.T)).argmax(-1))
    assert bool((tokens[:, [0, 1, 2, 3, 5, 6]] == -1).all())
    assert torch.equal(inputs[:, RANK:], embed[got].float())
    assert bool((inputs[:, :RANK] == 0).all())
