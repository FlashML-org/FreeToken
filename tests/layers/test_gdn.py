"""The GatedDeltaNet layer against the pure-torch HF reference math (``layers/linear_attn/gdn_reference.py``): a ragged bs=3 prefill (up to 1000 tokens), decode steps and a speculative verify off the carried state, for both GQA head ratios and both output gates."""

from __future__ import annotations

import pytest
import torch

from freetoken.core import Batch, Context, Req, SamplingParams
from freetoken.layers.linear_attn import GatedDeltaNet
from freetoken.layers.linear_attn.gdn_reference import GatedDeltaNetReference, recurrent_gated_delta_rule
from freetoken.models.config import LinearGatedDeltaGroupConfig
from freetoken.utils import torch_dtype

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEV = torch.device("cuda")
HIDDEN, HEAD_DIM, CONV_K, EPS = 256, 128, 4, 1e-6
RTOL = ATOL = 2e-2
# (num_k_heads, num_v_heads) per value:key head ratio; 3:1 is the Qwen3.8-Flash-Next shape.
HEADS = {2: (8, 16), 3: (16, 48)}
K = 3  # drafts per verify step


def _bf(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(DEV, torch.bfloat16)


def _state_dict(ref) -> dict[str, torch.Tensor]:
    """HF's four in_proj matrices fused into the op's single qkv|z|b|a GEMM. A_log / dt_bias
    stay fp32, as the weight loader keeps them."""
    return {
        "in_proj.weight": _bf(torch.cat([ref.in_proj_qkv.weight, ref.in_proj_z.weight,
                                         ref.in_proj_b.weight, ref.in_proj_a.weight], dim=0)),
        "conv1d.weight": _bf(ref.conv1d.weight),
        "dt_bias": ref.dt_bias.detach().to(DEV, torch.float32),
        "A_log": ref.A_log.detach().to(DEV, torch.float32),
        "norm.weight": _bf(ref.norm.weight),
        "out_proj.weight": _bf(ref.out_proj.weight),
    }


def _make_layer(ratio: int, output_gate: str, seed: int = 0):
    """fp32 reference + bf16 kernel op over one set of weights. The op is built on meta under
    the serving dtype, the way the engine builds a model, so load_state_dict's dtype check bites."""
    from freetoken.distributed import set_tp_info, try_get_tp_info

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    num_k, num_v = HEADS[ratio]
    torch.manual_seed(seed)
    ref = GatedDeltaNetReference(
        hidden_size=HIDDEN, num_k_heads=num_k, num_v_heads=num_v, head_k_dim=HEAD_DIM,
        head_v_dim=HEAD_DIM, conv_kernel_size=CONV_K, rms_norm_eps=EPS, output_gate=output_gate,
    ).to(DEV).float().eval()
    with torch.no_grad():
        # HF inits A_log = log(U(0.01, 16)); a zero dt_bias or a unit gate norm would hide sign errors.
        ref.A_log.uniform_(0.01, 16.0).log_()
        ref.dt_bias.uniform_(-1.0, 1.0)
        ref.norm.weight.normal_(1.0, 0.1)
    with torch.device("meta"), torch_dtype(torch.bfloat16):
        op = GatedDeltaNet(
            hidden_size=HIDDEN, num_k_heads=num_k, num_v_heads=num_v, head_k_dim=HEAD_DIM,
            head_v_dim=HEAD_DIM, conv_kernel_size=CONV_K, rms_norm_eps=EPS, layer_id=0,
            output_gate=output_gate,
        )
    op.load_state_dict(_state_dict(ref))
    return op, ref


def _ctx(monkeypatch, ratio: int, num_slots: int = 8) -> Context:
    import freetoken.core as core
    from freetoken.kvcache.linear_state_pool import LinearStatePool

    num_k, num_v = HEADS[ratio]
    group = LinearGatedDeltaGroupConfig(
        name="linear", layer_ids=(0,), num_key_heads=num_k, num_value_heads=num_v,
        key_head_dim=HEAD_DIM, value_head_dim=HEAD_DIM, conv_kernel_dim=CONV_K,
        output_gate="sigmoid",
    )
    ctx = Context(page_size=64)
    ctx.linear_state_pool = LinearStatePool(group, num_slots, torch.bfloat16, DEV, tp_size=1)
    ctx.linear_state_pool.attach_verify_scratch(num_slots, K + 1)
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)
    return ctx


def _prefill(op, ctx: Context, lengths: list[int], seed: int):
    """One ragged prefill batch, one state slot per request. Returns the per-request hidden
    states, the reqs (for a follow-up decode) and the packed output."""
    torch.manual_seed(seed)
    hidden = [torch.randn(n, HIDDEN, device=DEV, dtype=torch.bfloat16) for n in lengths]
    reqs = [
        Req(input_ids=torch.zeros(n, dtype=torch.int32), table_idx=i + 1, cached_len=0,
            output_len=1, uid=i, sampling_params=SamplingParams(), cache_handle=None)
        for i, n in enumerate(lengths)
    ]
    batch = Batch(reqs=reqs, phase="prefill")
    batch.padded_reqs = reqs
    with ctx.forward_batch(batch):
        out = op.forward(torch.cat(hidden, dim=0))
    return hidden, reqs, out


def _step(op, ctx: Context, reqs, hidden: torch.Tensor, phase: str = "decode", rows: int = 1) -> torch.Tensor:
    batch = Batch(reqs=reqs, phase=phase, rows_per_req=rows)
    batch.padded_reqs = reqs
    with ctx.forward_batch(batch):
        return op.forward(hidden)


@torch.no_grad()
def _ref_out(ref, hidden: torch.Tensor) -> torch.Tensor:
    return ref(hidden.float().unsqueeze(0))[0]


# 3:1 with sigmoid is Qwen3.8-Flash-Next; the sigmoid case also catches a layer that ignores output_gate (the default is silu)
@pytest.mark.parametrize("ratio,output_gate", [(2, "silu"), (3, "sigmoid")])
def test_prefill_decode_and_verify_match_reference(monkeypatch, ratio, output_gate):
    """bs=3 ragged prefill, a decode step, a verify of K+1 rows committed at a different accept count per request, then another decode step.
    Each step is checked against the reference over the request's whole sequence so far, so a state that did not survive a step, or a verify that wrote the live state, shows up in the next one."""
    op, ref = _make_layer(ratio, output_gate, seed=ratio)
    ctx = _ctx(monkeypatch, ratio)
    lengths = [128, 1000, 37]
    seqs, reqs, out = _prefill(op, ctx, lengths, seed=13)

    off = 0
    for h, n in zip(seqs, lengths):
        torch.testing.assert_close(
            out[off:off + n].float(), _ref_out(ref, h), rtol=RTOL, atol=ATOL
        )
        off += n

    nxt = torch.randn(len(lengths), HIDDEN, device=DEV, dtype=torch.bfloat16)
    dec = _step(op, ctx, reqs, nxt)
    seqs = [torch.cat([h, nxt[i:i + 1]]) for i, h in enumerate(seqs)]
    for i, h in enumerate(seqs):
        torch.testing.assert_close(dec[i].float(), _ref_out(ref, h)[-1], rtol=RTOL, atol=ATOL)

    rows = torch.randn(len(lengths), K + 1, HIDDEN, device=DEV, dtype=torch.bfloat16)
    ver = _step(op, ctx, reqs, rows.flatten(0, 1), "verify", K + 1).view(len(lengths), K + 1, -1)
    for i, h in enumerate(seqs):
        want = _ref_out(ref, torch.cat([h, rows[i]]))[-(K + 1):]
        torch.testing.assert_close(ver[i].float(), want, rtol=RTOL, atol=ATOL)
    accepted = [1, 2, K + 1]
    ctx.linear_state_pool.commit_verify([r.table_idx for r in reqs], accepted)
    seqs = [torch.cat([h, rows[i, :n]]) for i, (h, n) in enumerate(zip(seqs, accepted))]

    last = torch.randn(len(lengths), HIDDEN, device=DEV, dtype=torch.bfloat16)
    dec = _step(op, ctx, reqs, last)
    for i, h in enumerate(seqs):
        want = _ref_out(ref, torch.cat([h, last[i:i + 1]]))[-1]
        torch.testing.assert_close(dec[i].float(), want, rtol=RTOL, atol=ATOL)


def test_chunk_prefill_keeps_zero_decay_terms():
    """Tokens with a zero log-decay must keep their full weight in the output and the state, also where the cumsum rounds their difference above 0."""
    from freetoken.kernel.fla import chunk_gated_delta_rule

    T, H = 256, 16
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, T, H, HEAD_DIM, device=DEV, dtype=torch.bfloat16) for _ in range(3))
    beta = torch.rand(1, T, H, device=DEV)
    g = -torch.rand(1, T, H, device=DEV)
    g[:, torch.arange(T, device=DEV) % 3 != 0] = 0.0
    want, want_state = recurrent_gated_delta_rule(q.float(), k.float(), v.float(), g, beta)

    state = torch.zeros(1, H, HEAD_DIM, HEAD_DIM, device=DEV)
    out = chunk_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=beta, initial_state=state,
        initial_state_indices=torch.zeros(1, device=DEV, dtype=torch.int32),
        cu_seqlens=torch.tensor([0, T], device=DEV), use_qk_l2norm_in_kernel=True,
    )[0]
    torch.testing.assert_close(out.float(), want, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(state.transpose(-1, -2), want_state, rtol=RTOL, atol=ATOL)
