"""Check shared-expert bank layout and compare ninth-route decode against a real extra bank slot."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import freetoken.layers.moe as moe_layers
import freetoken.models.qwen3_5_moe.moe as qmoe
from freetoken.layers.moe import MoELayer
from freetoken.layers.quantization.linear.nvfp4 import TritonNvfp4LinearKernel
from freetoken.layers.quantization.linear.unquantized import TorchLinearKernel
from freetoken.layers.quantization.moe.base import ExpertView
from freetoken.layers.quantization.moe.nvfp4 import TritonNvfp4MoEKernel

E, TOPK, H, MI = 256, 8, 2048, 512
ROLES = ("gate_up", "gate_up_scale", "gate_up_global", "down", "down_scale", "down_global")
FP8 = torch.float8_e4m3fn


def _ctx(prefill: bool):
    return SimpleNamespace(batch=SimpleNamespace(is_prefill=prefill))


def _row_major(n, k, gen, device="cpu", glob=1.0):
    """One NVFP4 projection [n, k] in the bank's row-major layout: codes, block scales, per-row globals."""
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=gen)
    scale = (torch.rand(n, k // 16, generator=gen) * 1.5 + 0.25).to(FP8)
    row_global = (torch.rand(n, generator=gen) + 0.5) * glob
    return packed.to(device), scale.to(device), row_global.to(device)


def _resident_linear(packed, scale, row_global, out_features, in_features):
    """The projection as TritonNvfp4LinearKernel keeps it: K-major words and scales (nvfp4_transpose_resident)."""
    return SimpleNamespace(weight=packed.view(torch.int32).t().contiguous(), weight_scale=scale.t().contiguous(),
                           weight_global=row_global, out_features=out_features, in_features=in_features, _tp_size=1,
                           quant_method=SimpleNamespace(kernel=object.__new__(TritonNvfp4LinearKernel)))


def _experts(banks):
    layer = object.__new__(MoELayer)
    kernel = TritonNvfp4MoEKernel()
    layer.quant_method = SimpleNamespace(
        kernel=kernel,
        resident_view=lambda lyr: ExpertView(banks, n=E),
        apply=lambda x, w, i, view, *, layer, is_prefill: kernel.apply(layer, x, w, i, view, is_prefill=is_prefill),
    )
    layer._expert_banks = banks
    layer.num_experts, layer.top_k, layer.renormalize = E, TOPK, True
    layer.tp_size, layer.activation, layer.apply_router_weight_on_input = 1, "silu", False
    layer.alpha, layer.limit = 1.0, None
    return layer


def _moe(device, seed, glob):
    """A Qwen3_5MoE with resident NVFP4 experts and shared expert, a bf16 router and gate, built without a model."""
    gen = torch.Generator().manual_seed(seed)
    bank_gate_up = [_row_major(2 * MI, H, gen, device, glob) for _ in range(E)]
    bank_down = [_row_major(H, MI, gen, device, glob) for _ in range(E)]
    banks = {
        role: torch.stack([projection[i] for projection in parts])
        for parts, names in ((bank_gate_up, ROLES[:3]), (bank_down, ROLES[3:]))
        for i, role in enumerate(names)
    }
    moe = object.__new__(qmoe.Qwen3_5MoE)
    moe.experts = _experts(banks)
    router = (torch.randn(E, H, generator=gen) * 0.02).to(device, torch.bfloat16)
    gate_w = (torch.randn(1, H, generator=gen) * 0.05).to(device, torch.bfloat16)
    moe.gate = SimpleNamespace(weight=router, bias=None, quant_method=SimpleNamespace(kernel=TorchLinearKernel()))
    moe.shared_expert_gate = SimpleNamespace(weight=gate_w, bias=None, quant_method=SimpleNamespace(kernel=TorchLinearKernel()),
                                             forward=lambda x: torch.nn.functional.linear(x, gate_w))
    moe.shared_expert = SimpleNamespace(gate_up_proj=_resident_linear(*_row_major(2 * MI, H, gen, device, glob), 2 * MI, H),
                                        down_proj=_resident_linear(*_row_major(H, MI, gen, device, glob), H, MI))
    moe._router_weight = False
    moe._shared_route = False
    return moe


@pytest.fixture(autouse=True)
def switched_on(monkeypatch):
    """Both switches are opt-in; these tests check the path they turn on."""
    monkeypatch.setattr(qmoe, "_ROUTER_FOLD", True)
    monkeypatch.setattr(qmoe, "_SHARED_ROUTE", True)


@pytest.fixture
def decode(monkeypatch):
    state = {"prefill": False}
    monkeypatch.setattr(qmoe, "get_global_ctx", lambda: _ctx(state["prefill"]))
    monkeypatch.setattr(moe_layers, "get_global_ctx", lambda: _ctx(state["prefill"]))
    return state


def test_shared_expert_bank_slot_undoes_the_resident_transpose():
    gen = torch.Generator().manual_seed(3)
    gate_up, down = _row_major(2 * MI, H, gen), _row_major(H, MI, gen)
    route = qmoe.shared_expert_bank_slot(_resident_linear(*gate_up, 2 * MI, H), _resident_linear(*down, H, MI))
    for role, want in zip(ROLES, (*gate_up, *down)):
        assert route[role].dtype == want.dtype and route[role].is_contiguous()
        assert torch.equal(route[role].view(torch.uint8), want.contiguous().view(torch.uint8)), role


# --------------------------------------------------------------------------- the MoE block on CUDA


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("rows", [1, 2, 6])
def test_shared_route_block_output_is_the_shared_expert_as_one_more_slot_of_the_bank(decode, rows):
    """The MoE block of a decode step through the ninth route against the same routes with the shared expert copied
    into one more slot of the experts' bank and the last ids naming it: the eight routed ids and weights unchanged, the
    output bit for bit equal, finite, and not the routed experts alone."""
    from freetoken.kernel.triton.moe_router import router_gemv_topk_softmax

    moe = _moe(torch.device("cuda"), seed=rows, glob=1.0 / 64)
    gen = torch.Generator(device="cuda").manual_seed(100 + rows)
    x = torch.randn(rows, H, generator=gen, device="cuda").to(torch.bfloat16)

    on = moe.forward(x.clone())
    assert isinstance(moe._shared_route, dict), "the step did not take the ninth route"

    w8, i8 = router_gemv_topk_softmax(x, moe.gate.weight, TOPK, True)
    w9, i9 = router_gemv_topk_softmax(x, moe.gate.weight, TOPK, True, shared_gate=moe.shared_expert_gate.weight)
    assert torch.equal(i9[:, :TOPK], i8) and torch.equal(w9[:, :TOPK].contiguous().view(torch.int32), w8.view(torch.int32))

    banks = moe.experts._expert_banks
    one_more = {role: torch.cat([banks[role], moe._shared_route[role][None]]).contiguous() for role in ROLES}
    ids = i9.clone()
    ids[:, TOPK] = E
    ref = _experts(one_more).routed_forward(x.clone(), w9.contiguous(), ids.contiguous())
    routed = moe.experts.routed_forward(x.clone(), w8, i8.clone())
    assert on.isfinite().all()
    assert torch.equal(on.view(torch.int16), ref.view(torch.int16))
    # the shared expert is in the output: the routed experts alone differ from it
    assert not torch.equal(on.view(torch.int16), routed.view(torch.int16))


@cuda
@pytest.mark.parametrize("rows", [1, 6])
def test_shared_route_block_replays_in_a_cuda_graph(decode, rows):
    """Built at the eager step before the capture, as the graph runner runs one; every replay routes its own input."""
    moe = _moe(torch.device("cuda"), seed=40 + rows, glob=1.0 / 64)
    gen = torch.Generator(device="cuda").manual_seed(41)
    x = torch.randn(rows, H, generator=gen, device="cuda").to(torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        moe.forward(x)
    torch.cuda.current_stream().wait_stream(stream)
    assert isinstance(moe._shared_route, dict)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = moe.forward(x)
    for _ in range(3):
        x.copy_(torch.randn(x.shape, generator=gen, device="cuda").to(torch.bfloat16))
        graph.replay()
        ref = moe.forward(x.clone())
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
