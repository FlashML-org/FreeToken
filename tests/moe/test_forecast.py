"""Routing forecaster: the engine's hand-unrolled draft step against train_forecaster.Draft on
random weights, prefill seeding its history from the prompt tail, the bonus held off until R
tokens are routed, per-request and cache resets that keep the captured buffers, the MoE layer
hooks (DSV4's prefill included), the engine's init checks, and the lrfu and prefetch admission
kernels with a forecast bonus against their CPU mirrors and against protected slots."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.moe.offload_cache import OffloadMoeCache

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(autouse=True)
def _trainer_on_path(monkeypatch):
    # the reference is the trainer's own Draft, so the engine is checked against what is trained
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks" / "expert_forecaster"))


def _model(L, E, k, inputs, hid_layers, H, R, W, heads=1):
    """train_forecaster.Draft with every parameter drawn at random, so every input path moves the output."""
    from train_forecaster import Draft

    model = Draft(L, E, k, heads, inputs, hid_layers, H, R, W, H)
    for p in model.parameters():
        nn.init.normal_(p, std=0.1)
    return model


def _expect(model, route, hid, tok, logits):
    """The forecast [L*E] for one token, its heads' probabilities averaged as the engine's step does."""
    y = model(route[None], hid.reshape(1, -1), tok, logits[None])
    return torch.sigmoid(y)[0].reshape(model.H, -1).mean(0)


def _cache(device, L, E, C):
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    return OffloadMoeCache(num_layers=L, num_experts=E, cache_size=C, device=torch.device(device),
                           cache_policy="lrfu", quant_format="bf16", prefill_overlap=False)


@pytest.mark.parametrize("inputs", ["route", "hidden", "hybrid"])
def test_forecaster_step_matches_the_module_reference(tmp_path, inputs):
    from freetoken.moe.forecast import ExpertForecaster

    torch.manual_seed(0)
    L, E, k, R, W, H, V = 3, 8, 2, 4, 16, 12, 20
    hid_layers = [0, 2]
    ref = _model(L, E, k, inputs, hid_layers, H, R, W)
    ckpt = tmp_path / "draft.pt"
    torch.save({"state": ref.state_dict(), "args": {"inputs": inputs, "route_len": R, "hid_layers": hid_layers,
                "width": W, "horizon": 1, "window": 32}}, ckpt)
    cache = _cache("cpu", L, E, 2 * E)
    embed = torch.randn(V, H)
    fc = ExpertForecaster(cache, embed, str(ckpt), beta_tokens=1000.0)
    # three tokens of history recorded through the engine hooks, then a forecast for token id 7
    hist = [torch.randint(0, E, (L, k)) for _ in range(R)]
    hids, lgs = torch.randn(L, H), torch.randn(L, E)
    for t, ids in enumerate(hist):
        for l in range(L):
            fc.record(l, hids[l][None], lgs[l][None], ids[l][None].to(torch.int32))
        if t < R - 1:
            fc.ring.copy_(torch.roll(fc.ring, -1, 0))  # what step() does between tokens
    route = torch.stack(hist)                      # oldest first, like the ring
    expect = _expect(ref, route, hids[hid_layers], embed[7][None], lgs)
    fc.step(torch.tensor([7]))
    got = cache.forecast.float() / (1000.0 * L)
    assert torch.allclose(got, expect.detach(), atol=2.0 / (1000.0 * L)), (got - expect).abs().max()


def test_a_multi_window_forecaster_averages_its_heads(tmp_path):
    from freetoken.moe.forecast import ExpertForecaster

    torch.manual_seed(5)
    L, E, k, R, W, H, V = 3, 8, 2, 4, 16, 12, 20
    hid_layers = [0, 2]
    ref = _model(L, E, k, "hybrid", hid_layers, H, R, W, heads=2)
    ckpt = tmp_path / "draft-w8-16.pt"
    torch.save({"state": ref.state_dict(), "args": {"inputs": "hybrid", "route_len": R, "hid_layers": hid_layers,
                "width": W, "horizon": 2, "window": 16, "windows": [8, 16]}}, ckpt)
    cache = _cache("cpu", L, E, 2 * E)
    embed = torch.randn(V, H)
    fc = ExpertForecaster(cache, embed, str(ckpt), beta_tokens=1000.0)
    hist = [torch.randint(0, E, (L, k)) for _ in range(R)]
    hids, lgs = torch.randn(L, H), torch.randn(L, E)
    for t, ids in enumerate(hist):
        for l in range(L):
            fc.record(l, hids[l][None], lgs[l][None], ids[l][None].to(torch.int32))
        if t < R - 1:
            fc.ring.copy_(torch.roll(fc.ring, -1, 0))
    fc.filled.fill_(R)
    expect = _expect(ref, torch.stack(hist), hids[hid_layers], embed[7][None], lgs)
    fc.step(torch.tensor([7]))
    got = cache.forecast.float() / (1000.0 * L)
    assert torch.allclose(got, expect.detach(), atol=2.0 / (1000.0 * L)), (got - expect).abs().max()


def test_a_multi_window_checkpoint_with_the_wrong_head_count_is_refused(tmp_path):
    from freetoken.moe.forecast import ExpertForecaster

    ref = _model(2, 8, 2, "route", [], 12, 4, 16, heads=2)
    ckpt = tmp_path / "bad.pt"
    torch.save({"state": ref.state_dict(), "args": {"inputs": "route", "route_len": 4, "hid_layers": [],
                "width": 16, "horizon": 2, "window": 16, "windows": [4, 8, 16]}}, ckpt)
    with pytest.raises(ValueError, match="do not match"):
        ExpertForecaster(_cache("cpu", 2, 8, 16), torch.randn(20, 12), str(ckpt), beta_tokens=32.0)


@needs_cuda
def test_lrfu_with_a_forecast_matches_the_cpu_mirror():
    torch.manual_seed(1)
    L, E, C, K = 3, 64, 96, 8
    gpu, ref = _cache("cuda", L, E, C), _cache("cpu", L, E, C)
    gpu.collect_stats = ref.collect_stats = True
    fc = torch.randint(0, 400, (L * E,), dtype=torch.int32)
    gpu.forecast, ref.forecast = fc.cuda(), fc.clone()
    for step in range(150):
        layer = step % L
        if step % 20 == 0:
            fc = torch.randint(0, 400, (L * E,), dtype=torch.int32)
            gpu.forecast.copy_(fc); ref.forecast.copy_(fc)
        ids = torch.randint(0, E, (1, K), dtype=torch.int32)
        g, c = ids.clone().cuda(), ids.clone()
        gpu.ensure_experts(layer, g)
        ref.ensure_experts(layer, c)
        torch.cuda.synchronize()
        assert torch.equal(g.cpu(), c), step
        for name in ("slot_for_id", "id_of_slot", "usage", "expert_freq"):
            assert torch.equal(getattr(gpu, name).cpu(), getattr(ref, name)), (step, name)


def test_a_forecast_bonus_keeps_its_experts_resident():
    L, E, C, K = 2, 16, 16, 4
    cache = _cache("cpu", L, E, C)
    cache.forecast = torch.zeros(L * E, dtype=torch.int32)
    cache.forecast[0:4] = 10_000                          # layer 0 experts 0..3 are expected soon
    cache.ensure_experts(0, torch.tensor([[0, 1, 2, 3]], dtype=torch.int32))
    for rep in range(6):                                  # churn through other experts
        cache.ensure_experts(1, torch.tensor([[4 * rep % E, (4 * rep + 1) % E, (4 * rep + 2) % E, (4 * rep + 3) % E]], dtype=torch.int32))
    assert all(int(cache.slot_for_id[0, e]) >= 0 for e in range(4))


def _draft(tmp_path, inputs, L, E, R, W, H, hid_layers, *, window=32, horizon=1, k=2):
    ref = _model(L, E, k, inputs, hid_layers, H, R, W)
    ckpt = tmp_path / f"draft-{inputs}-w{window}.pt"
    torch.save({"state": ref.state_dict(), "args": {"inputs": inputs, "route_len": R, "hid_layers": hid_layers,
                "width": W, "horizon": horizon, "window": window}}, ckpt)
    return ref, str(ckpt)


def test_a_per_token_checkpoint_is_refused(tmp_path):
    from freetoken.moe.forecast import ExpertForecaster

    _, ckpt = _draft(tmp_path, "route", 2, 8, 4, 16, 12, [], window=0, horizon=1)
    with pytest.raises(ValueError, match="window 0"):
        ExpertForecaster(_cache("cpu", 2, 8, 16), torch.randn(20, 12), ckpt, beta_tokens=32.0)


def test_a_checkpoint_holding_arbitrary_objects_is_not_unpickled(tmp_path):
    import pickle

    from freetoken.moe.forecast import ExpertForecaster

    _, ckpt = _draft(tmp_path, "route", 2, 8, 4, 16, 12, [])
    torch.save({**torch.load(ckpt, weights_only=True), "extra": SimpleNamespace(note="any object")}, ckpt)
    with pytest.raises(pickle.UnpicklingError):
        ExpertForecaster(_cache("cpu", 2, 8, 16), torch.randn(20, 12), ckpt, beta_tokens=32.0)


def test_the_bonus_saturates_instead_of_wrapping(tmp_path):
    from freetoken.moe.forecast import ExpertForecaster

    torch.manual_seed(4)
    L, E, k = 2, 8, 2
    _, ckpt = _draft(tmp_path, "route", L, E, 4, 16, 12, [])
    cache = _cache("cpu", L, E, 2 * E)
    fc = ExpertForecaster(cache, torch.randn(20, 12), ckpt, beta_tokens=1e12)
    for l in range(L):  # R prompt tokens, so the step writes its bonus
        fc.record_prefill(l, 1, torch.randn(4, 12), None, torch.randint(0, E, (4, k), dtype=torch.int32))
    fc.step(torch.tensor([3]))
    assert int(cache.forecast.min()) >= 0 and int(cache.forecast.max()) == 2**31 - 128


def test_prefill_seeds_the_history_the_first_decode_step_reads(tmp_path):
    from freetoken.moe.forecast import ExpertForecaster

    torch.manual_seed(3)
    L, E, k, R, W, H, V = 3, 8, 2, 4, 16, 12, 20
    hid_layers = [0, 2]
    ref, ckpt = _draft(tmp_path, "hybrid", L, E, R, W, H, hid_layers)
    cache = _cache("cpu", L, E, 2 * E)
    embed = torch.randn(V, H)
    fc = ExpertForecaster(cache, embed, ckpt, beta_tokens=1000.0)
    n = 5
    ids = torch.randint(0, E, (L, n, k), dtype=torch.int32)
    hid, lg = torch.randn(L, n, H), torch.randn(L, n, E)
    for lo, hi in ((0, 3), (3, 5)):  # a chunked prompt whose last chunk is shorter than R
        for l in range(L):
            fc.record_prefill(l, 7, hid[l, lo:hi], lg[l, lo:hi], ids[l, lo:hi])
    route = ids[:, -R:].transpose(0, 1).long()  # the prompt's last R tokens, oldest first
    expect = _expect(ref, route, hid[hid_layers, -1], embed[9][None], lg[:, -1])
    fc.step(torch.tensor([9]))
    got = cache.forecast.float() / (1000.0 * L)
    assert torch.allclose(got, expect.detach(), atol=2.0 / (1000.0 * L)), (got - expect).abs().max()


def test_a_new_request_starts_from_zeros_and_cache_reset_clears_everything(tmp_path, monkeypatch):
    from freetoken.moe.forecast import ExpertForecaster

    torch.manual_seed(5)
    L, E, k, R, H = 3, 8, 2, 4, 12
    _, ckpt = _draft(tmp_path, "hybrid", L, E, R, 16, H, [1])
    cache = _cache("cpu", L, E, 2 * E)
    fc = ExpertForecaster(cache, torch.randn(20, H), ckpt, beta_tokens=1000.0)
    cache.forecaster = fc
    for l in range(L):
        fc.record_prefill(l, 1, torch.randn(6, H), torch.randn(6, E), torch.randint(1, E, (6, k), dtype=torch.int32))
    fc.step(torch.tensor([2]))
    assert cache.forecast.any()
    # request 2's prompt is shorter than R: the rows before it are zeros, not request 1's tail
    new = torch.randint(1, E, (L, 2, k), dtype=torch.int32)
    for l in range(L):
        fc.record_prefill(l, 2, torch.randn(2, H), torch.randn(2, E), new[l])
    assert not fc.ring[: R - 2].any() and torch.equal(fc.ring[R - 2:], new.transpose(0, 1).long())
    assert not cache.forecast.any()
    # those zero rows are no routing: the bonus stays off until R of the request's tokens are in,
    # as after a prefix-cache hit that prefills only a long prompt's last tokens
    for t in range(R - 1):
        fc.step(torch.tensor([2]))
        assert bool(cache.forecast.any()) == (t == R - 2), t
        for l in range(L):
            fc.record(l, torch.randn(1, H), torch.randn(1, E), torch.randint(1, E, (1, k), dtype=torch.int32))
    # capture and warm-up end in cache.reset(): nothing they routed survives
    monkeypatch.setattr("freetoken.moe.offload_kernels.reset_cache", lambda cache: None)
    cache.reset()
    assert not (fc.ring.any() or fc.hid_buf.any() or fc.logit_buf.any() or cache.forecast.any() or fc.filled)
    assert fc._uid is None


def test_resets_and_prefill_keep_the_buffers_a_captured_step_reads(tmp_path):
    from freetoken.moe.forecast import ExpertForecaster

    L, E, k, H = 3, 8, 2, 12
    _, ckpt = _draft(tmp_path, "hybrid", L, E, 4, 16, H, [1])
    cache = _cache("cpu", L, E, 2 * E)
    fc = ExpertForecaster(cache, torch.randn(20, H), ckpt, beta_tokens=1000.0)
    for l in range(L):  # the eager decode pass before capture allocates the ring
        fc.record(l, torch.randn(1, H), torch.randn(1, E), torch.randint(0, E, (1, k), dtype=torch.int32))

    def bufs():
        return [t.data_ptr() for t in (fc.ring, fc.filled, fc.hid_buf, fc.logit_buf, cache.forecast)]

    ptrs = bufs()
    fc.step(torch.tensor([3]))
    for uid in (1, 2):
        for l in range(L):
            fc.record_prefill(l, uid, torch.randn(2, H), torch.randn(2, E), torch.randint(0, E, (2, k), dtype=torch.int32))
    fc.reset()
    assert bufs() == ptrs


# The MoE layer hooks


def _layer_with_forecaster(tmp_path, monkeypatch, *, prefill, inputs="hybrid", L=3, E=8, k=2, H=12, uid=4):
    from freetoken.layers.moe import OffloadMoELayer
    from freetoken.layers.quantization import NoQuantConfig
    from freetoken.moe.forecast import ExpertForecaster

    torch.manual_seed(6)
    _, ckpt = _draft(tmp_path, inputs, L, E, 4, 16, H, [0], k=k)
    cache = _cache("cpu", L, E, 2 * E)
    fc = ExpertForecaster(cache, torch.randn(20, H), ckpt, beta_tokens=1000.0)
    cache.forecaster = fc
    layer = OffloadMoELayer(0, E, k, H, 16, quant_config=NoQuantConfig(), prefix="model.layers.0.mlp.experts")
    layer.offload_cache = cache
    batch = SimpleNamespace(is_prefill=prefill, input_ids=torch.tensor([5]), reqs=[SimpleNamespace(uid=uid)])
    monkeypatch.setattr("freetoken.layers.moe.get_global_ctx", lambda: SimpleNamespace(batch=batch))
    return layer, cache, fc


def test_prefill_forward_feeds_the_forecaster_and_drops_the_logits(tmp_path, monkeypatch):
    layer, cache, fc = _layer_with_forecaster(tmp_path, monkeypatch, prefill=True)
    n, k, H, E = 6, 2, 12, 8
    ids = torch.randint(0, E, (n, k), dtype=torch.int32)
    w, hid, lg = torch.rand(n, k), torch.randn(n, H), torch.randn(n, E)
    monkeypatch.setattr("freetoken.layers.moe.fused_topk", lambda **kw: (w, ids.clone()))
    monkeypatch.setattr(layer, "_stream_prefill", lambda h, tw, ti: h)
    layer.prefill_forward(hid, lg)
    assert torch.equal(fc.ring[:, 0], ids[-4:].long())
    assert torch.equal(fc.logit_buf[0], lg[-1]) and torch.equal(fc.hid_buf[0], hid[-1])
    assert layer._router_logits is None
    # routed_forward hands over router logits only when the model passes them
    layer.routed_forward(hid, w, ids.clone(), router_logits=lg)
    with pytest.raises(ValueError, match="--inputs route"):
        layer.routed_forward(hid, w, ids.clone())


def test_decode_forward_steps_and_records_without_keeping_the_logits(tmp_path, monkeypatch):
    layer, cache, fc = _layer_with_forecaster(tmp_path, monkeypatch, prefill=False)
    k, H, E = 2, 12, 8
    for l in range(cache.num_layers):  # R prompt tokens, so the step has a full history to read
        fc.record_prefill(l, 4, torch.randn(4, H), torch.randn(4, E), torch.randint(0, E, (4, k), dtype=torch.int32))
    ids = torch.randint(0, E, (1, k), dtype=torch.int32)
    w, hid, lg = torch.rand(1, k), torch.randn(1, H), torch.randn(1, E)
    monkeypatch.setattr("freetoken.layers.moe.fused_topk", lambda **kw: (w, ids.clone()))
    monkeypatch.setattr(cache, "ensure_experts", lambda layer_id, topk_ids: None)
    monkeypatch.setattr(cache, "copy_missing", lambda: None)
    monkeypatch.setattr(cache, "pool_bank_views", lambda *a: ())
    monkeypatch.setattr(cache, "alphas_for_slots", lambda layer_id: None)
    monkeypatch.setattr(layer, "_expert_gemm", lambda cache, h, *a, **kw: h)
    layer.decode_forward(hid, lg)
    assert cache.forecast.any()  # layer 0 ran the step
    assert torch.equal(fc.ring[-1, 0], ids[0].long()) and torch.equal(fc.logit_buf[0], lg[0])
    assert layer._router_logits is None


def test_dsv4_prefill_observes_each_call_once_with_the_raw_ids(monkeypatch):
    from freetoken.models.deepseek_v4.moe import DSV4OffloadMoELayer

    E, k, H = 16, 2, 12
    cache = _cache("cpu", 1, E, 2 * E)
    args = SimpleNamespace(n_routed_experts=E, n_activated_experts=k, dim=H, moe_inter_dim=16, swiglu_limit=7.0)
    layer = DSV4OffloadMoELayer(0, args)
    layer.offload_cache = cache
    seen = []
    monkeypatch.setattr(layer, "_observe_prefill", lambda h, w, ids: seen.append(ids.clone()))
    monkeypatch.setattr(layer, "_stream_prefill", lambda h, w, ids: h)
    monkeypatch.setattr(cache, "ensure_experts", lambda l, ids: ids.add_(100))  # stands in for the slot rewrite
    monkeypatch.setattr(cache, "copy_missing", lambda: None)
    monkeypatch.setattr(cache, "pool_bank_views", lambda *a: ())
    monkeypatch.setattr(cache, "alphas_for_slots", lambda l: None)
    monkeypatch.setattr(layer, "_expert_gemm", lambda cache, h, *a, **kw: h)
    for n in (3, 8):  # 3 x 2 < 16 takes the slot path, 8 x 2 >= 16 streams the layer
        ids = torch.randint(0, E, (n, k), dtype=torch.int32)
        layer._prefill_routed(torch.randn(n, H), torch.rand(n, k), ids.clone())
        assert len(seen) == 1 and torch.equal(seen.pop(), ids), n


# Engine init


@pytest.mark.parametrize("change,needs", [
    ({"cpu_layer_ids": frozenset({0})}, "GPU offload decode"),
    ({"decode_target": "hybrid"}, "GPU offload decode"),
    ({"tp_size": 2}, "a single GPU"),
    ({"beta": float("inf")}, "--moe-forecast-beta"),
    ({"beta": -1.0}, "--moe-forecast-beta"),
    ({"beta": 2.0**30}, "--moe-forecast-beta"),  # 3 layers x 2**30 steps overflows int32
])
def test_forecaster_init_refuses_what_it_cannot_serve(change, needs):
    from freetoken.engine.engine import Engine

    engine = Engine.__new__(Engine)  # bypass __init__/GPU
    engine.model = SimpleNamespace()
    engine.moe_offload_cache = SimpleNamespace(
        num_layers=3, decode_target=change.get("decode_target", "gpu"),
        cpu_layer_ids=change.get("cpu_layer_ids", frozenset()), forecaster=None,
    )
    config = SimpleNamespace(
        moe_forecaster="unused.pt", moe_cache_policy="lrfu", max_running_req=1,
        tp_info=SimpleNamespace(size=change.get("tp_size", 1)), moe_forecast_beta=change.get("beta", 32.0),
    )
    with pytest.raises(ValueError, match=needs):
        engine._init_routing_forecaster(config)


@pytest.mark.parametrize("beta", [0.0, 32.0, 2.0**31 / 3 - 1])
def test_forecaster_init_accepts_a_servable_config(monkeypatch, beta):
    import freetoken.moe.forecast as forecast
    from freetoken.engine.engine import Engine

    made = []
    monkeypatch.setattr(forecast, "ExpertForecaster", lambda cache, embed, path, b: made.append((embed, path, b)) or "fc")
    embed = torch.randn(20, 12)
    engine = Engine.__new__(Engine)
    engine.model = SimpleNamespace(model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=embed)))
    engine.moe_offload_cache = SimpleNamespace(num_layers=3, decode_target="gpu", cpu_layer_ids=frozenset(), forecaster=None)
    config = SimpleNamespace(moe_forecaster="draft.pt", moe_cache_policy="lrfu", max_running_req=1,
                             tp_info=SimpleNamespace(size=1), moe_forecast_beta=beta)
    engine._init_routing_forecaster(config)
    assert engine.moe_offload_cache.forecaster == "fc"
    assert made[0][0] is embed and made[0][1:] == ("draft.pt", beta)


# Prefetch admission


@needs_cuda
def test_prefetch_admission_with_a_forecast_matches_the_cpu_mirror():
    from freetoken.moe.offload_kernels import prefetch_admit

    torch.manual_seed(2)
    L, E, C, K, KP, B = 3, 64, 96, 8, 12, 3
    gpu, ref = _cache("cuda", L, E, C), _cache("cpu", L, E, C)
    gpu.forecast = torch.zeros(L * E, dtype=torch.int32, device="cuda")
    ref.forecast = torch.zeros(L * E, dtype=torch.int32)
    plans = {dev: (torch.zeros(B, dtype=torch.int32, device=dev), torch.zeros(B, dtype=torch.int32, device=dev),
                   torch.zeros(1, dtype=torch.int64, device=dev)) for dev in ("cuda", "cpu")}
    for step in range(150):
        layer = step % L
        if step % 20 == 0:
            fc = torch.randint(0, 400, (L * E,), dtype=torch.int32)
            if step % 40 == 0:
                fc[torch.randperm(L * E)[: L * E // 4]] = 10**9  # far above any unboosted key
            gpu.forecast.copy_(fc); ref.forecast.copy_(fc)
        ids = torch.randint(0, E, (1, K), dtype=torch.int32)
        g, c = ids.clone().cuda(), ids.clone()
        gpu.ensure_experts(layer, g)
        ref.ensure_experts(layer, c)
        torch.cuda.synchronize()
        assert torch.equal(g.cpu(), c), step
        if layer + 1 >= L:
            continue
        pred = torch.randperm(E)[:KP].to(torch.int32)
        resident = (ref.slot_for_id[layer + 1] >= 0).nonzero().flatten()
        if len(resident) >= 2:
            pred[:2] = resident[torch.randperm(len(resident))[:2]].to(torch.int32)  # already resident: protected
        d, s, n = plans["cuda"]
        prefetch_admit(gpu, layer + 1, pred.cuda(), d, s, n, B, 1)
        d2, s2, n2 = plans["cpu"]
        prefetch_admit(ref, layer + 1, pred, d2, s2, n2, B, 1)
        torch.cuda.synchronize()
        m = int(n.item())
        assert m == int(n2.item()), step
        assert torch.equal(d[:m].cpu(), d2[:m]) and torch.equal(s[:m].cpu(), s2[:m]), step
        for name in ("slot_for_id", "id_of_slot", "usage"):
            assert torch.equal(getattr(gpu, name).cpu(), getattr(ref, name)), (step, name)


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=needs_cuda)])
def test_prefetch_admission_never_takes_a_protected_slot_under_a_saturated_forecast(dev):
    from freetoken.moe.offload_kernels import prefetch_admit

    L, E, B = 2, 16, 3
    cache = _cache(dev, L, E, E)
    cache.forecast = torch.zeros(L * E, dtype=torch.int32, device=dev)
    for layer, ids in ((1, [0, 1, 2, 3]), (1, [4, 5, 6, 7]), (1, [8, 9, 10, 11]), (0, [0, 1, 2, 3])):
        cache.ensure_experts(layer, torch.tensor([ids], dtype=torch.int32, device=dev))  # all 16 slots full
    # the saturated bonus makes every resident expert look needed, so the lowest keys are the
    # ones only protection keeps: layer 0's (routed this step) and layer 1's 4 and 5 (predicted)
    cache.forecast.fill_(2**31 - 128)
    cache.forecast[0:E] = 0
    cache.forecast[E + 4] = cache.forecast[E + 5] = 0
    protected = {int(cache.slot_for_id[0, e]) for e in range(4)} | {int(cache.slot_for_id[1, e]) for e in (4, 5)}
    expect = sorted(int(cache.slot_for_id[1, e]) for e in (0, 1, 2))
    pred = torch.tensor([12, 13, 14, 4, 5, 15], dtype=torch.int32, device=dev)
    dst = torch.zeros(B, dtype=torch.int32, device=dev)
    src = torch.zeros(B, dtype=torch.int32, device=dev)
    num = torch.zeros(1, dtype=torch.int64, device=dev)
    prefetch_admit(cache, 1, pred, dst, src, num, B, 1)
    m = int(num.item())
    assert m == B and not protected & set(dst[:m].tolist())
    # unprotected, the victims would be layer 1's 4 and 5 (key 34) and a layer-0 slot (key 36)
    assert sorted(dst[:m].tolist()) == expect
