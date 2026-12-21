"""Router-reuse expert prefetch: the admission kernel against its CPU mirror, protection until
the target call, and decode with the side-stream copy, eager and under a captured graph.

References: the CPU mirror (bit-identical decisions), and the bytes of the host banks (every
resident slot must hold its owner's row after the step, prefetched or demand-loaded)."""

from __future__ import annotations

import pytest
import torch

from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.moe.offload_cache import OffloadMoeCache
from freetoken.moe.offload_kernels import prefetch_admit

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _cache(device, *, L=3, E=16, C=24, **kw):
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    return OffloadMoeCache(num_layers=L, num_experts=E, cache_size=C, device=torch.device(device),
                           cache_policy="lrfu", quant_format="bf16", prefill_overlap=False, **kw)


_TRACKED = ("slot_for_id", "id_of_slot", "usage", "step", "expert_freq", "layer_calls")


def _same(gpu, ref, where):
    for name in _TRACKED:
        assert torch.equal(getattr(gpu, name).cpu(), getattr(ref, name)), (where, name)


# Admission kernel


@needs_cuda
@pytest.mark.parametrize("E,C,K,KP,B", [(16, 24, 4, 6, 2), (64, 96, 8, 12, 3), (256, 700, 6, 16, 8)])
def test_prefetch_admit_gpu_matches_the_cpu_mirror(E, C, K, KP, B):
    torch.manual_seed(1)
    L = 3
    gpu, ref = _cache("cuda", L=L, E=E, C=C), _cache("cpu", L=L, E=E, C=C)
    plans = {dev: (torch.zeros(B, dtype=torch.int32, device=dev), torch.zeros(B, dtype=torch.int32, device=dev),
                   torch.zeros(1, dtype=torch.int64, device=dev), torch.zeros(1, dtype=torch.int64, device=dev))
             for dev in ("cuda", "cpu")}
    for step in range(120):
        layer = step % L
        ids = torch.randint(0, E, (1, K), dtype=torch.int32)
        g, c = ids.clone().cuda(), ids.clone()
        gpu.ensure_experts(layer, g)
        ref.ensure_experts(layer, c)
        if layer + 1 < L:
            pred = torch.randperm(E)[:KP].to(torch.int32)
            if step % 4 == 1:
                pred[KP // 2:] = pred[0]      # repeats (hash padding, shared experts across tokens)
            elif step % 4 == 3:
                pred[-2:] = -1                # pads
            d, s, n, cnt = plans["cuda"]
            prefetch_admit(gpu, layer + 1, pred.cuda(), d, s, n, B, 1, cnt)
            d2, s2, n2, cnt2 = plans["cpu"]
            prefetch_admit(ref, layer + 1, pred, d2, s2, n2, B, 1, cnt2)
            torch.cuda.synchronize()
            k = int(n.item())
            assert k == int(n2.item()), step
            assert torch.equal(d[:k].cpu(), d2[:k]) and torch.equal(s[:k].cpu(), s2[:k]), step
            assert int(cnt.item()) == int(cnt2.item()), step
        torch.cuda.synchronize()
        assert torch.equal(g.cpu(), c), step
        _same(gpu, ref, step)


def test_prefetched_experts_are_hits_and_survive_the_target_call():
    E, C, K = 16, 16, 4  # 12 residents after the fills, full after the prefetch
    cache = _cache("cpu", L=2, E=E, C=C)
    cache.collect_stats = True
    # fill the cache with layer 0 and layer 1 residents
    for rep in range(3):
        cache.ensure_experts(0, torch.tensor([[0, 1, 2, 3]], dtype=torch.int32))
        cache.ensure_experts(1, torch.tensor([[0, 1, 2, 3]], dtype=torch.int32))
    cache.ensure_experts(0, torch.tensor([[4, 5, 6, 7]], dtype=torch.int32))
    dst, src, num = torch.zeros(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32), torch.zeros(1, dtype=torch.int64)
    prefetch_admit(cache, 1, torch.tensor([9, 10, 11, 12], dtype=torch.int32), dst, src, num, 4, 1)
    assert int(num) == 4 and sorted(src.tolist()) == [9, 10, 11, 12]
    fetched = {int(cache.id_of_slot[s]) for s in dst.tolist()}
    assert fetched == {E + 9, E + 10, E + 11, E + 12}
    # the prefetch never evicted a slot routed by the call it rode on
    assert all(int(cache.slot_for_id[0, e]) >= 0 for e in (4, 5, 6, 7))
    # the target call routes two predicted experts and two new ones: the two are hits, the two
    # misses take victims other than the (still protected) prefetched slots
    before = int(cache.lru_stats[1, 1])
    ids = torch.tensor([[9, 10, 13, 14]], dtype=torch.int32)
    cache.ensure_experts(1, ids)
    assert int(cache.lru_stats[1, 1]) - before == 2
    assert all(int(cache.slot_for_id[1, e]) >= 0 for e in (9, 10, 11, 12, 13, 14))


# Decode with the side stream


def _banks(L, E, dev_pinned=True):
    gen = torch.Generator().manual_seed(7)
    mk = lambda shape: torch.randint(0, 127, shape, generator=gen, dtype=torch.int16).to(torch.bfloat16)
    banks = {"gate_up": [mk((E, 32, 8)) for _ in range(L)], "down": [mk((E, 8, 16)) for _ in range(L)]}
    if dev_pinned:
        banks = {k: [t.pin_memory() for t in v] for k, v in banks.items()}
    return banks


def _check_resident(cache, banks):
    owners = cache.id_of_slot.cpu().tolist()
    for s, fid in enumerate(owners):
        if fid < 0:
            continue
        l, e = divmod(fid, cache.num_experts)
        for name in cache.bank_schema:
            assert torch.equal(cache.bank_caches[name][s].cpu(), banks[name][l][e]), (s, fid, name)


def _identity_prefetcher(cache, KP, B):
    from freetoken.moe.prefetch import RouterPrefetcher, TargetRouter

    # a predictor per layer that reads the next layer's routing straight from a one-hot
    # "hidden state": the test controls exactly what is predicted
    eye = torch.eye(cache.num_experts, dtype=torch.bfloat16, device=cache.device)
    preds = [TargetRouter(weight=eye.clone()) for _ in range(cache.num_layers - 1)] + [None]
    return RouterPrefetcher(cache, preds, candidates=KP, budget=B)


def _step(cache, ids_per_layer, hidden_per_layer):
    for l in range(cache.num_layers):
        ids = ids_per_layer[l]
        cache.ensure_experts(l, ids)
        cache.copy_missing()
        if cache.prefetcher is not None:
            cache.prefetcher.issue(l, hidden_per_layer[l])
            cache.prefetcher.wait(l)


def _one_hot(ids, E, dev):
    h = torch.zeros((1, E), dtype=torch.bfloat16, device=dev)
    h[0, ids.view(-1).long()] = 1.0
    return h


@needs_cuda
def test_eager_decode_with_perfect_prediction_turns_misses_into_prefetches():
    L, E, C, K = 4, 32, 48, 4
    banks = _banks(L, E)
    results = {}
    for mode in ("off", "on"):
        cache = _cache("cuda", L=L, E=E, C=C)
        cache.collect_stats = True
        cache.set_bank_sources(banks)
        if mode == "on":
            cache.prefetcher = _identity_prefetcher(cache, KP=K, B=K)
        gen = torch.Generator().manual_seed(11)
        for step in range(40):
            ids = [torch.randint(0, E, (1, K), generator=gen).to(torch.int32).cuda() for _ in range(L)]
            # the hidden state handed to layer l names layer l+1's experts
            hid = [_one_hot(ids[l + 1], E, "cuda") if l + 1 < L else _one_hot(ids[l], E, "cuda") for l in range(L)]
            _step(cache, [i.clone() for i in ids], hid)
            torch.cuda.synchronize()
            _check_resident(cache, banks)
        stats = cache.lru_stats.cpu()
        results[mode] = (int(stats[:, 1].sum()), int(stats[:, 0].sum()))
        if mode == "on":
            assert cache.prefetcher.issued_total() > 0
    miss_off, act = results["off"]
    miss_on, _ = results["on"]
    # every layer but the first is predicted exactly, so only layer 0 still misses on demand
    assert miss_on < miss_off
    assert miss_on <= miss_off // (L - 1) + K * 2, (miss_on, miss_off)


@needs_cuda
def test_captured_decode_with_prefetch_keeps_every_slot_correct():
    L, E, C, K = 3, 32, 40, 4
    banks = _banks(L, E)
    cache = _cache("cuda", L=L, E=E, C=C)
    cache.set_bank_sources(banks)
    cache.prefetcher = _identity_prefetcher(cache, KP=6, B=3)
    ids_static = [torch.zeros((1, K), dtype=torch.int32, device="cuda") for _ in range(L)]
    hid_static = [torch.zeros((1, E), dtype=torch.bfloat16, device="cuda") for _ in range(L)]
    gen = torch.Generator().manual_seed(5)

    def feed():
        ids = [torch.randint(0, E, (1, K), generator=gen).to(torch.int32) for _ in range(L)]
        for l in range(L):
            ids_static[l].copy_(ids[l])
            src = ids[l + 1] if l + 1 < L else ids[l]
            # predictions are half right: the first two of the next layer's experts plus noise
            noisy = torch.cat([src.view(-1)[:2], torch.randint(0, E, (2,), generator=gen).to(torch.int32)])
            hid_static[l].copy_(_one_hot(noisy, E, "cpu"))
        return ids

    feed()
    _step(cache, ids_static, hid_static)  # eager warm-up compiles every kernel
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _step(cache, ids_static, hid_static)
    for rep in range(25):
        ids = feed()
        graph.replay()
        torch.cuda.synchronize()
        _check_resident(cache, banks)
        # the last layer's routed experts are resident at the slots its ids were rewritten to
        for e, s in zip(ids[L - 1].view(-1).tolist(), ids_static[L - 1].view(-1).tolist()):
            assert int(cache.id_of_slot[s]) == (L - 1) * E + e, (rep, e, s)
    assert cache.prefetcher.issued_total() > 0


def test_offload_decode_joins_the_prefetch_before_the_disk_ring(monkeypatch):
    from types import SimpleNamespace as NS

    from freetoken.layers.moe import OffloadMoELayer
    from freetoken.layers.quantization import NoQuantConfig

    E, k, H = 8, 2, 12
    cache = _cache("cpu", L=3, E=E, C=2 * E)
    layer = OffloadMoELayer(0, E, k, H, 16, quant_config=NoQuantConfig(), prefix="model.layers.0.mlp.experts")
    layer.offload_cache = cache
    log = []
    ids = torch.randint(0, E, (1, k), dtype=torch.int32)
    monkeypatch.setattr("freetoken.layers.moe.fused_topk", lambda **kw: (torch.rand(1, k), ids.clone()))
    monkeypatch.setattr(cache, "ensure_experts", lambda layer_id, topk_ids: log.append("ensure"))
    monkeypatch.setattr(cache, "copy_missing", lambda: log.append("copy_missing"))
    monkeypatch.setattr(cache, "pool_bank_views", lambda *a: ())
    monkeypatch.setattr(cache, "alphas_for_slots", lambda layer_id: None)
    monkeypatch.setattr(layer, "_expert_gemm", lambda cache, h, *a, **kw: log.append("gemm") or h)
    cache.disk_service = NS(ring=lambda l: log.append(("ring", l)))
    cache.prefetcher = NS(wait=lambda l: log.append(("wait", l)), issue=lambda l, h: log.append(("issue", l)))
    layer.decode_forward(torch.randn(1, H), torch.randn(1, E))
    # the ring can reuse pool rows that the prefetch copy into this layer still reads: the wait comes first
    assert log == ["ensure", ("wait", 0), ("ring", 0), "copy_missing", ("issue", 0), ("wait", 0), "gemm"]


# Predictor specs from a model


def _fake_model(kind):
    from types import SimpleNamespace as NS

    torch.manual_seed(3)
    E, H, L = 8, 16, 3
    layers = []
    for l in range(L):
        if kind == "qwen":
            gate = NS(weight=torch.randn(E, H))
            layers.append(NS(mlp=NS(gate=gate, experts=NS(layer_id=l)), post_attention_layernorm=NS(weight=torch.rand(H) + 0.5)))
        else:
            hashed = l < 2
            gate = NS(weight=torch.randn(E, H), score_func="sqrtsoftplus", hash=hashed,
                      bias=None if hashed else torch.randn(E), tid2eid=torch.randint(0, E, (32, 2)) if hashed else None)
            layers.append(NS(ffn=NS(gate=gate, experts=NS(layer_id=l)), ffn_norm=NS(weight=torch.rand(H) + 0.5)))
    return NS(model=NS(layers=NS(op_list=layers))), layers


def test_router_predictors_fold_the_gain_ratio_and_rank_like_the_router():
    from freetoken.moe.prefetch import _predict, router_predictors

    model, layers = _fake_model("qwen")
    specs = router_predictors(model, 3)
    assert specs[-1] is None and specs[0].score == "logits" and specs[0].bias is None
    x = torch.randn(1, 16)
    g0, g1 = layers[0].post_attention_layernorm.weight, layers[1].post_attention_layernorm.weight
    # layer 0's input rescaled to layer 1's gain, through layer 1's router
    expect = ((x / g0 * g1) @ layers[1].mlp.gate.weight.T)[0].topk(4).indices
    assert torch.equal(_predict(specs[0], x, 4).long(), expect)


def test_deepseek_style_specs_use_the_score_and_bias_and_hash_tables(monkeypatch):
    from types import SimpleNamespace as NS

    import freetoken.core as core
    from freetoken.moe.prefetch import _predict, router_predictors

    model, layers = _fake_model("dsv4")
    specs = router_predictors(model, 3)
    assert specs[0].tid2eid is not None            # layer 1 is hash-routed: exact from the token id
    assert specs[1].score == "sqrtsoftplus" and specs[1].bias is not None
    monkeypatch.setattr(core, "get_global_ctx", lambda: NS(batch=NS(input_ids=torch.tensor([5]))))
    assert _predict(specs[0], torch.randn(1, 16), 2).tolist() == layers[1].ffn.gate.tid2eid[5].tolist()
    x = torch.randn(1, 16)
    g1, g2 = layers[1].ffn_norm.weight, layers[2].ffn_norm.weight
    lg = (x / g1 * g2) @ layers[2].ffn.gate.weight.T
    expect = (torch.nn.functional.softplus(lg).sqrt() + layers[2].ffn.gate.bias)[0].topk(3).indices
    assert torch.equal(_predict(specs[1], x, 3).long(), expect)


def test_repeated_and_padded_predictions_admit_each_expert_once():
    E, C = 16, 16
    cache = _cache("cpu", L=2, E=E, C=C)
    cache.ensure_experts(0, torch.tensor([[0, 1, 2, 3]], dtype=torch.int32))
    dst, src, num = torch.zeros(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32), torch.zeros(1, dtype=torch.int64)
    prefetch_admit(cache, 1, torch.tensor([7, 7, 7, -1, 8, -1], dtype=torch.int32), dst, src, num, 4, 1)
    assert int(num) == 2 and sorted(src[:2].tolist()) == [7, 8]
    owners = [int(cache.id_of_slot[s]) for s in range(C) if int(cache.id_of_slot[s]) >= 0]
    assert len(owners) == len(set(owners))                       # no expert mapped twice
    assert all(int(cache.slot_for_id.view(-1)[o]) >= 0 for o in owners)


def test_admission_never_takes_a_protected_slot():
    E, C = 8, 8
    cache = _cache("cpu", L=2, E=E, C=C)
    cache.ensure_experts(0, torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.int32))
    dst, src, num = torch.zeros(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32), torch.zeros(1, dtype=torch.int64)
    # 6 routed slots are protected this call; only 2 slots can take a prefetch
    prefetch_admit(cache, 1, torch.tensor([0, 1, 2, 3], dtype=torch.int32), dst, src, num, 4, 1)
    assert int(num) == 2
    assert all(int(cache.slot_for_id[0, e]) >= 0 for e in range(6))


def test_glm_style_blocks_use_the_block_bias_and_grouped_routers_are_refused():
    from types import SimpleNamespace as NS

    from freetoken.moe.prefetch import router_predictors

    torch.manual_seed(4)
    E, H = 8, 16

    def model(n_group, topk_group):
        layers = []
        for l in range(3):
            mlp = NS(gate=NS(weight=torch.randn(E, H)), experts=NS(layer_id=l), e_score_correction_bias=torch.randn(E),
                     n_group=n_group, topk_group=topk_group)
            layers.append(NS(mlp=mlp, post_attention_layernorm=NS(weight=torch.rand(H) + 0.5)))
        return NS(model=NS(layers=NS(op_list=layers)))

    specs = router_predictors(model(1, 1), 3)
    assert specs[0].score == "sigmoid" and specs[0].bias is not None
    assert router_predictors(model(8, 4), 3) is None


# Engine init


@pytest.mark.parametrize("fused_copy,reason", [
    (False, "unset FREETOKEN_FUSED_COPY=0"),
    (True, "not 16-byte aligned"),
])
def test_prefetch_init_names_why_the_fused_copy_is_off(monkeypatch, fused_copy, reason):
    from types import SimpleNamespace as NS

    import freetoken.moe.offload_cache as offload_cache
    from freetoken.engine.engine import Engine

    monkeypatch.setattr(offload_cache, "_FUSED_COPY", fused_copy)
    engine = Engine.__new__(Engine)  # bypass __init__/GPU
    engine.moe_offload_cache = NS(decode_target="gpu", cpu_layer_ids=frozenset(), _copy_fused_ok=False)
    with pytest.raises(ValueError, match=reason):
        engine._init_expert_prefetch(NS(moe_prefetch="router", moe_cache_policy="lrfu"))
