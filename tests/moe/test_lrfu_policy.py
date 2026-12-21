"""The lrfu expert cache policy: state lifecycle, the CPU mirror, and the GPU kernel.

References the tests check against: the CPU mirror (bit-identical decisions), flashlib's
lru_ensure (the copied phases at frequency weight 0), the hybrid CPU mirror with an
unbounded fetch cap (plain LRU), and decode_routing_stats' oracle (a static upper bound).
"""

from __future__ import annotations

import pytest
import torch

from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.moe.offload_cache import LRFU_MAX_CACHE_SIZE, OffloadMoeCache


def _init_tp():
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


def _cache(policy="lrfu", *, num_layers=2, num_experts=8, cache_size=16, device="cpu", **kw):
    return OffloadMoeCache(
        num_layers=num_layers, num_experts=num_experts, cache_size=cache_size,
        device=torch.device(device), cache_policy=policy, **kw,
    )


def _attach_dummy_banks(cache: OffloadMoeCache) -> None:
    _init_tp()
    E = cache.num_experts
    cache.set_bank_sources({
        "gate_up": [torch.randn(E, 32, 8) for _ in range(cache.num_layers)],
        "down": [torch.randn(E, 8, 16) for _ in range(cache.num_layers)],
    })


# Lifecycle (CPU)


def test_lrfu_allocates_counters_and_lru_does_not():
    lrfu = _cache()
    assert lrfu.expert_freq.shape == (16,) and lrfu.expert_freq.dtype == torch.int32
    assert lrfu.layer_calls.shape == (2,) and lrfu.layer_calls.dtype == torch.int32
    assert lrfu.age_period == 128 and lrfu.freq_weight == 32
    assert not hasattr(_cache("lru"), "expert_freq")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the slot reset kernel is Triton, GPU only")
def test_reset_zeroes_counters():
    cache = _cache(cache_size=8, device="cuda")
    cache.expert_freq.fill_(3)
    cache.layer_calls.fill_(5)
    cache.reset()
    torch.cuda.synchronize()
    assert int(cache.expert_freq.sum()) == 0 and int(cache.layer_calls.sum()) == 0


def test_rebuild_keeps_the_counters():
    cache = _cache(cache_size=8)
    cache.expert_freq.fill_(3)
    cache.layer_calls.fill_(5)
    _attach_dummy_banks(cache)
    cache.rebuild(12)
    # workload knowledge, not slot state: survives the resize
    assert int(cache.expert_freq.min()) == 3 and int(cache.layer_calls.min()) == 5
    assert cache.cache_size == 12


def test_validate_rebuild_caps_lrfu_at_the_register_resident_limit():
    cache = _cache(num_experts=8, cache_size=64)
    cache.validate_rebuild(LRFU_MAX_CACHE_SIZE)
    with pytest.raises(ValueError, match="lrfu"):
        cache.validate_rebuild(LRFU_MAX_CACHE_SIZE + 1)
    _cache("lru", num_experts=8, cache_size=64).validate_rebuild(LRFU_MAX_CACHE_SIZE + 1)


def test_lrfu_rejects_knobs_outside_the_key_bounds():
    with pytest.raises(ValueError, match="age_period"):
        _cache(age_period=16385)
    with pytest.raises(ValueError, match="age_period"):
        _cache(age_period=0)
    with pytest.raises(ValueError, match="freq_weight"):
        _cache(freq_weight=-1)
    with pytest.raises(ValueError, match="freq_weight"):
        _cache(freq_weight=65537)
    _cache(freq_weight=0)
    _cache(freq_weight=65536)


# The CPU mirror


def _zipf_trace(num_layers, num_experts, top_k, steps, s=1.1, seed=0):
    """Per-layer stationary Zipf routing over a random expert permutation; a list indexed
    [layer][step] of distinct int32 expert ids."""
    g = torch.Generator().manual_seed(seed)
    base = 1.0 / torch.arange(1, num_experts + 1, dtype=torch.float64).pow(s)
    trace = []
    for _ in range(num_layers):
        probs = torch.zeros(num_experts, dtype=torch.float64)
        probs[torch.randperm(num_experts, generator=g)] = base
        trace.append([
            torch.multinomial(probs, top_k, replacement=False, generator=g).to(torch.int32)
            for _ in range(steps)
        ])
    return trace


def _hit_rate(cache: OffloadMoeCache, trace, *, lru: bool) -> float:
    for step in range(len(trace[0])):
        for layer in range(cache.num_layers):
            ids = trace[layer][step].clone()
            if lru:
                cache.ensure_experts_hybrid(layer, ids)
                cache.record_decode_stats_hybrid(layer)
            else:
                cache.ensure_experts(layer, ids)
    _calls, active, missing = cache.decode_stat_totals()
    return 1.0 - missing / active


def test_lrfu_beats_lru_and_respects_the_oracle_on_a_skewed_trace():
    L, E, K, C = 4, 64, 4, 64  # 16 slots per layer, a quarter of the experts
    trace = _zipf_trace(L, E, K, steps=1000)
    lrfu = _cache(num_layers=L, num_experts=E, cache_size=C, age_period=256)
    lrfu.collect_stats = True
    lrfu.collect_decode_freq = True
    # the hybrid mirror with an unbounded fetch cap admits every miss: plain LRU
    lru = OffloadMoeCache(
        num_layers=L, num_experts=E, cache_size=C, device=torch.device("cpu"),
        decode_target="hybrid", hybrid_max_fetch=E,
    )
    lru.collect_stats = True
    hit_lrfu = _hit_rate(lrfu, trace, lru=False)
    hit_lru = _hit_rate(lru, trace, lru=True)
    oracle = lrfu.decode_routing_stats()["oracle_hit_at_slots"]
    assert hit_lrfu >= hit_lru, (hit_lrfu, hit_lru)
    assert hit_lrfu <= oracle + 0.02, (hit_lrfu, oracle)
    assert hit_lrfu > 0.5  # the skew is real; a policy that ignores it sits well below


def test_lrfu_with_zero_weight_is_lru():
    # freq_weight 0 drops the frequency term: victims fall to the (usage, slot) order.
    E, C = 8, 8
    lrfu = _cache(num_layers=1, num_experts=E, cache_size=C, freq_weight=0)
    lru = OffloadMoeCache(
        num_layers=1, num_experts=E, cache_size=C, device=torch.device("cpu"),
        decode_target="hybrid", hybrid_max_fetch=E,
    )
    g = torch.Generator().manual_seed(2)
    for _ in range(64):
        ids = torch.randint(0, E, (3,), generator=g).to(torch.int32)
        a, b = ids.clone(), ids.clone()
        lrfu.ensure_experts(0, a)
        lru.ensure_experts_hybrid(0, b)
        assert torch.equal(a, b)
        assert torch.equal(lrfu.id_of_slot, lru.id_of_slot)


def test_mirror_invariants_on_random_traces():
    L, E, K, C, P = 2, 16, 4, 20, 7
    cache = _cache(num_layers=L, num_experts=E, cache_size=C, age_period=P)
    cache.collect_stats = True
    flat_map = cache.slot_for_id.view(-1)
    g = torch.Generator().manual_seed(1)
    for step in range(300):
        layer = step % L
        base = layer * E
        ids = torch.randint(0, E, (2, K), generator=g).to(torch.int32)  # duplicates allowed
        orig = ids.clone()
        distinct = sorted(set(orig.flatten().tolist()))
        before = {e: int(flat_map[base + e]) for e in distinct}
        misses = [e for e in distinct if before[e] < 0]
        hit_slots = {s for s in before.values() if s >= 0}
        freq_before = cache.expert_freq[base:base + E].clone()
        calls_before = int(cache.layer_calls[layer])

        cache.ensure_experts(layer, ids)

        n = int(cache.num_indices)
        assert n == len(misses)
        victims = cache.evict_slots[:n].tolist()
        assert len(set(victims)) == n
        assert not (set(victims) & hit_slots), "a routed expert was evicted in its own call"
        assert sorted(cache.src_indices[:n].tolist()) == misses
        for e, s in zip(orig.flatten().tolist(), ids.flatten().tolist()):
            assert int(cache.id_of_slot[s]) == base + e
        for s in range(C):
            oid = int(cache.id_of_slot[s])
            if oid >= 0:
                assert int(flat_map[oid]) == s
        for i in range(L * E):
            s = int(flat_map[i])
            if s >= 0:
                assert int(cache.id_of_slot[s]) == i
        bump = torch.zeros(E, dtype=torch.int32)
        bump[distinct] = 1
        expected = freq_before + bump
        if (calls_before + 1) % P == 0:
            expected = expected >> 1
        assert torch.equal(cache.expert_freq[base:base + E], expected)
        assert int(cache.layer_calls[layer]) == calls_before + 1
        assert int(cache.expert_freq.max()) < 2 * P


# The GPU kernel

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_TRACKED = ("slot_for_id", "id_of_slot", "usage", "step", "expert_freq", "layer_calls", "lru_stats")


def _assert_same_state(gpu: OffloadMoeCache, ref: OffloadMoeCache, where) -> None:
    n = int(gpu.num_indices.item())
    assert n == int(ref.num_indices.item()), where
    for name in _TRACKED:
        assert torch.equal(getattr(gpu, name).cpu(), getattr(ref, name)), (where, name)
    assert torch.equal(gpu.evict_slots[:n].cpu(), ref.evict_slots[:n]), where
    assert torch.equal(gpu.src_indices[:n].cpu(), ref.src_indices[:n]), where


@needs_cuda
@pytest.mark.parametrize(
    "num_experts,cache_size,top_k,bs,age_period,freq_weight",
    [
        (16, 16, 4, 1, 1, 32),
        (16, 24, 4, 3, 7, 65536),
        (256, 700, 6, 1, 512, 32),
        (256, 700, 6, 32, 5, 1),
        (64, 4096, 8, 4, 64, 32),
    ],
)
def test_lrfu_gpu_matches_the_cpu_mirror(num_experts, cache_size, top_k, bs, age_period, freq_weight):
    torch.manual_seed(0)
    L = 3
    kw = dict(num_layers=L, num_experts=num_experts, cache_size=cache_size, age_period=age_period, freq_weight=freq_weight)
    gpu = _cache(device="cuda", **kw)
    ref = _cache(device="cpu", **kw)
    gpu.collect_stats = ref.collect_stats = True
    for step in range(150):
        layer = step % L
        ids = torch.randint(0, num_experts, (bs, top_k), dtype=torch.int32)
        if step % 3 == 0:
            ids[:, 0] = 1  # keep one expert hot so frequency ordering matters
        g, c = ids.clone().cuda(), ids.clone()
        gpu.ensure_experts(layer, g)
        ref.ensure_experts(layer, c)
        torch.cuda.synchronize()
        assert torch.equal(g.cpu(), c), step
        _assert_same_state(gpu, ref, step)


@needs_cuda
def test_lrfu_kernel_with_zero_weight_matches_flashlib_lru():
    from flashlib.kernels.slot_cache import lru_ensure

    from freetoken.moe.offload_kernels import _lrfu_ensure

    L, E, C, K = 2, 64, 96, 8
    a = _cache(num_layers=L, num_experts=E, cache_size=C, device="cuda", freq_weight=0)
    b = _cache("lru", num_layers=L, num_experts=E, cache_size=C, device="cuda")
    for step in range(300):
        layer = step % L
        ids = torch.randint(0, E, (K,), dtype=torch.int32, device="cuda")
        ia, ib = ids.clone(), ids.clone()
        _lrfu_ensure(a, layer, ia)
        lru_ensure(
            ib, b.slot_for_id.view(-1), b.id_of_slot, b.usage, b.step, ib,
            b.src_indices, b.evict_slots, b.num_indices, id_base=layer * E, strategy="seq",
        )
        torch.cuda.synchronize()
        n = int(a.num_indices.item())
        assert n == int(b.num_indices.item()), step
        assert torch.equal(ia, ib), step
        for name in ("slot_for_id", "id_of_slot", "usage", "step"):
            assert torch.equal(getattr(a, name), getattr(b, name)), (step, name)
        assert torch.equal(a.evict_slots[:n], b.evict_slots[:n]), step
        assert torch.equal(a.src_indices[:n], b.src_indices[:n]), step


@needs_cuda
def test_lrfu_survives_cuda_graph_replay_across_aging_boundaries():
    E, C, K, P = 32, 48, 8, 4
    gpu = _cache(num_layers=1, num_experts=E, cache_size=C, device="cuda", age_period=P)
    ref = _cache(num_layers=1, num_experts=E, cache_size=C, device="cpu", age_period=P)
    static = torch.zeros(K, dtype=torch.int32, device="cuda")
    gen = torch.Generator().manual_seed(3)

    def feed() -> torch.Tensor:
        ids = torch.randint(0, E, (K,), generator=gen).to(torch.int32)
        static.copy_(ids)
        return ids

    ids = feed()
    gpu.ensure_experts(0, static)  # eager warm-up compiles the kernel; the mirror sees it too
    ref.ensure_experts(0, ids.clone())
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gpu.ensure_experts(0, static)
    for step in range(3 * P):
        ids = feed()
        c = ids.clone()
        graph.replay()
        ref.ensure_experts(0, c)
        torch.cuda.synchronize()
        assert torch.equal(static.cpu(), c), step
        _assert_same_state(gpu, ref, step)
