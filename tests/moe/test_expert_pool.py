"""The NVMe expert tier: the admission kernel's pool lookup and disk report (mirror and GPU),
the pinned pool over a tiny FTW, and the doorbell service end to end, eager and under a
captured graph. References: the CPU mirror, and the bytes the FTW writer was given."""

from __future__ import annotations

import pytest
import torch

from freetoken.checkpoint.ftw import ALIGN, ExpertExtents, FTWWriter, layer_bank_entry_name
from freetoken.moe.expert_pool import alloc_pool_state
from freetoken.moe.offload_cache import OffloadMoeCache

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

L, E = 3, 8
SPECS = {"gate_up": ((2 * ALIGN,), torch.uint8), "down": ((ALIGN,), torch.uint8)}  # bf16-schema roles, page-multiple rows


def _write_bf16_shaped(out_dir, seed=0):
    gen = torch.Generator().manual_seed(seed)
    src = {role: torch.randint(0, 256, (L, E, *shape), dtype=dtype, generator=gen) for role, (shape, dtype) in SPECS.items()}
    w = FTWWriter(str(out_dir), shard_limit=16 * ALIGN * E)
    for layer in range(L):
        for role in SPECS:
            w.add_tensor(layer_bank_entry_name(role, layer), src[role][layer], kind="experts_bank")
    w.finalize({"quant_format": "bf16", "expert_bank_num_layers": L})
    return src


def _cache(device, cache_size=E, **kw):
    return OffloadMoeCache(
        num_layers=L, num_experts=E, cache_size=cache_size, device=torch.device(device),
        cache_policy="lrfu", quant_format="bf16", prefill_overlap=False, **kw,
    )


# Admission with a pool


def test_mirror_reports_disk_misses_and_resolves_pool_rows():
    cache = _cache("cpu")
    cache.pool_state = alloc_pool_state(L, E, cache.src_indices.numel(), torch.device("cpu"))
    # layer 1: experts 0..3 pooled at rows 10..13, 4..7 disk only
    for e in range(4):
        cache.pool_state.host_slot[1 * E + e] = 10 + e
    ids = torch.tensor([[2, 5, 0, 7]], dtype=torch.int32)
    cache.ensure_experts(1, ids)
    n = int(cache.num_indices)
    assert n == 4
    plan = {int(cache.evict_slots[i]): int(cache.src_indices[i]) for i in range(n)}
    slots = {e: int(ids[0, i]) for i, e in enumerate([2, 5, 0, 7])}
    assert plan[slots[2]] == 12 and plan[slots[0]] == 10
    assert plan[slots[5]] == -1 and plan[slots[7]] == -1
    nd = int(cache.pool_state.num_disk[0])
    assert nd == 2
    reported = sorted(zip(cache.pool_state.disk_ids[:nd].tolist(), cache.pool_state.disk_pos[:nd].tolist()))
    assert [fid for fid, _ in reported] == [E + 5, E + 7]
    assert all(int(cache.src_indices[pos]) == -1 for _, pos in reported)
    # a second call: hits report nothing
    cache.ensure_experts(1, torch.tensor([[2, 0]], dtype=torch.int32))
    assert int(cache.pool_state.num_disk[0]) == 0 and int(cache.num_indices) == 0


@needs_cuda
def test_gpu_kernel_matches_the_mirror_with_a_pool():
    torch.manual_seed(0)
    gpu, ref = _cache("cuda", cache_size=12), _cache("cpu", cache_size=12)
    for c in (gpu, ref):
        c.pool_state = alloc_pool_state(L, E, c.src_indices.numel(), c.device)
        c.collect_stats = True
    hs = torch.full((L * E,), -1, dtype=torch.int32)
    hs[torch.randperm(L * E)[: L * E // 2]] = torch.arange(L * E // 2, dtype=torch.int32) + 100
    gpu.pool_state.host_slot.copy_(hs)
    ref.pool_state.host_slot.copy_(hs)
    for step in range(120):
        layer = step % L
        ids = torch.randint(0, E, (2, 3), dtype=torch.int32)
        g, c = ids.clone().cuda(), ids.clone()
        gpu.ensure_experts(layer, g)
        ref.ensure_experts(layer, c)
        torch.cuda.synchronize()
        assert torch.equal(g.cpu(), c), step
        n = int(gpu.num_indices.item())
        assert n == int(ref.num_indices.item())
        for name in ("slot_for_id", "id_of_slot", "usage", "expert_freq", "layer_calls", "lru_stats"):
            assert torch.equal(getattr(gpu, name).cpu(), getattr(ref, name)), (step, name)
        assert torch.equal(gpu.src_indices[:n].cpu(), ref.src_indices[:n]), step
        nd = int(gpu.pool_state.num_disk.item())
        assert nd == int(ref.pool_state.num_disk[0]), step
        assert torch.equal(gpu.pool_state.disk_ids[:nd].cpu(), ref.pool_state.disk_ids[:nd])
        assert torch.equal(gpu.pool_state.disk_pos[:nd].cpu(), ref.pool_state.disk_pos[:nd])
        # every -1 in the plan is exactly the reported set
        plan_disk = {i for i in range(n) if int(ref.src_indices[i]) < 0}
        assert plan_disk == set(ref.pool_state.disk_pos[:nd].tolist())


# The pool over a tiny FTW


def test_set_pool_rejects_a_pool_of_another_shape():
    from types import SimpleNamespace

    cache = _cache("cpu")
    # host_slot is indexed layer * num_experts + expert, so a pool of another shape misreads it
    pool = SimpleNamespace(banks=dict.fromkeys(SPECS), num_layers=L, num_experts=E + 1)
    with pytest.raises(ValueError, match="pool covers"):
        cache.set_pool(pool, service=False)


@needs_cuda
def test_pool_fills_fetches_and_protects(tmp_path):
    from freetoken.moe.expert_pool import ExpertPool

    src = _write_bf16_shaped(tmp_path, seed=1)
    ex = ExpertExtents(str(tmp_path), num_layers=L)
    pool = ExpertPool(ex, SPECS, rows=6, device=torch.device("cuda"))
    pool.fill_initial()
    # round robin: rows 0..5 hold (layer r % 3, expert r // 3)
    for row in range(6):
        layer, expert = row % L, row // L
        fid = layer * E + expert
        assert int(pool.owner[row]) == fid and int(pool.mirror[fid]) == row
        assert int(pool.state.host_slot[fid].item()) == row
        for role in SPECS:
            assert torch.equal(pool.banks[role].tensor[row].cpu(), src[role][layer, expert])
    assert int((pool.mirror >= 0).sum()) == 6
    # fetch two disk-only experts, protecting rows 0 and 1: victims come from the rest
    want = [2 * E + 7, 0 * E + 6]
    rows = pool.fetch(want, protect={0, 1})
    assert len(rows) == 2 and not ({0, 1} & set(rows)) and rows[0] != rows[1]
    for fid, row in zip(want, rows):
        layer, expert = divmod(fid, E)
        for role in SPECS:
            assert torch.equal(pool.banks[role].tensor[row].cpu(), src[role][layer, expert])
        assert int(pool.mirror[fid]) == row and int(pool.owner[row]) == fid
    # a fetch of something resident reads nothing
    before = pool.disk_rows
    assert pool.fetch([want[0]], set()) == [rows[0]] and pool.disk_rows == before
    # the read runs with the lock released and its rows reserved, so a concurrent pick or
    # prefill plan cannot hand them out; a failed read frees the reservation
    seen = {}
    land = pool._land

    def spy(pairs, store=None):
        seen["locked"] = pool._lock.locked()
        seen["reserved"] = all(r in pool._pending for _f, r in pairs)
        return land(pairs, store)

    pool._land = spy
    (r3,) = pool.fetch([1 * E + 5], set())
    assert seen == {"locked": False, "reserved": True} and r3 not in pool._pending

    def broken(pairs, store=None):
        raise OSError("disk gone")

    pool._land = broken
    with pytest.raises(OSError):
        pool.fetch([2 * E + 6], set())
    assert not pool._pending and int(pool.mirror[2 * E + 6]) == -1
    pool._land = land
    with pytest.raises(RuntimeError, match="cannot free"):
        pool.victims(6, protect=set(range(6)) - {2})


@needs_cuda
def test_pool_promotes_in_three_steps(tmp_path):
    from freetoken.moe.expert_pool import ExpertPool

    src = _write_bf16_shaped(tmp_path, seed=4)
    ex = ExpertExtents(str(tmp_path), num_layers=L)
    pool = ExpertPool(ex, SPECS, rows=6, device=torch.device("cuda"))
    pool.fill_initial()
    assert pool.disk_rows == 0  # the fill is not serving
    hot = 2 * E + 7
    counts = torch.zeros(L * E, dtype=torch.int32)
    counts[hot] = 5
    counts[0] = 9  # pooled already: never a candidate
    pool.ingest_counts(counts)
    assert pool.rank_candidates(counts, 4) == [hot]
    # plan: one victim unmapped, the protected row untouched, nothing mapped yet
    assert pool.plan_promotions([hot], 2, protect={0}) == 1
    ((fid, row),) = list(pool._to_land)
    assert fid == hot and row != 0 and row in pool._pending
    assert int(pool.owner[row]) == -1 and int(pool.mirror[hot]) == -1
    assert int((pool.mirror >= 0).sum()) == 5
    assert row not in pool.victims(5, protect=set())  # a row mid-promotion is never a victim
    assert pool.plan_promotions([hot], 2, protect=set()) == 0  # queued: not planned twice
    # land: the bytes arrive, the map does not move
    assert pool.land_pending() == 1
    layer, expert = divmod(hot, E)
    for role in SPECS:
        assert torch.equal(pool.banks[role].tensor[row].cpu(), src[role][layer, expert])
    assert int(pool.mirror[hot]) == -1 and pool.promotions == 0
    # map: pooled, counted as a promotion and not as a demand row
    assert pool.map_landed() == 1
    assert int(pool.mirror[hot]) == row and int(pool.owner[row]) == hot
    assert pool.promotions == 1 and pool.disk_rows == 0 and not pool._pending and not pool._queued
    # a candidate no hotter than the coldest row plus one count does not displace it
    counts.zero_()
    cold = 1 * E + 6
    counts[cold] = 1
    pool.ingest_counts(counts)
    pool.touch(range(6))
    assert pool.plan_promotions([cold], 1, protect=set()) == 0
    # a demand read that lands the expert first wins; the planned row stays empty
    hot2 = 0 * E + 5
    counts.zero_()
    counts[hot2] = 7
    pool.ingest_counts(counts)
    assert pool.plan_promotions([hot2], 1, protect=set()) == 1
    ((_, row2),) = list(pool._to_land)
    (r,) = pool.fetch([hot2], set())
    assert r != row2
    assert pool.land_pending() == 1 and pool.map_landed() == 0
    assert int(pool.mirror[hot2]) == r and int(pool.owner[row2]) == -1 and row2 not in pool._pending
    assert pool.disk_rows == 1 and pool.promotions == 1


# Decode end to end


def _check_slots(cache, src, layer, ids_before, slots_after):
    for e, s in zip(ids_before.flatten().tolist(), slots_after.flatten().tolist()):
        for role in SPECS:
            got = cache.bank_caches[role][s].cpu()
            assert torch.equal(got, src[role][layer, e]), (layer, e, s, role)


@needs_cuda
def test_decode_serves_disk_misses_through_the_doorbell(tmp_path):
    from freetoken.moe.expert_pool import ExpertPool

    src = _write_bf16_shaped(tmp_path, seed=2)
    ex = ExpertExtents(str(tmp_path), num_layers=L)
    cache = _cache("cuda", cache_size=E)
    pool = ExpertPool(ex, SPECS, rows=6, device=cache.device)  # a quarter of the experts pooled
    pool.fill_initial()
    cache.set_pool(pool)
    cache.disk_service.snapshot_every = 1  # promote from every step's counters
    try:
        gen = torch.Generator().manual_seed(3)
        for step in range(30):
            # a disk-only expert the policy counts as hot: the promoter pulls it in while the
            # steps below keep gathering, so every slot must still hold the right bytes
            hot = next(f for f in range(L * E) if int(pool.mirror[f]) < 0)
            cache.expert_freq[hot] = 100
            for layer in range(L):
                ids = torch.randint(0, E, (1, 3), generator=gen).to(torch.int32).cuda()
                before = ids.clone()
                cache.ensure_experts(layer, ids)
                cache.disk_service.ring(layer)
                cache.copy_missing()
                torch.cuda.synchronize()
                cache.disk_service.check()
                _check_slots(cache, src, layer, before, ids)
            cache.disk_service.tick()
        assert pool.disk_rows > 0 and cache.disk_service.rings == 30 * L
        assert pool.promotions > 0
        # the device map tracks the mirror
        assert torch.equal(pool.state.host_slot.cpu(), pool.mirror)
        # every mapped row holds its owner's bytes
        for row in range(pool.rows):
            fid = int(pool.owner[row])
            if fid >= 0:
                layer, expert = divmod(fid, E)
                assert int(pool.mirror[fid]) == row
                for role in SPECS:
                    assert torch.equal(pool.banks[role].tensor[row].cpu(), src[role][layer, expert]), (row, fid)
    finally:
        cache.disk_service.quiesce()


@needs_cuda
def test_captured_step_replays_with_changing_disk_misses(tmp_path):
    from freetoken.moe.expert_pool import ExpertPool

    src = _write_bf16_shaped(tmp_path, seed=4)
    ex = ExpertExtents(str(tmp_path), num_layers=L)
    cache = _cache("cuda", cache_size=2 * E)
    pool = ExpertPool(ex, SPECS, rows=6, device=cache.device)
    pool.fill_initial()
    cache.set_pool(pool)
    try:
        statics = [torch.zeros((1, 3), dtype=torch.int32, device="cuda") for _ in range(L)]
        gen = torch.Generator().manual_seed(5)

        def feed():
            ids = [torch.randint(0, E, (1, 3), generator=gen).to(torch.int32) for _ in range(L)]
            for s, i in zip(statics, ids):
                s.copy_(i)
            return ids

        def step():
            for layer in range(L):
                cache.ensure_experts(layer, statics[layer])
                cache.disk_service.ring(layer)
                cache.copy_missing()

        ids = feed()
        step()  # eager warm-up compiles the kernels and exercises the service once
        torch.cuda.synchronize()
        cache.disk_service.check()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        for rep in range(20):
            ids = feed()
            graph.replay()
            torch.cuda.synchronize()
            cache.disk_service.check()
            # an expert admitted at an early layer may be evicted by a later layer's
            # admission within the step (its GEMM already consumed the slot), so the
            # invariants are: every resident slot holds its owner's bytes, and the last
            # layer's routed experts are resident and correct
            owners = cache.id_of_slot.cpu().tolist()
            for s_, fid in enumerate(owners):
                if fid >= 0:
                    layer, e = divmod(fid, E)
                    for role in SPECS:
                        assert torch.equal(cache.bank_caches[role][s_].cpu(), src[role][layer, e]), (rep, s_, fid, role)
            _check_slots(cache, src, L - 1, ids[L - 1], statics[L - 1].cpu())
            assert all(owners[s_] == (L - 1) * E + e for e, s_ in zip(ids[L - 1].flatten().tolist(), statics[L - 1].cpu().flatten().tolist()))
        assert pool.disk_rows > 0
    finally:
        cache.disk_service.quiesce()


# Prefill


@needs_cuda
def test_prefill_gathers_layers_from_pool_and_staging(tmp_path):
    from freetoken.moe.expert_pool import ExpertPool

    src = _write_bf16_shaped(tmp_path, seed=6)
    ex = ExpertExtents(str(tmp_path), num_layers=L)
    cache = OffloadMoeCache(
        num_layers=L, num_experts=E, cache_size=2 * E, device=torch.device("cuda"),
        cache_policy="lrfu", quant_format="bf16", prefill_overlap=True,
    )
    pool = ExpertPool(ex, SPECS, rows=6, device=cache.device)
    pool.fill_initial()
    cache.set_pool(pool)
    try:
        for _pass in range(2):  # the second pass reuses both staging banks and both GPU buffers
            cache.begin_prefill()
            for layer in range(L):
                cache.prefetch_prefill_layer(layer)
                cache.prefetch_prefill_layer(layer + 1)
                views = cache.wait_prefill_layer(layer)
                torch.cuda.current_stream().synchronize()
                cache.prefill_stager.check()
                for role, view in zip(cache.bank_schema, views):
                    assert torch.equal(view.cpu(), src[role][layer]), (_pass, layer, role)
                cache.release_prefill_layer(layer)
        # every non-pooled expert of every layer was staged once per pass
        assert pool.staged_rows == 2 * (L * E - 6)
        assert int((pool.mirror >= 0).sum()) == 6  # staging never enters the pool
    finally:
        cache.disk_service.quiesce()
        cache.prefill_stager.quiesce()


# Prefill protection, ring order, failure and rebuild


@needs_cuda
def test_prefill_rows_stay_protected_until_the_gather_ran(tmp_path):
    from freetoken.moe.expert_pool import ExpertPool

    _write_bf16_shaped(tmp_path, seed=12)
    ex = ExpertExtents(str(tmp_path), num_layers=L)
    pool = ExpertPool(ex, SPECS, rows=6, device=torch.device("cuda"))
    pool.fill_initial()
    # a prefill plan referencing rows 0..2 keeps them out of every victim pick
    pool.protect_prefill(0, [0, 1, 2])
    assert set(pool.victims(3, set())) == {3, 4, 5}
    with pytest.raises(RuntimeError, match="cannot free"):
        pool.victims(4, set())
    ev = torch.cuda.Event()
    ev.record()
    torch.cuda.synchronize()
    pool.prefill_gathered(0, ev)  # the gather ran: the rows are ordinary again
    assert len(pool.victims(6, set())) == 6


@needs_cuda
def test_rings_are_served_in_arrival_order(tmp_path):
    from freetoken.moe.expert_pool import ExpertPool

    src = _write_bf16_shaped(tmp_path, seed=8)
    ex = ExpertExtents(str(tmp_path), num_layers=L)
    cache = _cache("cuda", cache_size=E)
    pool = ExpertPool(ex, SPECS, rows=6, device=cache.device)
    pool.fill_initial()
    cache.set_pool(pool)
    try:
        gen = torch.Generator().manual_seed(9)
        # a forward that raised after layer 0 never rings layer 1; the next forward starts at
        # layer 0 again and every ring must still be answered
        order = [0, 0, 1, 2, 0, 1, 2]
        for layer in order:
            ids = torch.randint(0, E, (1, 3), generator=gen).to(torch.int32).cuda()
            before = ids.clone()
            cache.ensure_experts(layer, ids)
            cache.disk_service.ring(layer)
            cache.copy_missing()
            torch.cuda.synchronize()
            cache.disk_service.check()
            _check_slots(cache, src, layer, before, ids)
        assert cache.disk_service.rings == len(order)
    finally:
        cache.disk_service.quiesce()


@needs_cuda
def test_coordinator_failure_releases_the_step_and_check_keeps_raising(tmp_path):
    from freetoken.moe.expert_pool import ExpertPool

    _write_bf16_shaped(tmp_path, seed=7)
    ex = ExpertExtents(str(tmp_path), num_layers=L)
    cache = _cache("cuda", cache_size=E)
    pool = ExpertPool(ex, SPECS, rows=6, device=cache.device)
    pool.fill_initial()
    cache.set_pool(pool)
    try:
        def broken(*_args, **_kwargs):
            raise OSError("disk gone")

        pool.fetch = broken
        # every layer needs disk-only experts: the first serve raises, the degraded loop still
        # answers each ring with an in-bounds plan of wrong bytes, so every check raises from then on
        for layer in range(L):
            disk_only = [e for e in range(E) if int(pool.mirror[layer * E + e]) < 0][:3]
            ids = torch.tensor([disk_only], dtype=torch.int32, device="cuda")
            cache.ensure_experts(layer, ids)
            cache.disk_service.ring(layer)
            cache.copy_missing()
        torch.cuda.synchronize()  # completes: no hang, no illegal address
        with pytest.raises(RuntimeError, match="coordinator failed"):
            cache.disk_service.check()
        with pytest.raises(RuntimeError, match="coordinator failed"):
            cache.disk_service.check()
    finally:
        cache.disk_service.quiesce()


@needs_cuda
def test_stager_failure_keeps_raising_and_refuses_new_jobs(tmp_path):
    from freetoken.moe.expert_pool import ExpertPool, PrefillStager

    _write_bf16_shaped(tmp_path, seed=13)
    ex = ExpertExtents(str(tmp_path), num_layers=L)
    pool = ExpertPool(ex, SPECS, rows=6, device=torch.device("cuda"))
    pool.fill_initial()
    stager = PrefillStager(pool, torch.device("cuda"))
    try:
        class Broken:
            def stage(self, *_args):
                raise OSError("disk gone")

        stager.store = Broken()
        stager.submit(0, 0, [E - 1])
        stager._thread.join(timeout=5)
        assert not stager._thread.is_alive()
        # the thread is gone, so a later prefill must neither pass check() nor queue a job
        for _ in range(2):
            with pytest.raises(RuntimeError, match="stager failed"):
                stager.check()
        with pytest.raises(RuntimeError, match="not running"):
            stager.submit(1, 1, [E - 1])
    finally:
        stager.quiesce()


@needs_cuda
def test_rebuild_keeps_the_pool_and_serves_again(tmp_path):
    from freetoken.moe.expert_pool import ExpertPool

    src = _write_bf16_shaped(tmp_path, seed=10)
    ex = ExpertExtents(str(tmp_path), num_layers=L)
    cache = _cache("cuda", cache_size=E)
    pool = ExpertPool(ex, SPECS, rows=6, device=cache.device)
    pool.fill_initial()
    cache.set_pool(pool)
    try:
        gen = torch.Generator().manual_seed(11)

        def steps(n):
            for _ in range(n):
                for layer in range(L):
                    ids = torch.randint(0, E, (1, 3), generator=gen).to(torch.int32).cuda()
                    before = ids.clone()
                    cache.ensure_experts(layer, ids)
                    cache.disk_service.ring(layer)
                    cache.copy_missing()
                    torch.cuda.synchronize()
                    cache.disk_service.check()
                    _check_slots(cache, src, layer, before, ids)

        steps(3)
        assert pool.disk_rows > 0
        old_service = cache.disk_service
        with pytest.raises(ValueError, match="2 x num_experts"):
            cache.validate_rebuild(E)  # under the tier prefill needs the double buffer
        cache.rebuild(2 * E)
        assert cache.pool is pool and cache.cache_size == 2 * E
        assert cache.disk_service is not old_service
        assert cache.pool_state.disk_ids.numel() == cache.src_indices.numel()
        # the tier's counters restart with lru_stats, so disk_rate compares one window
        assert (pool.disk_rows, pool.staged_rows, pool.disk_bytes, pool.promotions) == (0, 0, 0, 0)
        steps(3)
        assert cache.disk_service.rings == 3 * L
        assert pool.disk_rows > 0
        cache.reset_stats()
        assert pool.disk_rows == 0
    finally:
        cache.disk_service.quiesce()
