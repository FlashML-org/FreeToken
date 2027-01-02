from __future__ import annotations

import os
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from flashlib.kernels.slot_cache import Stat, lru_ensure

# Hybrid backend: which of a step's missing experts to fetch (when capped below the miss
# count). "recency" (default) fetches the experts most-recently active before this step
# (LRU on the expert -> prioritizes recurring misses, lowering the steady miss rate);
# "lowest_id" fetches the smallest expert ids (the original, routing-blind heuristic).
_HYBRID_FETCH_BY_RECENCY = (
    os.getenv("FREETOKEN_HYBRID_FETCH", "recency").strip().lower() != "lowest_id"
)
# How fetch_fraction * misses becomes a fetch count: "min-wait" (default) picks the integer
# that makes the PCIe fetch and the CPU compute finish closest together, "stochastic" rounds
# up with probability equal to the fractional part, "prefer-fetch" always rounds up.
_HYBRID_FETCH_ROUNDING = {"min-wait": 0, "stochastic": 1, "prefer-fetch": 2}
_hybrid_fetch_round = (os.getenv("FREETOKEN_HYBRID_FETCH_ROUND") or "min-wait").strip().lower()
if _hybrid_fetch_round not in _HYBRID_FETCH_ROUNDING:
    raise ValueError(f"FREETOKEN_HYBRID_FETCH_ROUND={_hybrid_fetch_round!r}: expected one of {sorted(_HYBRID_FETCH_ROUNDING)}")
_HYBRID_FETCH_ROUND = _HYBRID_FETCH_ROUNDING[_hybrid_fetch_round]
_HYBRID_FETCH_SEED = 0
# Phase 2 of the hybrid ensure kernel scans a pool wider than this in tiles of this width.
_HYBRID_EVICT_CHUNK = 8192

# lrfu victim key: last-touch step + freq_weight x decayed count, ties to the lower slot;
# f < 2^15 and weight <= 2^16, so the int64 key cannot wrap


def ensure_experts(cache, layer_id: int, expert_ids: torch.Tensor) -> None:
    """Make this layer's routed experts resident; rewrite ``expert_ids`` to slot ids.

    Delegates to flashlib's slot cache. ``id_base`` maps this layer's expert ids into the
    flat ``layer * num_experts + expert`` space the cache indexes by, and maps
    ``src_indices`` back, so ``copy_missing`` still resolves against this layer's own host
    tensor. ``out_indices`` aliases the input, preserving the in-place rewrite every
    downstream GEMM depends on. lrfu keeps that contract with its own kernel (or the CPU
    mirror off-device).
    """
    if cache.cache_policy == "lrfu":
        if expert_ids.is_cuda:
            _lrfu_ensure(cache, layer_id, expert_ids)
        else:
            _lrfu_ensure_cpu(cache, layer_id, expert_ids)
        return
    id_of_slot, usage = cache.slot_pool_state(layer_id)
    lru_ensure(
        expert_ids,
        cache.slot_for_id.view(-1),
        id_of_slot,
        usage,
        cache.step,
        expert_ids,
        cache.src_indices,
        cache.evict_slots,
        cache.num_indices,
        stats=cache.lru_stats[layer_id] if cache.collect_stats else None,
        id_base=layer_id * cache.num_experts,
    )


class HybridRoutes(NamedTuple):
    """One layer's routes split between the GPU and the CPU, each [bs, top_k]."""

    gpu_slots: torch.Tensor  # cache slot of each route; a CPU route is -1, or 0 with clamp
    gpu_w: torch.Tensor  # router weights, 0 for a CPU route
    cpu_ids: torch.Tensor  # expert ids, -1 for a GPU route


def ensure_experts_hybrid(
    cache,
    layer_id: int,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    max_fetch: int,
    fetch_fraction: float = 0.0,
    clamp: bool = False,
    fetch_cap: int | None = None,
) -> HybridRoutes:
    """Capped-fetch variant of ``ensure_experts`` (hybrid backend).

    Identical LRU bookkeeping, but only the first ``max_fetch`` of this step's missing
    experts are given a slot and scheduled for copy; the overflow misses stay
    non-resident and their ``expert_ids`` positions are rewritten to ``-1`` (compute on
    the CPU). ``fetch_fraction`` > 0 replaces the fixed cap with the bandwidth-matched
    split (fraction = pcie_bw / cpu_bw): fetch ~fraction of the step's misses, rounded as
    ``FREETOKEN_HYBRID_FETCH_ROUND`` says (default: the integer that makes the PCIe fetch and the CPU overflow compute finish closest together).
    ``num_indices`` = capped fetch count (copy_missing); ``num_missing_full`` =
    pre-cap miss count (stats).

    The same launch splits the routes: ``expert_ids`` becomes the GPU slots in place, and
    ``clamp`` gives CPU routes slot 0 instead of -1 for GEMM kernels that read every slot.
    ``fetch_cap`` bounds the fetch count after ``max_fetch`` / ``fetch_fraction`` (a fixed-size staging buffer)."""
    assert expert_ids.is_cuda, "the hybrid ensure kernel runs on the GPU"
    # Q16 fixed point: the kernel caps in integers.
    frac_q16 = min(1 << 16, max(0, round(fetch_fraction * (1 << 16))))
    weights = weights.contiguous()
    routes = HybridRoutes(expert_ids, torch.empty_like(weights), torch.empty_like(expert_ids))
    cap = cache.num_experts if fetch_cap is None else fetch_cap
    _ensure_experts_hybrid_gpu(cache, layer_id, expert_ids, weights, routes, clamp, max_fetch, frac_q16, cap)
    return routes


def prefill_hit_compact(cache, layer_id: int) -> None:
    """Compact this layer's cache-resident experts into gather indices, device-side.

    hit = slot_for_id[layer_id][e] >= the pool's staging threshold (the double buffer owns the
    slots below, so those bytes are volatile within a prefill chunk and classify
    as miss). Writes fixed-shape ``_prefill_hit_dst``/``_prefill_hit_src`` (buffer
    row / pool-local slot) and the count into ``_prefill_hit_num``; one launch on the
    current stream, no host sync. Safe against the concurrent buffer invalidation
    on the copy stream: that only rewrites entries already below the threshold."""
    num_experts = cache.num_experts
    _prefill_hit_compact_kernel[(1,)](
        cache.slot_for_id[layer_id],
        cache._prefill_hit_dst,
        cache._prefill_hit_src,
        cache._prefill_hit_num,
        cache._pool_stable_from[cache.pool_of_layer[layer_id]],
        num_experts,
        BLOCK=triton.next_power_of_2(num_experts),
    )


def materialize_layer(cache, layer_id: int) -> None:
    if len(cache.pool_sizes) == 1:
        _materialize_layer_gpu(cache, layer_id)
        return
    # staging buffer 0 may overlap several pools, so it only holds the layer for this forward and registers nothing
    E = cache.num_experts
    cache._invalidate_prefill_buffer(0, layer_id)
    rows = torch.arange(E, dtype=torch.int32, device=cache.device)
    cache.evict_slots[:E].copy_(rows)
    cache.src_indices[:E].copy_(rows)
    cache.num_indices.fill_(E)


def reset_cache(cache) -> None:
    _reset_cache_gpu(cache)






def _ensure_experts_hybrid_gpu(
    cache,
    layer_id: int,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    routes: HybridRoutes,
    clamp: bool,
    max_fetch: int,
    frac_q16: int,
    fetch_cap: int,
) -> None:
    id_of_slot, usage = cache.slot_pool_state(layer_id)
    num_slots = id_of_slot.numel()
    block_e = triton.next_power_of_2(cache.num_experts)
    block_a = triton.next_power_of_2(max(1, expert_ids.numel()))
    chunk = min(_HYBRID_EVICT_CHUNK, triton.next_power_of_2(num_slots))
    # with 4 warps a 4096+ chunk spills on sm80-sm89
    num_warps = 8 if chunk >= 4096 else 4
    _ensure_experts_hybrid_kernel[(1,)](
        expert_ids,
        cache.slot_for_id,
        id_of_slot,
        usage,
        cache.step,
        cache.active_mask,
        cache.evict_slots,
        cache.src_indices,
        cache.num_indices,
        cache.num_missing_full,
        cache.expert_recency,
        weights,
        routes.cpu_ids,
        routes.gpu_w,
        *(cache.hybrid_stats if cache.collect_stats else (expert_ids,) * 2),
        layer_id,
        expert_ids.numel(),
        int(max_fetch),
        int(frac_q16),
        int(fetch_cap),
        cache.num_experts,
        num_slots,
        _HYBRID_FETCH_SEED,
        BLOCK_E=block_e,
        BLOCK_A=block_a,
        CHUNK=chunk,
        SMALL=num_slots <= chunk,
        BY_RECENCY=_HYBRID_FETCH_BY_RECENCY,
        ROUND=_HYBRID_FETCH_ROUND,
        CLAMP=clamp,
        STATS=cache.collect_stats,
        num_warps=num_warps,
    )


def _ensure_experts_hybrid_cpu(
    cache, layer_id: int, expert_ids: torch.Tensor, max_fetch: int, frac_q16: int
) -> None:
    """CPU reference mirror of the hybrid kernel (eviction/fetch decisions bit-identical to
    the GPU path; see tests/test_offload_lru_kernels.py). Fetches at most ``max_fetch`` (or
    the bandwidth-matched ``~frac_q16/2^16 * misses`` when ``frac_q16`` > 0) of the missing
    experts; overflow misses are rewritten to -1. With ``BY_RECENCY`` the fetch set is the
    most-recently-active misses (ties -> lower id); else the lowest ids."""
    slot_ids, slot_usage = cache.slot_pool_state(layer_id)
    seen = []
    for expert in expert_ids.view(-1).tolist():
        if expert not in seen:
            seen.append(expert)

    cache.active_mask.zero_()
    step = int(cache.step.item()) + 1
    cache.step.fill_(step)
    for expert in seen:
        cache.active_mask[expert] = 1

    for expert in seen:
        slot = int(cache.slot_for_id[layer_id, expert].item())
        if slot != -1:
            slot_usage[slot] = step

    missing = [e for e in seen if int(cache.slot_for_id[layer_id, e].item()) == -1]
    if _HYBRID_FETCH_BY_RECENCY:
        rec = cache.expert_recency[layer_id].tolist()
        missing.sort(key=lambda e: (-rec[e], e))
    else:
        missing.sort()
    if frac_q16 > 0:
        m, q = len(missing), 1 << 16
        lo = (m * frac_q16) >> 16
        cost = lambda f: max(f * (q - frac_q16), (m - f) * frac_q16)  # noqa: E731
        max_fetch = lo if cost(lo) <= cost(lo + 1) else lo + 1
    num_fetch = min(len(missing), int(max_fetch))
    cache.num_missing_full.fill_(len(missing))
    cache.num_indices.fill_(num_fetch)

    usage = slot_usage.tolist()
    for idx in range(num_fetch):
        expert = missing[idx]
        victim = min(range(slot_ids.numel()), key=lambda s: (usage[s], s))
        old_id = int(slot_ids[victim].item())
        if old_id >= 0:
            cache.slot_for_id.view(-1)[old_id] = -1
        slot_ids[victim] = layer_id * cache.num_experts + expert
        cache.slot_for_id[layer_id, expert] = victim
        slot_usage[victim] = step
        usage[victim] = step
        cache.evict_slots[idx] = victim
        cache.src_indices[idx] = expert  # layer-local row

    if _HYBRID_FETCH_BY_RECENCY:
        for expert in seen:
            cache.expert_recency[layer_id, expert] = step

    # Overflow misses keep slot_for_id == -1, so the rewrite below yields -1 for them.
    flat = expert_ids.view(-1)
    for i in range(flat.numel()):
        flat[i] = int(cache.slot_for_id[layer_id, int(flat[i].item())].item())


def _lrfu_ensure_cpu(cache, layer_id: int, expert_ids: torch.Tensor) -> None:
    """CPU reference mirror of the lrfu kernel: decisions bit-identical to the GPU path
    (see tests/moe/test_lrfu_policy.py). Phase order matches the kernel: dedup and hit
    bump, frequency bump then aging, victims by (usage + weight x freq, slot), id rewrite,
    stats."""
    slot_ids, slot_usage = cache.slot_pool_state(layer_id)
    E = cache.num_experts
    base = layer_id * E
    flat = expert_ids.view(-1)
    seen: list[int] = []
    for e in flat.tolist():
        if e not in seen:
            seen.append(e)
    step = int(cache.step.item()) + 1
    cache.step.fill_(step)
    slot_for_id = cache.slot_for_id.view(-1)

    missing = sorted(e for e in seen if int(slot_for_id[base + e]) == -1)
    for e in seen:
        s = int(slot_for_id[base + e])
        if s >= 0:
            slot_usage[s] = step
    cache.num_indices.fill_(len(missing))

    for e in seen:
        cache.expert_freq[base + e] += 1
    calls = int(cache.layer_calls[layer_id]) + 1
    cache.layer_calls[layer_id] = calls
    if calls % cache.age_period == 0:
        cache.expert_freq[base:base + E] >>= 1

    freq = cache.expert_freq.tolist()
    usage = slot_usage.tolist()
    id_of_slot = slot_ids.tolist()
    forecast = cache.forecast.tolist() if cache.forecast is not None else None

    def key(s: int):
        if usage[s] == step:  # routed this call: not evictable
            return None
        oid = id_of_slot[s]
        f = freq[oid] if oid >= 0 else 0
        bonus = int(forecast[oid]) if (forecast is not None and oid >= 0) else 0
        return usage[s] + f * cache.freq_weight + bonus

    keys = [key(s) for s in range(slot_ids.numel())]
    pool = cache.pool_state
    num_disk = 0
    for i, e in enumerate(missing):  # ascending id, the kernel's rank order
        victim = min(
            (s for s in range(slot_ids.numel()) if keys[s] is not None),
            key=lambda s: (keys[s], s),
        )
        old = id_of_slot[victim]
        if old >= 0:
            slot_for_id[old] = -1
        id_of_slot[victim] = base + e
        slot_ids[victim] = base + e
        slot_for_id[base + e] = victim
        slot_usage[victim] = step
        usage[victim] = step
        keys[victim] = None
        cache.evict_slots[i] = victim
        if pool is not None:
            h = int(pool.host_slot[base + e])
            cache.src_indices[i] = h  # pool row, or -1 until the host patches it
            if h < 0:
                pool.disk_ids[num_disk] = base + e
                pool.disk_pos[num_disk] = i
                num_disk += 1
        else:
            cache.src_indices[i] = e  # layer-local row
    if pool is not None:
        pool.num_disk.fill_(num_disk)

    for i in range(flat.numel()):
        flat[i] = int(slot_for_id[base + int(flat[i])])

    if cache.collect_stats:
        cache.lru_stats[layer_id, Stat.ACTIVE] += len(seen)
        cache.lru_stats[layer_id, Stat.MISS] += len(missing)
        cache.lru_stats[layer_id, Stat.CALLS] += 1



# ---------------------------------------------------------------------------------------------
# Prefetch admission (router-reuse prefetch, lrfu only)
# ---------------------------------------------------------------------------------------------


@triton.jit(do_not_specialize=["KP", "budget", "num_cached", "id_base", "target_offset", "freq_weight"])
def _prefetch_admit_kernel(
    pred_ptr, slot_of_id_ptr, id_of_slot_ptr, usage_ptr, step_ptr, freq_ptr,
    dst_ptr, src_ptr, num_ptr, host_slot_ptr, count_ptr, forecast_ptr,
    KP, budget, num_cached, id_base, target_offset, freq_weight,
    BLOCK_KP: tl.constexpr, BLOCK_C: tl.constexpr,
    USE_POOL: tl.constexpr, COUNT: tl.constexpr, USE_FORECAST: tl.constexpr,
):
    """Admit up to ``budget`` predicted experts of a later call into victim slots.

    ``pred`` holds layer-local expert ids for the target layer, best first. A predicted
    expert that is already resident is protected; the first ``budget`` non-resident ones
    (with a pool row, under ``USE_POOL``) take victims chosen exactly like the lrfu kernel
    (lowest usage + freq_weight x decayed count, then lowest slot). Protection is a usage
    stamp of the target call's step: until then the slot's key is above every other, and on
    the target call it equals ``step``, which the lrfu kernel never evicts. The copy plan
    (``dst`` slots, ``src`` rows, ``num``) is fixed-shape for the side-stream gather."""
    step = tl.load(step_ptr)
    tgt = step + target_offset
    j = tl.arange(0, BLOCK_KP)
    jm = j < KP
    e = tl.load(pred_ptr + j, mask=jm, other=-1)
    # -1 pads; a repeated id counts once (its first position), so one expert never takes two slots
    earlier = (e[:, None] == e[None, :]) & (j[None, :] < j[:, None]) & jm[None, :]
    valid = jm & (e >= 0) & (tl.sum(earlier.to(tl.int32), axis=1) == 0)
    fid = id_base + tl.where(valid, e, 0)
    slot = tl.load(slot_of_id_ptr + fid, mask=valid, other=-1)
    resident = valid & (slot >= 0)
    u_old = tl.load(usage_ptr + slot, mask=resident, other=0)
    tl.store(usage_ptr + slot, tl.maximum(u_old, tgt), mask=resident)
    cand = valid & (slot < 0)
    h = tl.zeros([BLOCK_KP], dtype=tl.int32)
    if USE_POOL:
        h = tl.load(host_slot_ptr + fid, mask=cand, other=-1)
        cand = cand & (h >= 0)
    rank = tl.cumsum(cand.to(tl.int32), axis=0) - 1
    n = tl.minimum(tl.sum(cand.to(tl.int32)), budget)
    # the protection stores must land before the key vector is loaded
    tl.debug_barrier()
    if n > 0:
        c = tl.arange(0, BLOCK_C)
        cmask = c < num_cached
        u = tl.load(usage_ptr + c, mask=cmask, other=0).to(tl.int64)
        oid = tl.load(id_of_slot_ptr + c, mask=cmask, other=-1)
        f = tl.load(freq_ptr + oid, mask=cmask & (oid >= 0), other=0).to(tl.int64)
        key = u + f * freq_weight
        if USE_FORECAST:
            key += tl.load(forecast_ptr + oid, mask=cmask & (oid >= 0), other=0).to(tl.int64)
        keymax = tl.full([BLOCK_C], 0x7FFFFFFFFFFFFFFF, tl.int64)
        evictable = (u < step) & cmask
        key = tl.where(evictable, key, keymax)
        # never take a protected slot: admit at most as many experts as there are victims
        n = tl.minimum(n, tl.sum(evictable.to(tl.int32)))
        for i in tl.range(n):
            victim = tl.argmin(key, axis=0).to(tl.int32)
            old = tl.load(id_of_slot_ptr + victim)
            if old >= 0:
                tl.store(slot_of_id_ptr + old, -1)
            sel = (rank == i) & cand
            ee = tl.sum(tl.where(sel, fid, 0))
            tl.store(id_of_slot_ptr + victim, ee)
            tl.store(slot_of_id_ptr + ee, victim)
            tl.store(usage_ptr + victim, tgt)
            tl.store(dst_ptr + i, victim)
            if USE_POOL:
                tl.store(src_ptr + i, tl.sum(tl.where(sel, h, 0)))
            else:
                tl.store(src_ptr + i, ee - id_base)
            key = tl.where(c == victim, keymax, key)
    tl.store(num_ptr, n.to(tl.int64))
    if COUNT:
        tl.atomic_add(count_ptr, n.to(tl.int64))


def prefetch_admit(cache, target_layer: int, pred: torch.Tensor, dst: torch.Tensor, src: torch.Tensor,
                   num: torch.Tensor, budget: int, target_offset: int = 1, count: torch.Tensor | None = None) -> None:
    """Admit up to ``budget`` of ``pred`` (int32 layer-local ids of ``target_layer``, best
    first) into victim slots and write the gather plan; see ``_prefetch_admit_kernel``.
    ``target_offset`` is how many ensure calls ahead the target is (1 = the next layer)."""
    if cache.cache_policy != "lrfu":
        raise ValueError("expert prefetch needs --moe-cache-policy lrfu (it shares the lrfu victim key)")
    if not pred.is_cuda:
        return _prefetch_admit_cpu(cache, target_layer, pred, dst, src, num, budget, target_offset, count)
    slot_ids, slot_usage = cache.slot_pool_state(target_layer)
    pool = cache.pool_state
    block_c = triton.next_power_of_2(slot_ids.numel())
    _prefetch_admit_kernel[(1,)](
        pred, cache.slot_for_id.view(-1), slot_ids, slot_usage, cache.step, cache.expert_freq,
        dst, src, num, pool.host_slot if pool else None, count, cache.forecast,
        pred.numel(), budget, slot_ids.numel(), target_layer * cache.num_experts, target_offset, cache.freq_weight,
        BLOCK_KP=triton.next_power_of_2(max(pred.numel(), 2)),
        BLOCK_C=block_c,
        USE_POOL=pool is not None,
        COUNT=count is not None,
        USE_FORECAST=cache.forecast is not None,
        num_warps=_lrfu_num_warps(block_c),
    )


def _prefetch_admit_cpu(cache, target_layer, pred, dst, src, num, budget, target_offset=1, count=None) -> None:
    """CPU reference of ``_prefetch_admit_kernel``: the same decisions, element by element."""
    slot_ids, slot_usage = cache.slot_pool_state(target_layer)
    E = cache.num_experts
    base = target_layer * E
    step = int(cache.step.item())
    tgt = step + target_offset
    slot_for_id = cache.slot_for_id.view(-1)
    pool = cache.pool_state
    cands = []
    seen = set()
    for e in pred.view(-1).tolist():
        if e < 0 or e in seen:
            continue  # -1 pads; a repeated id counts once
        seen.add(e)
        fid = base + int(e)
        s = int(slot_for_id[fid])
        if s >= 0:
            slot_usage[s] = max(int(slot_usage[s]), tgt)
        elif pool is None or int(pool.host_slot[fid]) >= 0:
            cands.append(fid)
    n = min(len(cands), budget)
    if n:
        usage = slot_usage.tolist()
        freq = cache.expert_freq.tolist()
        id_of_slot = slot_ids.tolist()
        keys = []
        for s in range(slot_ids.numel()):
            if usage[s] >= step:
                keys.append(None)
            else:
                oid = id_of_slot[s]
                bonus = int(cache.forecast[oid]) if (cache.forecast is not None and oid >= 0) else 0
                keys.append(usage[s] + (freq[oid] if oid >= 0 else 0) * cache.freq_weight + bonus)
        n = min(n, sum(k is not None for k in keys))
        for i in range(n):
            victim = min((s for s in range(slot_ids.numel()) if keys[s] is not None), key=lambda s: (keys[s], s))
            old = id_of_slot[victim]
            if old >= 0:
                slot_for_id[old] = -1
            fid = cands[i]
            id_of_slot[victim] = fid
            slot_ids[victim] = fid
            slot_for_id[fid] = victim
            slot_usage[victim] = tgt
            keys[victim] = None
            dst[i] = victim
            src[i] = int(pool.host_slot[fid]) if pool is not None else fid - base
    num.fill_(n)
    if count is not None:
        count += n

def _materialize_layer_gpu(cache, layer_id: int) -> None:
    block = triton.next_power_of_2(max(cache.num_experts, cache.cache_size))
    _materialize_layer_kernel[(1,)](
        cache.slot_for_id,
        cache.id_of_slot,
        cache.usage,
        cache.step,
        cache.evict_slots,
        cache.src_indices,
        cache.num_indices,
        layer_id,
        cache.num_experts,
        cache.cache_size,
        BLOCK=block,
    )


def _reset_cache_gpu(cache) -> None:
    block = 256
    total_ids = cache.num_layers * cache.num_experts
    grid = (triton.cdiv(max(total_ids, cache.cache_size), block),)
    _reset_cache_kernel[grid](
        cache.slot_for_id,
        cache.id_of_slot,
        cache.usage,
        cache.step,
        cache.active_mask,
        cache.num_indices,
        total_ids,
        cache.num_experts,
        cache.cache_size,
        BLOCK=block,
    )


@triton.jit
def _reset_cache_kernel(
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    active_mask_ptr,
    num_indices_ptr,
    total_ids: tl.constexpr,
    num_experts: tl.constexpr,
    cache_size: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(slot_for_id_ptr + off, -1, mask=off < total_ids)
    tl.store(id_of_slot_ptr + off, -1, mask=off < cache_size)
    tl.store(usage_ptr + off, 0, mask=off < cache_size)
    tl.store(active_mask_ptr + off, 0, mask=off < num_experts)
    if tl.program_id(0) == 0:
        tl.store(step_ptr, 0)
        tl.store(num_indices_ptr, 0)


@triton.jit
def _materialize_layer_kernel(
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    evict_slots_ptr,
    src_indices_ptr,
    num_indices_ptr,
    layer_id: tl.constexpr,
    num_experts: tl.constexpr,
    cache_size: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    expert_mask = off < num_experts
    slot_mask = off < cache_size
    slot = off

    base = layer_id * num_experts
    old_id = tl.load(id_of_slot_ptr + slot, mask=slot_mask, other=-1)
    # Flat ids make "belongs to this layer" a range check instead of a field compare.
    same_layer = slot_mask & (old_id >= base) & (old_id < base + num_experts)
    tl.store(id_of_slot_ptr + slot, -1, mask=same_layer)
    tl.store(usage_ptr + slot, 0, mask=same_layer)

    old_valid = expert_mask & (old_id >= 0) & (~same_layer)
    tl.store(slot_for_id_ptr + old_id, -1, mask=old_valid)

    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)
    tl.store(id_of_slot_ptr + slot, base + off, mask=expert_mask)
    tl.store(slot_for_id_ptr + base + off, slot, mask=expert_mask)
    tl.store(usage_ptr + slot, step, mask=expert_mask)
    tl.store(evict_slots_ptr + off, slot, mask=expert_mask)
    tl.store(src_indices_ptr + off, off, mask=expert_mask)  # layer-local row
    tl.store(num_indices_ptr, num_experts)




@triton.jit(do_not_specialize=["layer_id", "num_active", "max_fetch", "fetch_frac_q16", "fetch_cap", "cache_size", "id_of_slot_ptr", "usage_ptr"])
def _ensure_experts_hybrid_kernel(
    expert_ids_ptr,
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    active_mask_ptr,
    evict_slots_ptr,
    src_indices_ptr,
    num_indices_ptr,
    num_missing_full_ptr,
    expert_recency_ptr,
    weights_ptr,
    cpu_ids_ptr,
    gpu_w_ptr,
    stats_ptr,
    stats_layer_ptr,
    layer_id,
    num_active,
    max_fetch,
    fetch_frac_q16,
    fetch_cap,
    num_experts: tl.constexpr,
    cache_size,
    seed,
    BLOCK_E: tl.constexpr,
    BLOCK_A: tl.constexpr,
    CHUNK: tl.constexpr,
    SMALL: tl.constexpr,
    BY_RECENCY: tl.constexpr,
    ROUND: tl.constexpr,
    CLAMP: tl.constexpr,
    STATS: tl.constexpr,
):
    """Capped-fetch timestamp-LRU (hybrid backend).

    Same as ``_ensure_experts_lru_v2_kernel`` but only ``min(num_missing, max_fetch)``
    missing experts are evicted-into / scheduled for copy; the overflow misses stay
    non-resident, so Phase 3 rewrites their positions to -1 (the layer computes those on
    the CPU). ``fetch_frac_q16`` > 0 (Q16 fixed point) replaces the fixed cap with the
    bandwidth-matched split ``~frac * num_missing`` (see the Phase-1 comment), computed
    in-kernel because ``num_missing`` only exists device-side (CUDA graph). ``num_indices``
    = the capped fetch count (copy_missing), ``num_missing_full`` = the pre-cap miss count
    (stats).

    Which misses to fetch is the cap policy. ``BY_RECENCY`` (default) fetches the experts
    most-recently active before this step (LRU on the expert, via ``expert_recency``),
    breaking ties toward the lower expert id -- this prioritizes *recurring* misses for
    caching, lowering the steady miss rate. Otherwise the lowest expert ids are fetched
    (``missing_rank``), the original routing-blind heuristic.

    Victims are the least-used slots, ties to the lowest slot. Every usage is at most the
    step before this launch, so the hit slots stamped with ``step`` in Phase 1 are never
    picked. A pool of at most CHUNK slots stays in registers (SMALL); a larger one is scanned
    from memory in CHUNK tiles per victim."""
    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)
    base = layer_id * num_experts

    # ---- Phase 1: active + missing over experts ----
    off_e = tl.arange(0, BLOCK_E)
    e_mask = off_e < num_experts
    off_a = tl.arange(0, BLOCK_A)
    a_mask = off_a < num_active
    e_vec = tl.load(expert_ids_ptr + off_a, mask=a_mask, other=0)
    is_active = tl.histogram(e_vec, BLOCK_E, mask=a_mask) > 0
    # FIXME: Remove once Triton 3.8 is unsupported. Its AMD backend folds histogram counts > 0 to false.
    # https://github.com/triton-lang/triton/pull/11246
    if torch.version.hip is not None and tl.constexpr(triton.__version__).startswith("3.8."):
        is_active = tl.histogram(e_vec, BLOCK_E, mask=a_mask) != 0
    tl.store(active_mask_ptr + off_e, is_active.to(tl.int32), mask=e_mask)
    slot = tl.load(slot_for_id_ptr + base + off_e, mask=e_mask, other=-1)
    is_missing = is_active & (slot == -1) & e_mask
    num_missing = tl.sum(is_missing.to(tl.int32))
    # Cap the fetches; the overflow misses are computed on the CPU (left non-resident).
    if fetch_frac_q16 > 0:
        # Bandwidth-matched split (fetch_frac = pcie_bw / cpu_bw): fetch time scales with
        # F * (1 - frac), CPU time with (M - F) * frac; they balance at F = frac * M. Pick
        # the integer neighbor that minimizes the slower (max) side of the overlap.
        lo = (num_missing * fetch_frac_q16) >> 16
        if ROUND == 1:
            # step is unique per launch, so each (layer, step) draws its own number
            rem = (num_missing * fetch_frac_q16) & 0xFFFF
            u = tl.rand(seed, (step & 0x7FFFFFFF).to(tl.int32))
            max_fetch = lo + ((u * 65536.0) < rem.to(tl.float32)).to(tl.int32)
        elif ROUND == 2:
            max_fetch = (num_missing * fetch_frac_q16 + 0xFFFF) >> 16
        else:
            cost_lo = tl.maximum(lo * ((1 << 16) - fetch_frac_q16), (num_missing - lo) * fetch_frac_q16)
            cost_hi = tl.maximum(
                (lo + 1) * ((1 << 16) - fetch_frac_q16), (num_missing - lo - 1) * fetch_frac_q16
            )
            max_fetch = tl.where(cost_lo <= cost_hi, lo, lo + 1)
    is_hit = is_active & (slot >= 0)
    # a pool smaller than num_experts may hold fewer free slots than misses
    num_fetch = tl.minimum(tl.minimum(num_missing, tl.minimum(max_fetch, fetch_cap)), cache_size - tl.sum(is_hit.to(tl.int32)))
    tl.store(num_missing_full_ptr, num_missing.to(tl.int64))
    tl.store(num_indices_ptr, num_fetch.to(tl.int64))
    tl.store(usage_ptr + slot, step, mask=is_hit)

    # ---- Phase 2: evict victims by argmin(usage), only for the capped fetches ----
    if num_fetch > 0:
        # Fetch-selection priority: encode (recency desc, id asc) into one strictly-ordered
        # score so argmax has no ties (rec deltas are multiples of num_experts; the id term
        # spans only [0, num_experts), so it can only break exact-recency ties). Only the
        # fetch path reads it, so a nofetch step skips the 256-wide recency load.
        if BY_RECENCY:
            rec = tl.load(expert_recency_ptr + base + off_e, mask=e_mask, other=-1).to(tl.int64)
            score = tl.where(
                is_missing, rec * num_experts + (num_experts - 1 - off_e), -1152921504606846976
            ).to(tl.int64)
        else:
            missing_rank = tl.cumsum(is_missing.to(tl.int32)) - 1
        off_k = tl.arange(0, CHUNK)
        tl.debug_barrier()  # the scan below must see the hit stamps
        if SMALL:
            u_reg = tl.load(usage_ptr + off_k, mask=off_k < cache_size, other=9223372036854775807).to(tl.int64)
        for i in tl.range(num_fetch):
            if SMALL:
                victim = tl.argmin(u_reg, axis=0).to(tl.int32)
                u_reg = tl.where(off_k == victim, step, u_reg)
            else:
                best_u = tl.full((), 9223372036854775807, tl.int64)
                best_s = tl.full((), 0, tl.int32)
                for c0 in tl.range(0, cache_size, CHUNK):
                    offs = c0 + off_k
                    uu = tl.load(usage_ptr + offs, mask=offs < cache_size, other=9223372036854775807).to(tl.int64)
                    cmin = tl.min(uu, axis=0)
                    carg = (tl.argmin(uu, axis=0) + c0).to(tl.int32)
                    take = cmin < best_u
                    best_s = tl.where(take, carg, best_s)
                    best_u = tl.where(take, cmin, best_u)
                victim = best_s
            old_id = tl.load(id_of_slot_ptr + victim)
            if old_id >= 0:
                tl.store(slot_for_id_ptr + old_id, -1)
            if BY_RECENCY:
                e = tl.argmax(score, axis=0).to(tl.int32)
                score = tl.where(off_e == e, -1152921504606846976, score)
            else:
                e = tl.sum(tl.where((missing_rank == i) & is_missing, off_e, 0))
            tl.store(id_of_slot_ptr + victim, base + e)
            tl.store(slot_for_id_ptr + base + e, victim)
            tl.store(usage_ptr + victim, step)
            tl.store(evict_slots_ptr + i, victim)
            tl.store(src_indices_ptr + i, e)  # layer-local row
            tl.debug_barrier()  # the next scan must see this victim's stamp
    tl.debug_barrier()  # Phase 3 reads slot_for_id entries written above

    # ---- Phase 3: rewrite expert_ids -> slot id (hit/fetched) or -1 (overflow -> CPU) ----
    # e_vec is the pre-rewrite routing: Phase 2 only mutates slot state, and all routes
    # are read below before the in-place store.
    s_vec = tl.load(slot_for_id_ptr + base + e_vec, mask=a_mask, other=-1)
    w_vec = tl.load(weights_ptr + off_a, mask=a_mask, other=0.0)
    on_gpu = s_vec >= 0
    tl.store(cpu_ids_ptr + off_a, tl.where(on_gpu, -1, e_vec), mask=a_mask)
    tl.store(gpu_w_ptr + off_a, tl.where(on_gpu, w_vec, 0.0), mask=a_mask)
    if CLAMP:
        s_vec = tl.maximum(s_vec, 0)
    tl.store(expert_ids_ptr + off_a, s_vec, mask=a_mask)

    # stats_ptr: (missing, fetched, active, calls); stats_layer_ptr: the same per layer, [num_layers, 4]
    if STATS:
        n_active = tl.sum((is_active & e_mask).to(tl.int64))
        tl.store(stats_ptr + 0, tl.load(stats_ptr + 0) + num_missing)
        tl.store(stats_ptr + 1, tl.load(stats_ptr + 1) + num_fetch)
        tl.store(stats_ptr + 2, tl.load(stats_ptr + 2) + n_active)
        tl.store(stats_ptr + 3, tl.load(stats_ptr + 3) + 1)
        row = stats_layer_ptr + layer_id * 4
        tl.store(row + 0, tl.load(row + 0) + num_missing)
        tl.store(row + 1, tl.load(row + 1) + num_fetch)
        tl.store(row + 2, tl.load(row + 2) + n_active)
        tl.store(row + 3, tl.load(row + 3) + 1)

    # Bump every active expert's recency to this step (LRU on the expert): an overflow miss
    # computed on the CPU now ranks high if it recurs, so it gets fetched next time.
    if BY_RECENCY:
        step_vec = tl.zeros((BLOCK_E,), dtype=tl.int64) + step
        tl.store(expert_recency_ptr + base + off_e, step_vec, mask=is_active & e_mask)


@triton.jit(do_not_specialize=["threshold"])
def _prefill_hit_compact_kernel(
    slot_ptr,     # [num_experts] int32: this layer's slot_for_id row
    dst_ptr,      # [num_experts] int32 out: buffer rows (expert ids), compacted
    src_ptr,      # [num_experts] int32 out: pool-local slots, compacted
    num_ptr,      # [1] int64 out: hit count
    threshold,    # first pool-local slot outside the staging buffers
    num_experts,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    lane = offs < num_experts
    slots = tl.load(slot_ptr + offs, mask=lane, other=-1)
    is_hit = lane & (slots >= threshold)
    pos = tl.cumsum(is_hit.to(tl.int32)) - 1
    tl.store(dst_ptr + pos, offs.to(tl.int32), mask=is_hit)
    tl.store(src_ptr + pos, slots, mask=is_hit)
    tl.store(num_ptr, tl.sum(is_hit.to(tl.int64)))


@triton.jit
def _lrfu_phase1(query_ptr, slot_of_id_ptr, usage_ptr, num_copy_ptr, step, K,
                BLOCK_K: tl.constexpr, id_base):
    """flashlib's lru_ensure phase 1, copied so the lrfu kernel needs no private import:
    dedup the query, split hit/miss, rank the misses by id, bump hits to ``step``."""
    k = tl.arange(0, BLOCK_K)
    kmask = k < K
    q = tl.load(query_ptr + k, mask=kmask, other=-1) + id_base
    s = tl.load(slot_of_id_ptr + q, mask=kmask, other=-1)
    hit = kmask & (s >= 0)
    miss = kmask & (s == -1)
    same = (
        (q[:, None] == q[None, :])
        & (k[:, None] > k[None, :])
        & kmask[:, None]
        & kmask[None, :]
    )
    first = kmask & (tl.sum(same.to(tl.int32), axis=1) == 0)
    first_miss = miss & first
    smaller = (q[None, :] < q[:, None]) & first_miss[None, :]
    rank = tl.sum(smaller.to(tl.int32), axis=1)
    num_missing = tl.sum(first_miss.to(tl.int32))
    tl.store(num_copy_ptr, num_missing.to(tl.int64))
    tl.store(usage_ptr + s, step, mask=hit)
    return q, kmask, miss, first, first_miss, rank, num_missing, tl.where(hit, s, -1)


@triton.jit(do_not_specialize=["K", "num_cached", "id_base", "layer_id", "age_period", "freq_weight"])
def _lrfu_ensure_kernel(
    query_ptr, slot_of_id_ptr, id_of_slot_ptr, usage_ptr, step_ptr,
    freq_ptr, calls_ptr,
    out_ptr, src_ptr, dst_ptr, num_copy_ptr, stats_ptr,
    host_slot_ptr, disk_ids_ptr, disk_pos_ptr, num_disk_ptr, forecast_ptr,
    K, num_cached, id_base, layer_id, age_period, freq_weight,
    num_experts: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_E: tl.constexpr,
    COLLECT_STATS: tl.constexpr, USE_POOL: tl.constexpr,
    USE_FORECAST: tl.constexpr,
):
    """lrfu admission: flashlib's sequential lru_ensure with victims ordered by
    (last-touch step + freq_weight x decayed expert frequency, slot) instead of (step, slot).
    One decayed activation count is worth ``freq_weight`` steps of recency; ``freq_weight``
    0 reproduces lru_ensure bit for bit (the equivalence test).

    Phase 1b bumps the counter of every distinct routed expert and halves the layer's
    counters every ``age_period`` calls, in-kernel so the decision stays data-dependent
    on device and CUDA-graph replays keep aging.

    ``USE_POOL``: the copy source is a host pool addressed by pool row, not the layer's
    bank addressed by expert id. Each miss looks up ``host_slot[id]``: a resident expert
    writes its pool row into ``src_indices``; a disk-only one writes -1 and lands in the
    fixed-shape report (``disk_ids`` flat ids, ``disk_pos`` plan positions, ``num_disk``)
    for the host to fetch and patch before the copy runs."""
    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)
    q, kmask, miss, first, first_miss, rank, num_missing, out = _lrfu_phase1(
        query_ptr, slot_of_id_ptr, usage_ptr, num_copy_ptr, step, K, BLOCK_K, id_base)

    # phase 1b: distinct ids only, so the read-modify-write below never races itself
    f_old = tl.load(freq_ptr + q, mask=first, other=0)
    tl.store(freq_ptr + q, f_old + 1, mask=first)
    calls = tl.load(calls_ptr + layer_id) + 1
    tl.store(calls_ptr + layer_id, calls)
    tl.debug_barrier()
    if calls % age_period == 0:
        e = tl.arange(0, BLOCK_E)
        emask = e < num_experts
        f = tl.load(freq_ptr + id_base + e, mask=emask, other=0)
        tl.store(freq_ptr + id_base + e, f >> 1, mask=emask)
    # the hit bump in phase 1 and the stores above must land before phase 2 reloads
    tl.debug_barrier()

    if num_missing > 0:
        c = tl.arange(0, BLOCK_C)
        cmask = c < num_cached
        u = tl.load(usage_ptr + c, mask=cmask, other=0).to(tl.int64)
        oid = tl.load(id_of_slot_ptr + c, mask=cmask, other=-1)
        f = tl.load(freq_ptr + oid, mask=cmask & (oid >= 0), other=0).to(tl.int64)
        key = u + f * freq_weight
        if USE_FORECAST:
            # a forecaster's bonus (steps of recency) for experts it expects soon
            key += tl.load(forecast_ptr + oid, mask=cmask & (oid >= 0), other=0).to(tl.int64)
        keymax = tl.full([BLOCK_C], 0x7FFFFFFFFFFFFFFF, tl.int64)
        key = tl.where((u == step) | (~cmask), keymax, key)
        num_disk = tl.zeros((), dtype=tl.int32)
        for i in tl.range(num_missing):
            victim = tl.argmin(key, axis=0).to(tl.int32)
            old = tl.load(id_of_slot_ptr + victim)
            if old >= 0:
                tl.store(slot_of_id_ptr + old, -1)
            e = tl.sum(tl.where((rank == i) & first_miss, q, 0))
            tl.store(id_of_slot_ptr + victim, e)
            tl.store(slot_of_id_ptr + e, victim)
            tl.store(usage_ptr + victim, step)
            tl.store(dst_ptr + i, victim)
            if USE_POOL:
                h = tl.load(host_slot_ptr + e)
                tl.store(src_ptr + i, h)  # pool row, or -1 until the host patches it
                if h < 0:
                    tl.store(disk_ids_ptr + num_disk, e)
                    tl.store(disk_pos_ptr + num_disk, i)
                    num_disk += 1
            else:
                tl.store(src_ptr + i, e - id_base)  # back to the layer-local id space
            out = tl.where((rank == i) & miss, victim, out)
            key = tl.where(c == victim, keymax, key)
        if USE_POOL:
            tl.store(num_disk_ptr, num_disk.to(tl.int64))
    else:
        if USE_POOL:
            tl.store(num_disk_ptr, 0)

    tl.store(out_ptr + tl.arange(0, BLOCK_K), out, mask=kmask)
    if COLLECT_STATS:
        # one vectorised atomic over the three columns (ACTIVE, MISS, CALLS)
        si = tl.arange(0, 4)
        v = tl.where(si == 0, tl.sum(first.to(tl.int32)), tl.where(si == 1, num_missing, 1))
        tl.atomic_add(stats_ptr + si, v.to(tl.int64), mask=si < 3)


def _lrfu_num_warps(block_c: int) -> int:
    # flashlib's rule for the register-resident scan: 4 warps, 8 from 2048 slots, more
    # only once a block would exceed about 32 elements per thread
    warps = 8 if block_c >= 2048 else 4
    return max(warps, min(triton.next_power_of_2(max(block_c // 1024, 1)), 32))


def _lrfu_ensure(cache, layer_id: int, expert_ids: torch.Tensor) -> None:
    """Launch the lrfu admission kernel for one layer (``expert_ids`` rewritten in place)."""
    k = expert_ids.numel()
    slot_ids, slot_usage = cache.slot_pool_state(layer_id)
    num_cached = slot_ids.numel()
    block_c = triton.next_power_of_2(num_cached)
    stats = cache.lru_stats[layer_id] if cache.collect_stats else None
    pool = cache.pool_state  # None under the per-layer bank source
    _lrfu_ensure_kernel[(1,)](
        expert_ids, cache.slot_for_id.view(-1), slot_ids, slot_usage, cache.step,
        cache.expert_freq, cache.layer_calls,
        expert_ids, cache.src_indices, cache.evict_slots, cache.num_indices, stats,
        pool.host_slot if pool else None, pool.disk_ids if pool else None,
        pool.disk_pos if pool else None, pool.num_disk if pool else None, cache.forecast,
        k, num_cached, layer_id * cache.num_experts, layer_id, cache.age_period, cache.freq_weight,
        num_experts=cache.num_experts,
        BLOCK_K=triton.next_power_of_2(k),
        BLOCK_C=block_c,
        BLOCK_E=triton.next_power_of_2(cache.num_experts),
        COLLECT_STATS=stats is not None,
        USE_POOL=pool is not None,
        USE_FORECAST=cache.forecast is not None,
        num_warps=_lrfu_num_warps(block_c),
    )
