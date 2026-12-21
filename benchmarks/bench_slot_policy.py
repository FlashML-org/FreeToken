"""Admission kernel cost: flashlib lru_ensure vs FreeToken's lrfu kernel under CUDA-graph replay.

Per (cache slots C, query width K, misses m) the bench warms a lru and a lrfu cache with the
same K distinct experts, captures one admission call into a graph, and before every replay
frees the slots of m of those experts host-side (not timed), so the replay admits exactly m
misses and K - m hits. The freed slots are the victims either way, so the timed work is the
policy's scan and install, not a particular eviction. Reported as microseconds per call,
median over --iters replays, graph launch included for both.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python python benchmarks/bench_slot_policy.py
"""

from __future__ import annotations

import argparse
import statistics

import torch
from flashlib.kernels.slot_cache import lru_ensure

from freetoken.moe.offload_cache import OffloadMoeCache
from freetoken.moe.offload_kernels import _lrfu_ensure


def _cache(policy: str, C: int, E: int) -> OffloadMoeCache:
    return OffloadMoeCache(
        num_layers=1, num_experts=E, cache_size=C, device=torch.device("cuda"),
        cache_policy=policy,
    )


def _call(cache: OffloadMoeCache, ids: torch.Tensor) -> None:
    if cache.cache_policy == "lrfu":
        _lrfu_ensure(cache, 0, ids)
    else:
        lru_ensure(
            ids, cache.slot_for_id.view(-1), cache.id_of_slot, cache.usage, cache.step, ids,
            cache.src_indices, cache.evict_slots, cache.num_indices, id_base=0,
        )


def time_policy(policy: str, C: int, K: int, m: int, iters: int) -> float:
    cache = _cache(policy, C, C)  # one slot per expert is the cache's floor; K <= C
    ids = torch.arange(K, dtype=torch.int32, device="cuda")
    static = ids.clone()
    slot_for_id = cache.slot_for_id.view(-1)

    def free_misses() -> None:
        # forget m of the warm experts so the next call misses exactly those
        static.copy_(ids)
        if m == 0:
            return
        slots = slot_for_id[ids[:m].long()].long()
        cache.id_of_slot[slots] = -1
        cache.usage[slots] = 0
        slot_for_id[ids[:m].long()] = -1

    _call(cache, static)  # warm-up: admits all K and compiles the kernel
    torch.cuda.synchronize()
    free_misses()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call(cache, static)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iters):
        free_misses()
        torch.cuda.synchronize()
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        assert int(cache.num_indices.item()) == m, (policy, C, K, m, int(cache.num_indices.item()))
        samples.append(start.elapsed_time(end) * 1e3)
    return statistics.median(samples)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--slots", default="512,1024,2048,4096")
    p.add_argument("--widths", default="6,48,192")
    p.add_argument("--misses", default="0,1,4,8")
    p.add_argument("--iters", type=int, default=200)
    args = p.parse_args()
    print(f"{'C':>6} {'K':>4} {'m':>3} {'lru_us':>8} {'lrfu_us':>8} {'delta_us':>9}")
    for C in map(int, args.slots.split(",")):
        for K in map(int, args.widths.split(",")):
            for m in map(int, args.misses.split(",")):
                if m > K:
                    continue
                lru = time_policy("lru", C, K, m, args.iters)
                lrfu = time_policy("lrfu", C, K, m, args.iters)
                print(f"{C:>6} {K:>4} {m:>3} {lru:>8.2f} {lrfu:>8.2f} {lrfu - lru:>+9.2f}")


if __name__ == "__main__":
    main()
