"""TP4 Nano decode A/B. Run on idle GPUs with CUDA_DEVICE_ORDER=PCI_BUS_ID.

The resident case is an isolated benchmark. It reuses the cache allocation as
fixed expert storage and never changes policy in the service. Use --capture
under nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop.
"""
import argparse
import json
import time
from types import MethodType

import torch


def make_resident(engine):
    """Copy every local slice from the rank's existing NUMA bank into a fixed row."""
    from freetoken.layers import MoELayer

    cache = engine.moe_offload_cache
    split = engine.split_experts
    shard = split.shard
    bank = split.placement.bank_of(split.rank).interval
    assert shard.width == 1024 and bank.start <= shard.start < shard.stop <= bank.stop
    assert len(cache.pool_sizes) == 1 and not cache._raw_banks
    cache.rebuild(cache.num_layers * cache.num_experts)
    torch.set_num_threads(5)
    for layer in engine.model.experts:
        i = layer.layer_id
        expert_banks = {}
        for role, rows in cache.bank_caches.items():
            axis = 2 if role.startswith("up") else 1
            divisor = 1 if axis == 2 else (32 if role.endswith("_scale") else 2)
            start = (shard.start - bank.start) // divisor
            source = cache.bank_sources[role][i].narrow(axis, start, shard.width // divisor)
            dest = rows.narrow(0, i * cache.num_experts, cache.num_experts)
            assert source.shape == dest.shape and source.dtype == dest.dtype
            # Avoid a full second copy of a layer on device.
            for dst, src in zip(dest.split(32), source.split(32)):
                dst.copy_(src.contiguous())
            expert_banks[role] = dest
        layer._expert_banks = expert_banks
        layer._expert_alphas = None
        layer.routed_forward = MethodType(MoELayer.routed_forward, layer)


@torch.inference_mode()
def run(rank, args):
    from freetoken.core import Batch, Req
    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig
    from freetoken.engine.engine import Engine
    from freetoken.tokenizer.renderers import select_renderer
    from freetoken.utils.hf import load_tokenizer

    config = EngineConfig(
        args.model, DistributedInfo(rank, 4), torch.bfloat16, moe_strategy="offload",
        moe_host_pool="numa", expert_load="serial", moe_cache_size=10000,
        max_running_req=1, max_seq_len_override=8192, num_token_override=8192,
        attention_backend="triton", distributed_timeout=600,
    )
    tokenizer = load_tokenizer(args.model)
    prompt = select_renderer(tokenizer).render_ids(
        [{"role": "user", "content": "Count from 1 to 300, separated by commas. Do not skip any integers."}],
        [], {"reasoning_effort": "low"},
    )
    engine = Engine(config)
    cache = engine.moe_offload_cache
    cache.collect_stats = True
    dist = torch.distributed
    device = engine.device
    page = engine.page_table[0]
    page[:8192] = torch.arange(8192, dtype=torch.int32, device=device)

    def forward(ids, uid, start):
        end = len(ids)
        req = Req(torch.tensor(ids, dtype=torch.int32), 0, start, 1, uid, None, None)
        batch = Batch(reqs=[req], phase="decode" if start else "prefill")
        batch.padded_reqs = batch.reqs
        batch.input_ids = req.input_ids[start:].to(device)
        batch.positions = torch.arange(start, end, dtype=torch.int32, device=device)
        batch.out_loc = page[start:end]
        engine.attn_backend.prepare_metadata(batch)
        return engine.forward_logits(batch)

    def measure(name, uid, steps, capture=False):
        ids = list(prompt)
        logits = forward(ids, uid, 0)
        for _ in range(5):
            ids.append(logits.argmax().item())
            logits = forward(ids, uid, len(ids) - 1)
        cache.reset_stats()
        torch.cuda.synchronize()
        dist.barrier()
        if capture:
            if rank == 0:
                torch.cuda.cudart().cudaProfilerStart()
            dist.barrier()
        t0 = time.perf_counter()
        for _ in range(steps):
            ids.append(logits.argmax().item())
            logits = forward(ids, uid, len(ids) - 1)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        if capture:
            dist.barrier()
            if rank == 0:
                torch.cuda.cudart().cudaProfilerStop()
        if rank == 0:
            stats = cache.decode_miss_stats()
            print("NANO_AB", json.dumps(dict(
                case=name, steps=steps, ms_per_token=elapsed*1000/steps, tps=steps/elapsed,
                miss_rate=stats["miss_rate"], calls=stats["layer_calls"],
                free_GiB=torch.cuda.mem_get_info(device)[0]/2**30,
                peak_GiB=torch.cuda.max_memory_allocated(device)/2**30,
            )), flush=True)
        dist.barrier()
        return ids, logits.clone()

    try:
        baseline = measure("offload", 0, args.steps)
        warm = measure("offload_replay", 1, args.steps)
        if args.capture:
            measure("instrumented", 2, 5, True)
        assert baseline[0] == warm[0]
        torch.cuda.reset_peak_memory_stats(device)
        make_resident(engine)
        local = measure("resident", 3, args.steps)
        again = measure("resident_replay", 4, args.steps)
        assert baseline[0] == local[0] == again[0]
        torch.testing.assert_close(baseline[1], local[1], rtol=0, atol=0)
        print(f"NANO_AB rank {rank} identical greedy tokens and final logits", flush=True)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.steps <= 1024:
        parser.error("use 1 to 1024 timed decode steps")
    torch.multiprocessing.spawn(run, args=(args,), nprocs=4)
