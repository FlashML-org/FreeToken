# benchmarks

Run from the repo root with `PYTHONPATH=python:.`, pinned to one GPU
(`CUDA_VISIBLE_DEVICES=0`). Each script's `--help` / docstring has the details.

**`bench_load_weight_generic.py`** — expert-bank load time: serial vs parallel O_DIRECT
vs pre-repacked FTW, each mode in its own subprocess. Linux-only; stages the FTW under
`/var/tmp` (`--ftw-dir` overrides; roughly checkpoint-sized).

```bash
python benchmarks/bench_load_weight_generic.py --model /path/to/model
```

**`bench_offload_cache_copy.py`** — synthetic (no checkpoint): per-layer decode expert
copy cost (`ensure_experts` + `copy_missing`), swept over bank layout x cache slots x
batch size x miss rate.

```bash
python benchmarks/bench_offload_cache_copy.py
```

**`bench_slot_policy.py`** compares the flashlib LRU and FreeToken LRFU admission
kernels under CUDA graph replay. It varies the cache size, query width and number
of misses using synthetic inputs.

```bash
python benchmarks/bench_slot_policy.py
```

**`bench_expert_store.py`** measures NVMe read throughput of the expert row reader (io_uring
and pread pool) against the whole-tensor FTW reader, on a synthetic file, so it needs no
checkpoint.

```bash
python benchmarks/bench_expert_store.py --dir /mnt/nvme --gib 4 --row-mib 12.75
```

**`expert_forecaster/`** builds a prompt mix, captures routing traces and trains the
checkpoint `--moe-forecaster` loads; see [its README](expert_forecaster/README.md).

For host RAM vs PCIe bandwidth and the offload/hybrid backend pick, use `ft bench bw`
instead — it writes the JSON profile the engine reads. For end-to-end prefill / decode
speed of a served model, use [`ft bench serve`](../docs/cli.md#ft-bench-serve).
