"""NVMe read throughput of the expert row reader (``ExpertStore``) against the whole-tensor
FTW reader, on a synthetic file so no checkpoint is needed.

Writes ``--gib`` GiB of random bytes under ``--dir`` (an NVMe mount), then times three ways of
reading it: ``FTWReader``-style chunked preadv into one buffer (the bank-load path), and
``ExpertStore`` reading it as ``--row-mib`` MiB rows in random order with io_uring and with the
pread pool. Random-order rows are what the host pool fills with. Reports GB/s (decimal).

    python benchmarks/bench_expert_store.py --dir /mnt/nvme --gib 4 --row-mib 12.75
"""

from __future__ import annotations

import argparse
import os
import time

import torch

from freetoken.checkpoint.ftw import ALIGN, _pread_into
from freetoken.kernel import _row_store
from freetoken.moe.host_banks import HostBank


def _drop_cache(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def bench_preadv(path: str, nbytes: int, dst: torch.Tensor, workers: int = 16, chunk: int = 8 << 20) -> float:
    from concurrent.futures import ThreadPoolExecutor

    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECT", 0))
    mv = memoryview(dst.numpy())
    jobs = [(c, min(chunk, nbytes - c)) for c in range(0, nbytes, chunk)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: _pread_into(fd, mv[j[0]:j[0] + j[1]], j[0]), jobs))
    dt = time.perf_counter() - t0
    os.close(fd)
    return nbytes / dt / 1e9


def bench_store(path: str, nbytes: int, dst: torch.Tensor, row_bytes: int, use_io_uring: bool, chunk_bytes: int) -> float:
    store = _row_store.ExpertStore(paths=[path], use_io_uring=use_io_uring, chunk_bytes=chunk_bytes)
    rows = nbytes // row_bytes
    order = torch.randperm(rows)
    base = dst.data_ptr()
    reqs = torch.empty((rows, 5), dtype=torch.int64)
    for i, r in enumerate(order.tolist()):
        reqs[i] = torch.tensor([0, r * row_bytes, row_bytes, base + i * row_bytes, 0])
    t0 = time.perf_counter()
    store.stage(reqs.data_ptr(), rows)
    store.flush(0)
    dt = time.perf_counter() - t0
    return rows * row_bytes / dt / 1e9


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True)
    p.add_argument("--gib", type=float, default=4.0)
    p.add_argument("--row-mib", type=float, default=12.75)
    p.add_argument("--chunk-mib", type=int, default=4)
    args = p.parse_args()
    row_bytes = int(args.row_mib * (1 << 20)) // ALIGN * ALIGN
    nbytes = int(args.gib * (1 << 30)) // row_bytes * row_bytes
    path = os.path.join(args.dir, "bench_expert_store.bin")
    if not os.path.exists(path) or os.path.getsize(path) != nbytes:
        with open(path, "wb") as f:
            for _ in range(nbytes // (64 << 20)):
                f.write(os.urandom(64 << 20))
            f.write(os.urandom(nbytes % (64 << 20)))
    # direct reads need a page-aligned destination; a bare cudaHostAlloc or torch.empty is not
    bank = HostBank((nbytes,), torch.uint8, backing="cuda" if torch.cuda.is_available() else "mmap")
    dst = bank.tensor
    print(f"file {nbytes / 2**30:.2f} GiB, rows of {row_bytes / 2**20:.2f} MiB, chunk {args.chunk_mib} MiB")
    _drop_cache(path)
    print(f"preadv pool x16, 8 MiB chunks   : {bench_preadv(path, nbytes, dst):6.2f} GB/s")
    for io_uring in (True, False):
        _drop_cache(path)
        gbps = bench_store(path, nbytes, dst, row_bytes, io_uring, args.chunk_mib << 20)
        print(f"ExpertStore {'io_uring    ' if io_uring else 'pread pool  '}: {gbps:6.2f} GB/s (random rows)")


if __name__ == "__main__":
    main()
