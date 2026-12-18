from __future__ import annotations

import math
import os
from functools import cache
from typing import TYPE_CHECKING

import torch

from freetoken.utils.device import is_xpu

from . import jit

if TYPE_CHECKING:
    from collections.abc import Callable


DEFAULT_NUM_BLOCKS = 4
SKIP_FAST_INDEX_COPY_ENV = "FREETOKEN_SKIP_FAST_INDEX_COPY"
_TRUE_VALUES = {"1", "true", "yes", "on"}


def _skip_fast_index_copy_enabled() -> bool:
    return os.getenv(SKIP_FAST_INDEX_COPY_ENV, "").strip().lower() in _TRUE_VALUES


_NUM_THREADS = 1024
_GROUP_SIZE_XPU = 256
_PRIORITY_MODES = {None: 0, "high": 1, "normal": 2}


@cache
def _flag_kernel() -> int:
    (flag,) = jit.load("fast_index_copy.cu", ["update_copy_flag_kernel<std::int32_t>"])
    return flag


@cache
def _update_flag_fn() -> Callable[..., None]:
    return jit.host().update_copy_flag_bind(_flag_kernel())


@cache
def _copy_kernels(feature_size: int, worker_threads: int, worker_feature_size: int, num_block: int, wait: bool) -> list[int]:
    args = f"{feature_size},{worker_threads},{worker_feature_size},{_NUM_THREADS},{num_block},1,{'true' if wait else 'false'}"
    return jit.load("fast_index_copy.cu", [f"fast_index_copy<std::int{bits}_t,{args}>" for bits in (32, 64)])


@cache
def _fast_index_copy_fn(
    feature_size: int, worker_threads: int, worker_feature_size: int, num_block: int, priority: str | None
) -> Callable[..., None]:
    i32, i64 = _copy_kernels(feature_size, worker_threads, worker_feature_size, num_block, priority == "normal")
    flag = _flag_kernel() if priority == "high" else 0
    return jit.host().fast_index_copy_bind(
        i32, i64, flag, feature_size, _NUM_THREADS, num_block, _PRIORITY_MODES[priority]
    )


def _default_worker_threads(feature_size: int) -> int:
    if feature_size <= 1024:
        return 8
    if feature_size <= 2048:
        return 16
    return 32


def _shrink_worker_feature_size(feature_size: int, worker_feature_size: int) -> int:
    if feature_size < worker_feature_size:
        worker_feature_size = feature_size
    while feature_size % worker_feature_size != 0 and worker_feature_size > 128:
        worker_feature_size //= 2
    return worker_feature_size


def fast_index_copy_jit(
    dst: torch.Tensor,
    dst_indices: torch.Tensor,
    src: torch.Tensor,
    src_indices: torch.Tensor,
    num_indices: torch.Tensor | None = None,
    *,
    worker_threads: int | None = None,
    worker_feature_size: int = 2048,
    num_block: int | None = None,
    priority: str | None = None,
    sync_flag: torch.Tensor | None = None,
) -> None:
    num_dst_feature = math.prod(dst.shape[1:])
    num_src_feature = math.prod(src.shape[1:])
    assert num_src_feature == num_dst_feature

    # Debug/perf ablation: keep miss bookkeeping intact, but make the copy free to
    # approximate a zero-copy-miss runtime. Outputs are only meaningful if callers
    # already have valid cache contents for the requested indices.
    if _skip_fast_index_copy_enabled():
        return

    dst = dst.as_strided(size=(dst.size(0), num_dst_feature), stride=(num_dst_feature, 1))
    src = src.as_strided(size=(src.size(0), num_src_feature), stride=(num_src_feature, 1))

    feature_size = dst.size(-1) * dst.element_size()
    num_block = num_block or DEFAULT_NUM_BLOCKS
    worker_threads = worker_threads or _default_worker_threads(feature_size)
    worker_feature_size = _shrink_worker_feature_size(feature_size, worker_feature_size)
    assert worker_threads in (8, 16, 32)
    assert feature_size % worker_feature_size == 0

    assert priority in _PRIORITY_MODES
    fn = _fast_index_copy_fn(feature_size, worker_threads, worker_feature_size, num_block, priority)
    if priority is None:
        fn(dst, dst_indices, src, src_indices, num_indices)
        return
    assert sync_flag is not None
    fn(dst, dst_indices, src, src_indices, num_indices, sync_flag)


@cache
def _fast_index_copy_multi_fn(num_threads: int, blocks_per_bank: int) -> Callable[..., None]:
    names = [f"fast_index_copy_multi<std::int{bits}_t,{num_threads},{blocks_per_bank}>" for bits in (32, 64)]
    i32, i64 = jit.load("fast_index_copy.cu", names)
    return jit.host().fast_index_copy_multi_bind(i32, i64, num_threads, blocks_per_bank)

def default_blocks_per_bank(device: torch.device) -> int:
    """H2D gather grid width per bank. The link's bandwidth-delay product sets how many
    16B loads must be in flight: PCIe (~31 GB/s) saturates at ~4K threads/bank, NVLink-C2C
    (GH200, ~450 GB/s) needs ~32K (measured: 8x1024 -> 222, 32x1024 -> 412 GB/s)."""
    env = os.environ.get("FREETOKEN_H2D_BLOCKS_PER_BANK")
    if env is not None:
        blocks_per_bank = int(
            env
        )
        assert blocks_per_bank > 0, (
            "FREETOKEN_H2D_BLOCKS_PER_BANK must be greater than 0, "
            f"got {blocks_per_bank}"
        )
        return blocks_per_bank  # manual override (validate > 0)
    if any(k in torch.cuda.get_device_name(device) for k in ("GH200", "GB200", "GB300")):
        return 32
    return 8

def fast_index_copy_multi_jit(
    dst_ptrs: torch.Tensor,
    src_ptrs: torch.Tensor,
    feat_bytes: torch.Tensor,
    dst_indices: torch.Tensor,
    src_indices: torch.Tensor | None,
    num_indices: torch.Tensor | None = None,
    *,
    num_threads: int = 1024,
    blocks_per_bank: int = 8,
    wait_flag: int = 0,
) -> None:
    """Fused multi-bank index copy: copy the same rows for every bank in ONE launch.

    The copy is host->device PCIe-bandwidth bound (~31 GB/s measured, vs ~3 TB/s HBM), so what
    saturates the link is the TOTAL in-flight request count, blocks_per_bank*num_threads
    (~4096 threads/bank is the knee; blocks and threads are interchangeable -- 8x1024 ==
    16x512 == 4x1024 all measure the same across small/medium/large-expert workloads). PCIe
    is the bottleneck, not the GPU, so few blocks already feed it; the split only matters at
    the extreme (~100k+ threads bumps the zero-copy launch overhead). 8x1024 = 8192/bank sits
    ~2x past the knee. Launch count is one regardless of grid width, so the zero-copy launch-
    overhead win (and a strict >= over the legacy per-bank kernel across all workloads) holds.

    ``dst_ptrs``/``src_ptrs``/``feat_bytes`` are int64 [num_banks] device tensors built
    once by the caller (the per-bank slot-cache base addr, host-source base addr, and
    per-row byte size). Every bank's per-row byte size must be a multiple of 16, and the
    base addresses 16-byte aligned (true for contiguous torch allocations of these banks).

    ``src_indices`` None copies source row i to ``dst_indices[i]``. ``wait_flag``, a GPU-visible
    int64 address, makes every block first wait until it holds >= 1 (rows a CPU thread writes).
    """
    if _skip_fast_index_copy_enabled():
        return
    if is_xpu():
        if wait_flag:
            raise NotImplementedError("the XPU expert copy has no wait_flag")
        from freetoken.kernel import _fast_index_copy

        _fast_index_copy.fast_index_copy_multi(
            dst_ptrs, src_ptrs, feat_bytes, dst_indices, src_indices, num_indices, _GROUP_SIZE_XPU, blocks_per_bank
        )
        return
    _fast_index_copy_multi_fn(num_threads, blocks_per_bank)(
        dst_ptrs, src_ptrs, feat_bytes, dst_indices, src_indices, num_indices, wait_flag
    )


def update_copy_flag_jit(sync_flag: torch.Tensor, delta: int) -> None:
    assert sync_flag.is_cuda
    assert sync_flag.numel() == 1
    assert sync_flag.dtype == torch.int32
    _update_flag_fn()(sync_flag, delta)
