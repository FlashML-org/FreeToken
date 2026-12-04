"""Process-group abstraction (``ParallelGroup`` / ``ParallelState``) and meta-model weight ``ShardSpec``s.

A ``ParallelGroup`` owns both its logical geometry (``rank``, ``size``, known before CUDA/NCCL initialization) and its
bound ``DistributedImpl`` (bound once after communication setup). Layers read ``get_parallel().tp`` at construction,
register load-time ``ShardSpec`` entries paired with the same group, and call collectives on that group directly. The
engine slices dense weights uniformly with ``shard_weights(model, weights)`` while keeping ``weight.py`` single-rank.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Protocol

import torch

from .impl import DistributedImpl

if TYPE_CHECKING:
    from freetoken.layers.quantization.moe.shard import Interval


class ParallelGroup:
    """One process group: logical rank/size known before CUDA, collective impl bound once after comm init."""

    def __init__(self, rank: int = 0, size: int = 1, *, impl: DistributedImpl | None = None):
        if not 0 <= rank < size:
            raise ValueError(f"rank {rank} is outside a parallel group of size {size}")
        self.rank = rank
        self.size = size
        self._impl: DistributedImpl | None = None
        if impl is not None:
            self.bind(impl)

    @property
    def is_bound(self) -> bool:
        return self.size == 1 or self._impl is not None

    def is_primary(self) -> bool:
        return self.rank == 0

    def bind(self, impl: DistributedImpl) -> None:
        if self.size == 1:
            return
        if self._impl is not None:
            raise RuntimeError("ParallelGroup communicator is already bound")
        self._impl = impl

    def close(self) -> None:
        self._impl = None

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return x
        if self._impl is None:
            raise RuntimeError(f"ParallelGroup(rank={self.rank}, size={self.size}) has no bound communicator")
        return self._impl.all_reduce(x)

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return x
        if self._impl is None:
            raise RuntimeError(f"ParallelGroup(rank={self.rank}, size={self.size}) has no bound communicator")
        return self._impl.all_gather(x)

    def __repr__(self) -> str:
        return f"ParallelGroup(rank={self.rank}, size={self.size}, bound={self.is_bound})"


SINGLE_GROUP = ParallelGroup(0, 1)


@dataclass
class ParallelState:
    """Active process groups (and split-expert interval, when routed experts split) for this rank."""

    tp: ParallelGroup
    # [start, stop) of each routed expert's intermediate dim this rank computes; None when unsplit
    expert_shard: Interval | None = None


_PARALLEL_STATE: ParallelState | None = None


def set_parallel_state(state: ParallelState | None) -> None:
    global _PARALLEL_STATE
    _PARALLEL_STATE = state


def try_get_parallel() -> ParallelState | None:
    return _PARALLEL_STATE


def get_parallel() -> ParallelState:
    if _PARALLEL_STATE is not None:
        return _PARALLEL_STATE
    # Bridge for standalone single-GPU tools/tests that only called set_tp_info(0, 1).
    from .info import try_get_tp_info

    info = try_get_tp_info()
    if info is not None and info.size == 1:
        return ParallelState(tp=SINGLE_GROUP)
    raise RuntimeError("ParallelState has not been set")


def destroy_parallel_state() -> None:
    global _PARALLEL_STATE
    if _PARALLEL_STATE is not None:
        _PARALLEL_STATE.tp.close()
        _PARALLEL_STATE = None


@contextlib.contextmanager
def parallel_state(
    *,
    tp: ParallelGroup | None = None,
    expert_shard: Interval | None = None,
):
    """Temporarily install a ``ParallelState`` (for unit tests) and restore the prior state on exit."""
    global _PARALLEL_STATE
    prev = _PARALLEL_STATE
    _PARALLEL_STATE = ParallelState(tp=tp or SINGLE_GROUP, expert_shard=expert_shard)
    try:
        yield _PARALLEL_STATE
    finally:
        _PARALLEL_STATE = prev


@dataclass(frozen=True)
class TensorPartition:
    """One axis of a tensor cut into ``size`` equal contiguous parts; rank ``rank`` keeps its part."""

    axis: int
    rank: int
    size: int

    def slice(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return tensor
        n = tensor.shape[self.axis]
        if n % self.size:
            raise ValueError(f"cannot split axis {self.axis} of a {tuple(tensor.shape)} tensor {self.size} ways")
        step = n // self.size
        # a copy, so the whole tensor's storage is not kept alive by this rank's part
        return tensor.narrow(self.axis, self.rank * step, step).clone()


class ShardSpec(Protocol):
    """Load-time slicing rule attached to a meta-model tensor parameter by the layer that owns it."""

    def slice(self, tensor: torch.Tensor, rank: int, size: int) -> torch.Tensor: ...


@dataclass(frozen=True)
class ShardEntry:
    """A ``ShardSpec`` paired with the ``ParallelGroup`` whose rank/size slices it."""

    spec: ShardSpec
    group: ParallelGroup


@dataclass(frozen=True)
class AxisShard:
    """Shard a tensor evenly along ``axis`` across a group."""

    axis: int

    def slice(self, tensor: torch.Tensor, rank: int, size: int) -> torch.Tensor:
        if size == 1:
            return tensor
        return TensorPartition(self.axis, rank, size).slice(tensor)


@dataclass(frozen=True)
class SegmentedShard:
    """Shard a concatenated tensor along ``axis``, slicing each ``(size, split)`` segment independently."""

    axis: int
    segments: tuple[tuple[int, bool], ...]

    def slice(self, tensor: torch.Tensor, rank: int, size: int) -> torch.Tensor:
        if size == 1:
            return tensor
        expected = sum(size for size, _ in self.segments)
        if expected != tensor.shape[self.axis]:
            raise ValueError(
                f"tensor has size {tensor.shape[self.axis]} along axis {self.axis}, "
                f"expected {expected} from segments {self.segments}"
            )
        part = TensorPartition(self.axis, rank, size)
        chunks = tensor.split([size for size, _ in self.segments], dim=self.axis)
        return torch.cat(
            [part.slice(chunk) if split else chunk for chunk, (_, split) in zip(chunks, self.segments)],
            dim=self.axis,
        )


def collect_shard_specs(model: Any) -> dict[str, ShardEntry]:
    """Collect ``state_dict``-keyed ``ShardEntry`` declarations on a meta-built model."""
    return model.shard_specs()


def shard_weights(
    model: Any,
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Slice loaded dense weights using each parameter's registered ``(ShardSpec, ParallelGroup)``."""
    specs = collect_shard_specs(model)
    if not specs:
        yield from weights
        return
    for name, tensor in weights:
        entry = specs.get(name)
        if entry is not None and entry.group.size > 1:
            yield name, entry.spec.slice(tensor, entry.group.rank, entry.group.size)
        else:
            yield name, tensor


def validate_split_expert_checkpoint(model_path: str) -> None:
    """Reject checkpoints whose routed experts cannot be sliced across ranks (e.g. FTW whole-expert banks)."""
    from freetoken.checkpoint.ftw import is_ftw_checkpoint

    if is_ftw_checkpoint(model_path):
        raise ValueError(
            f"{model_path} is an FTW checkpoint, whose banks hold whole experts; tensor parallelism slices them from "
            "the original checkpoint, so serve that instead"
        )


__all__ = [
    "ParallelGroup",
    "ParallelState",
    "SINGLE_GROUP",
    "set_parallel_state",
    "get_parallel",
    "try_get_parallel",
    "destroy_parallel_state",
    "parallel_state",
    "AxisShard",
    "SegmentedShard",
    "ShardEntry",
    "ShardSpec",
    "TensorPartition",
    "collect_shard_specs",
    "shard_weights",
    "validate_split_expert_checkpoint",
]
