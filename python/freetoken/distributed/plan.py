"""Process-group abstraction (``ParallelGroup`` / ``ParallelState``) and load-time weight ``ShardSpec``s.

A ``ParallelGroup`` owns both its logical geometry (``rank``, ``size``, known before CUDA/NCCL initialization) and its
bound ``DistributedImpl`` (bound once after communication setup). Layers read ``get_parallel().tp`` at construction,
register load-time ``ShardSpec``s for the TP group, and call collectives on that group directly.
The engine slices dense weights uniformly with ``shard_weights(model, weights, tp)`` while keeping ``weight.py`` single-rank.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Iterator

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
class ShardPart:
    """One contiguous segment of a sharded axis: split evenly across all ranks (``max_ways=None``),
    kept whole (``1``), or cut into ``min(max_ways, group_size)`` equal slices replicated across
    ``group_size // min(max_ways, group_size)`` ranks."""

    size: int
    max_ways: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.size, bool) or self.size <= 0:
            raise ValueError(f"ShardPart size must be a positive int, got {self.size!r}")
        if self.max_ways is not None and (isinstance(self.max_ways, bool) or self.max_ways < 1):
            raise ValueError(f"ShardPart max_ways must be None or an int >= 1, got {self.max_ways!r}")

    def ways_for(self, group_size: int) -> int:
        if self.max_ways is None:
            return group_size
        if self.max_ways % group_size and group_size % self.max_ways:
            raise ValueError(f"cannot cut {self.size} entries ({self.max_ways} units) across {group_size} ranks")
        return min(self.max_ways, group_size)

    def scale(self, numer: int, denom: int) -> ShardPart:
        if (self.size * numer) % denom:
            raise ValueError(f"{self} does not scale evenly by {numer}/{denom}")
        return ShardPart(self.size * numer // denom, self.max_ways)


@dataclass(frozen=True)
class ShardSpec:
    """Load-time cut of a tensor along ``axis``: each ``ShardPart`` is cut according to its ``max_ways``;
    ``parts=None`` cuts the whole axis across all ranks. ``once=True`` keeps rank 0's tensor and zeros the rest."""

    axis: int = 0
    parts: tuple[ShardPart, ...] | None = None
    once: bool = False

    def __post_init__(self) -> None:
        if self.once and (self.parts is not None or self.axis != 0):
            raise ValueError("ShardSpec(once=True) cannot combine with parts or a non-zero axis")
        if self.parts is not None:
            if not self.parts:
                raise ValueError("ShardSpec parts cannot be empty")
            for part in self.parts:
                if not isinstance(part, ShardPart):
                    raise TypeError(f"ShardSpec parts must be ShardPart instances, got {part!r}")

    def slice(self, tensor: torch.Tensor, rank: int, size: int) -> torch.Tensor:
        if self.once:
            return tensor if rank == 0 else torch.zeros_like(tensor)
        n = tensor.shape[self.axis]
        parts = self.parts or (ShardPart(n),)
        if sum(p.size for p in parts) != n:
            raise ValueError(f"tensor has size {n} along axis {self.axis}, expected {sum(p.size for p in parts)} from parts {parts}")
        chunks = []
        for chunk, part in zip(tensor.split([p.size for p in parts], self.axis), parts):
            ways = part.ways_for(size)
            if ways > 1:
                if part.size % ways:
                    raise ValueError(
                        f"cannot cut {part.size} entries of axis {self.axis} of a {tuple(tensor.shape)} tensor {ways} ways for {size} ranks"
                    )
                step = part.size // ways
                chunk = chunk.narrow(self.axis, (rank * ways // size) * step, step)
            chunks.append(chunk)
        # a copy, so the whole tensor's storage is not kept alive by this rank's part
        return torch.cat(chunks, self.axis) if len(chunks) > 1 else chunks[0].clone()


def collect_shard_specs(model: Any) -> dict[str, ShardSpec]:
    """The ``ShardSpec`` each layer under ``model`` registered, keyed like ``state_dict``."""
    return {key: op._shard_specs[name] for key, op, name, _ in model._iter_tensors() if name in getattr(op, "_shard_specs", ())}


def shard_weights(
    model: Any,
    weights: Iterable[tuple[str, torch.Tensor]],
    group: ParallelGroup,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Cut loaded dense weights to ``group.rank``'s part, by the ``ShardSpec`` each layer registered."""
    if group.size == 1:
        yield from weights
        return
    specs = collect_shard_specs(model)
    for name, tensor in weights:
        spec = specs.get(name)
        yield name, tensor if spec is None else spec.slice(tensor, group.rank, group.size)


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
    "ShardPart",
    "ShardSpec",
    "collect_shard_specs",
    "shard_weights",
    "validate_split_expert_checkpoint",
]
