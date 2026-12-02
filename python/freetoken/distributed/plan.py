"""Concrete parallel plan, per-axis communicators, and meta-model weight ShardSpecs.

A model family opts into ParallelPlan via ``ModelSpec.validate_parallel``. Layers receive the plan (or its per-axis
partition/communicator handles), build local-width parameters on ``meta``, and declare how each sharded parameter slices
at load time via ``BaseOP.register_shard(...)``. The engine slices loaded dense weights uniformly from those specs,
splits routed experts through ``moe/split_experts.py``, and verifies every layer and communicator binding in ``bind()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Iterator, Protocol

import torch

from .impl import Comm, NoOpComm
from .info import DistributedInfo


@dataclass(frozen=True)
class ParallelArgs:
    """The layout asked for on the command line: ``tp_size`` ranks, one per GPU, this process being ``rank``."""

    rank: int
    tp_size: int

    def __post_init__(self):
        if not 0 <= self.rank < self.tp_size:
            raise ValueError(f"rank {self.rank} is outside a tensor-parallel world of {self.tp_size}")


@dataclass(frozen=True)
class ExpertGroup:
    """Ranks that each compute one slice of every routed expert's intermediate dim; the MoE output sums over them.

    The MoE input follows an all-reduce over the attention group, so it is bit-identical on every rank: every rank
    routes the same tokens to the same experts without exchanging routes."""

    size: int
    intermediate: int
    # [start, stop) of the intermediate dim this rank computes; the engine sets it from the expert placement
    shard: tuple[int, int] | None = None


@dataclass(frozen=True)
class ContextPartition:
    """Sequence-axis partition metadata reserved for decode context parallelism (DCP)."""

    rank: int
    size: int

    def __post_init__(self):
        if not 0 <= self.rank < self.size:
            raise ValueError(f"rank {self.rank} is outside a context-parallel group of {self.size}")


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

    def slice(self, tensor: torch.Tensor, tp: DistributedInfo) -> torch.Tensor: ...


@dataclass(frozen=True)
class AxisShard:
    """Shard a tensor evenly along ``axis`` across ``tp``."""

    axis: int

    def slice(self, tensor: torch.Tensor, tp: DistributedInfo) -> torch.Tensor:
        if tp.size == 1:
            return tensor
        return TensorPartition(self.axis, tp.rank, tp.size).slice(tensor)


@dataclass(frozen=True)
class SegmentedShard:
    """Shard a concatenated tensor along ``axis``, slicing each ``(size, split)`` segment independently."""

    axis: int
    segments: tuple[tuple[int, bool], ...]

    def slice(self, tensor: torch.Tensor, tp: DistributedInfo) -> torch.Tensor:
        if tp.size == 1:
            return tensor
        expected = sum(size for size, _ in self.segments)
        if expected != tensor.shape[self.axis]:
            raise ValueError(
                f"tensor has size {tensor.shape[self.axis]} along axis {self.axis}, "
                f"expected {expected} from segments {self.segments}"
            )
        part = TensorPartition(self.axis, tp.rank, tp.size)
        chunks = tensor.split([size for size, _ in self.segments], dim=self.axis)
        return torch.cat(
            [part.slice(chunk) if split else chunk for chunk, (_, split) in zip(chunks, self.segments)],
            dim=self.axis,
        )


def collect_shard_specs(model: Any) -> dict[str, ShardSpec]:
    """Collect ``state_dict``-keyed ``ShardSpec`` entries declared on a meta-built model."""
    return model.shard_specs()


@dataclass
class ParallelPlan:
    """Runtime parallel topology, per-axis communicators, load-time slicing, and cross-branch reduction policy."""

    parallel_args: ParallelArgs
    # what attention, dense layers, vocab and KV heads shard over
    dense: DistributedInfo
    # None: routed experts follow ``dense`` as plain TP, or the model has none
    experts: ExpertGroup | None = None
    # reserved for decode context parallelism (DCP)
    context: ContextPartition | None = None
    dense_comm: Comm = field(default_factory=NoOpComm)
    expert_comm: Comm = field(default_factory=NoOpComm)
    context_comm: Comm = field(default_factory=NoOpComm)

    @classmethod
    def single(cls) -> ParallelPlan:
        """Default single-rank no-op plan so layers never need ``if plan is None`` / ``if tp > 1`` guards."""
        noop = NoOpComm()
        return cls(ParallelArgs(0, 1), DistributedInfo(0, 1), dense_comm=noop, expert_comm=noop, context_comm=noop)

    @classmethod
    def for_config(cls, model_config: Any, args: ParallelArgs) -> ParallelPlan:
        """Build the plan's partition metadata for ``model_config`` and ``args`` (communicators start as NoOpComm)."""
        dense = DistributedInfo(args.rank, args.tp_size)
        is_moe = bool(getattr(model_config, "is_moe", False) or getattr(model_config, "moe_enabled", False))
        moe_inter = getattr(model_config, "moe_intermediate_size", 0) or 0
        if not moe_inter and (dsv4 := getattr(model_config, "dsv4_args", None)) is not None:
            is_moe = True
            moe_inter = dsv4.moe_inter_dim
        experts = ExpertGroup(args.tp_size, moe_inter) if (is_moe and moe_inter > 0) else None
        return cls(args, dense, experts=experts)

    def attach_comms(
        self,
        *,
        dense: Comm | None = None,
        experts: Comm | None = None,
        context: Comm | None = None,
    ) -> None:
        """Install concrete per-axis communicators after process-group initialization."""
        if dense is not None:
            if (dense.rank, dense.size) != (self.dense.rank, self.dense.size):
                raise ValueError(
                    f"dense comm (rank={dense.rank}, size={dense.size}) does not match dense partition {self.dense}"
                )
            self.dense_comm = dense
        if experts is not None:
            if self.experts is not None and experts.size != self.experts.size:
                raise ValueError(
                    f"expert comm size {experts.size} does not match expert group {self.experts}"
                )
            self.expert_comm = experts
        if context is not None:
            if self.context is not None and (context.rank, context.size) != (self.context.rank, self.context.size):
                raise ValueError(
                    f"context comm (rank={context.rank}, size={context.size}) does not match {self.context}"
                )
            self.context_comm = context

    def validate_checkpoint(self, model_path: str) -> None:
        """Reject a checkpoint the plan cannot read its partitions from, before any weight is allocated."""
        from freetoken.checkpoint.ftw import is_ftw_checkpoint

        # expert slices are read out of the original checkpoint; FTW banks store whole experts
        if self.experts is not None and is_ftw_checkpoint(model_path):
            raise ValueError(
                f"{model_path} is an FTW checkpoint, whose banks hold whole experts; tensor parallelism slices them from "
                "the original checkpoint, so serve that instead"
            )

    def place_experts(self, start: int, stop: int) -> None:
        """Give this rank ``[start, stop)`` of the expert group's intermediate dim; the engine calls it from the placement."""
        if self.experts is None:
            raise ValueError("this plan splits no experts")
        self.experts = replace(self.experts, shard=(start, stop))

    def finish_moe(self, routed: torch.Tensor, shared: torch.Tensor | None = None) -> torch.Tensor:
        """Reduce routed (and optional shared) MoE partial sums, fusing into one collective only when both share one comm."""
        if shared is None:
            return self.expert_comm.all_reduce(routed)
        if self.expert_comm is self.dense_comm:
            return self.dense_comm.all_reduce(routed + shared)
        return self.expert_comm.all_reduce(routed) + self.dense_comm.all_reduce(shared)

    def shard_weights(
        self,
        model: Any,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Slice loaded dense weights according to the ``ShardSpec`` declarations on ``model``."""
        if self.dense.size == 1:
            yield from weights
            return
        specs = collect_shard_specs(model)
        for name, tensor in weights:
            spec = specs.get(name)
            yield name, (spec.slice(tensor, self.dense) if spec is not None else tensor)

    def bind(self, model: Any, cache: Any) -> None:
        """After loading: verify every sharded op, MoE layer, and communicator matches the plan."""
        from freetoken.layers import iter_ops
        from freetoken.layers.moe import iter_moe_layers

        if self.dense.size > 1 and self.dense_comm.size != self.dense.size:
            raise ValueError(
                f"dense communicator size {self.dense_comm.size} does not match dense partition {self.dense}"
            )
        if self.experts is not None and self.experts.size > 1 and self.expert_comm.size != self.experts.size:
            raise ValueError(
                f"expert communicator size {self.expert_comm.size} does not match expert group {self.experts}"
            )

        sharded_ops = 0
        for op in iter_ops(model):
            op_plan = op.__dict__.get("_plan")
            if op_plan is not None and op_plan is not self:
                raise ValueError(f"{type(op).__name__} is bound to a different ParallelPlan")
            if op.__dict__.get("_shard_specs"):
                sharded_ops += 1
                tp_info = op.__dict__.get("_tp_info")
                if tp_info != self.dense:
                    raise ValueError(
                        f"{type(op).__name__} ({getattr(op, 'prefix', '')}) was built for {tp_info}, not {self.dense}"
                    )
                if "_comm" in op.__dict__ and op._comm is not self.dense_comm:
                    raise ValueError(
                        f"{type(op).__name__} ({getattr(op, 'prefix', '')}) does not use the plan's dense_comm"
                    )
        if self.dense.size > 1 and sharded_ops == 0:
            raise ValueError(f"no layers declared ShardSpecs for dense partition {self.dense}")

        if self.experts is not None:
            stray = [layer.layer_id for layer in iter_moe_layers(model) if layer.expert_group != self.experts]
            if stray:
                raise ValueError(
                    f"MoE layers {stray} were not built for the parallel plan's expert group {self.experts}"
                )
            wrong_comm = [layer.layer_id for layer in iter_moe_layers(model) if layer._comm is not self.expert_comm]
            if wrong_comm:
                raise ValueError(f"MoE layers {wrong_comm} do not use the plan's expert_comm")



__all__ = [
    "AxisShard",
    "ContextPartition",
    "ExpertGroup",
    "ParallelArgs",
    "ParallelPlan",
    "SegmentedShard",
    "ShardSpec",
    "TensorPartition",
    "collect_shard_specs",
]
