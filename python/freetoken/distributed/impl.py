from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Protocol

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from freetoken.kernel import PyNCCLCommunicator
    from .info import DistributedInfo


class Comm(Protocol):
    """Group-scoped collective handle (rank/size + collectives over one parallel axis)."""

    rank: int
    size: int

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor: ...

    def all_gather(self, x: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class NoOpComm:
    """Identity communicator for single-rank or disabled parallel axes (CUDA-graph safe)."""

    rank: int = 0
    size: int = 1

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        return x


@dataclass
class TorchDistComm:
    """Group-scoped communicator backed by torch.distributed."""

    group: dist.ProcessGroup | None = None
    rank: int = 0
    size: int = 1

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return x
        dist.all_reduce(x, op=dist.ReduceOp.SUM, group=self.group)
        return x

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return x
        shape = list(x.shape)
        shape[0] *= self.size
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(out, x, group=self.group)
        return out


@dataclass
class PyNCCLComm:
    """Group-scoped communicator backed by a PyNCCL handle."""

    comm: PyNCCLCommunicator
    rank: int
    size: int

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return x
        self.comm.all_reduce(x, "sum")
        return x

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return x
        output_shape = list(x.shape)
        output_shape[0] *= self.size
        result = x.new_empty(output_shape)
        self.comm.all_gather(result, x)
        return result


@dataclass
class DistributedImpl(ABC):
    @abstractmethod
    def all_reduce(self, x: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def all_gather(self, x: torch.Tensor) -> torch.Tensor: ...


@dataclass
class TorchDistributedImpl(DistributedImpl):
    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        tp_size = dist.get_world_size()
        if tp_size == 1:
            return x
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        return x

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        tp_size = dist.get_world_size()
        if tp_size == 1:
            return x
        shape = list(x.shape)
        shape[0] = shape[0] * tp_size
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(out, x)
        return out


@dataclass
class PyNCCLDistributedImpl(DistributedImpl):
    comm: PyNCCLCommunicator

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        self.comm.all_reduce(x, "sum")
        return x

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        from .info import get_tp_info

        world_size = get_tp_info().size
        output_shape = list(x.shape)
        output_shape[0] *= world_size
        result = x.new_empty(output_shape)
        self.comm.all_gather(result, x)
        return result


class DistributedCommunicator:
    """Legacy global TP communicator shim for unconverted models that do not carry a ParallelPlan."""

    plugins: List[DistributedImpl | Comm] = [TorchDistributedImpl()]

    @property
    def rank(self) -> int:
        active = self.plugins[-1]
        if hasattr(active, "rank"):
            return active.rank
        from .info import try_get_tp_info

        info = try_get_tp_info()
        if info is not None:
            return info.rank
        return dist.get_rank() if dist.is_initialized() else 0

    @property
    def size(self) -> int:
        active = self.plugins[-1]
        if hasattr(active, "size"):
            return active.size
        from .info import try_get_tp_info

        info = try_get_tp_info()
        if info is not None:
            return info.size
        return dist.get_world_size() if dist.is_initialized() else 1

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        return self.plugins[-1].all_reduce(x)

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        return self.plugins[-1].all_gather(x)


def enable_pynccl_distributed(
    tp_info: DistributedInfo, tp_cpu_group: torch.distributed.ProcessGroup, max_bytes: int
) -> Comm:
    """
    Enable PyNCCL-based distributed communication for tensor parallelism and return its Comm handle.
    """
    if tp_info.size == 1:
        return NoOpComm()
    from freetoken.kernel import init_pynccl

    comm = init_pynccl(
        tp_rank=tp_info.rank,
        tp_size=tp_info.size,
        tp_cpu_group=tp_cpu_group,
        max_size_bytes=max_bytes,
    )

    handle = PyNCCLComm(comm=comm, rank=tp_info.rank, size=tp_info.size)
    DistributedCommunicator.plugins.append(handle)
    return handle


def destroy_distributed() -> None:
    """
    Destroy all the distributed communication plugins and restore the default torch.distributed fallback.
    """
    DistributedCommunicator.plugins = [TorchDistributedImpl()]
