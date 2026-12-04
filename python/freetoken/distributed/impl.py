from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from freetoken.kernel import PyNCCLCommunicator
    from .info import DistributedInfo


@dataclass
class DistributedImpl(ABC):
    @abstractmethod
    def all_reduce(self, x: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def all_gather(self, x: torch.Tensor) -> torch.Tensor: ...


@dataclass
class TorchDistributedImpl(DistributedImpl):
    group: dist.ProcessGroup | None = None

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        tp_size = dist.get_world_size(self.group)
        if tp_size == 1:
            return x
        dist.all_reduce(x, op=dist.ReduceOp.SUM, group=self.group)
        return x

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        tp_size = dist.get_world_size(self.group)
        if tp_size == 1:
            return x
        shape = list(x.shape)
        shape[0] = shape[0] * tp_size
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(out, x, group=self.group)
        return out


@dataclass
class PyNCCLDistributedImpl(DistributedImpl):
    comm: PyNCCLCommunicator
    size: int | None = None

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        self.comm.all_reduce(x, "sum")
        return x

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        world_size = self.size
        if world_size is None:
            from .info import get_tp_info

            world_size = get_tp_info().size
        output_shape = list(x.shape)
        output_shape[0] *= world_size
        result = x.new_empty(output_shape)
        self.comm.all_gather(result, x)
        return result


def create_pynccl_impl(
    rank: int, size: int, tp_cpu_group: torch.distributed.ProcessGroup, max_bytes: int
) -> PyNCCLDistributedImpl:
    """Create a group-scoped PyNCCLDistributedImpl without mutating legacy DistributedCommunicator.plugins."""
    from freetoken.kernel import init_pynccl

    comm = init_pynccl(
        tp_rank=rank,
        tp_size=size,
        tp_cpu_group=tp_cpu_group,
        max_size_bytes=max_bytes,
    )
    return PyNCCLDistributedImpl(comm=comm, size=size)


class DistributedCommunicator:
    plugins: List[DistributedImpl] = [TorchDistributedImpl()]

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        return self.plugins[-1].all_reduce(x)

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        return self.plugins[-1].all_gather(x)


def enable_pynccl_distributed(
    tp_info: DistributedInfo, tp_cpu_group: torch.distributed.ProcessGroup, max_bytes: int
) -> None:
    """
    Enable PyNCCL-based distributed communication for legacy DistributedCommunicator callers.
    """
    if tp_info.size == 1:
        return
    DistributedCommunicator.plugins.append(
        create_pynccl_impl(tp_info.rank, tp_info.size, tp_cpu_group, max_bytes)
    )


def destroy_distributed() -> None:
    """
    Destroy all the distributed communication plugins and restore the default torch.distributed fallback.
    """
    DistributedCommunicator.plugins = [TorchDistributedImpl()]
