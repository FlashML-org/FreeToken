from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, Literal

from freetoken.env import ENV

from .jit import host

if TYPE_CHECKING:
    import ctypes
    from abc import abstractmethod

    import torch

    class PyNCCLCommunicator:
        @abstractmethod
        def all_reduce(self, input: torch.Tensor, op: Literal["sum"]) -> None: ...
        @abstractmethod
        def all_gather(self, output: torch.Tensor, input: torch.Tensor) -> None: ...
        @abstractmethod
        def get_buffer(self) -> ctypes.c_void_p: ...

else:
    PyNCCLCommunicator = Any


@functools.cache
def _get_pynccl_wrapper_cls():
    import tvm_ffi

    host()  # loading _host registers freetoken.NCCLWrapper
    try:

        @tvm_ffi.register_object("freetoken.NCCLWrapper")
        class PyNCCLImpl(tvm_ffi.Object):
            def __init__(self, *args):
                self.__ffi_init__(*args)

    except ValueError as e:
        # TODO(ROCm): NCCL -> RCCL migration for multi-GPU tensor parallelism on AMD.
        raise RuntimeError("this build of freetoken has no PyNCCL; run with --disable-pynccl") from e

    return PyNCCLImpl


def _resolve_symmetric_bytes(
    *,
    tp_rank: int,
    tp_size: int,
    tp_cpu_group: torch.distributed.ProcessGroup,
    max_size_bytes: int,
) -> tuple[int, str]:
    """Resolve symmetric-window size on rank 0 while keeping collectives unconditional across ranks."""
    if tp_size <= 1:
        return (0, "single-rank")
    import torch
    from freetoken.gpu_select import gpu_identity, is_full_nvlink

    # Always participate in all_gather_object regardless of per-rank env/max_size_bytes so
    # differing per-rank env overrides can never deadlock here; rank 0 decides and broadcasts
    # the final effective buffer size alongside the NCCL unique ID.
    local_uuid = gpu_identity(torch.cuda.current_device())["uuid"]
    uuids: list[str | None] = [None] * tp_size
    torch.distributed.all_gather_object(uuids, local_uuid, group=tp_cpu_group)
    if tp_rank != 0:
        return (0, "")
    if max_size_bytes <= 0:
        return (0, "max_size_bytes=0")
    override = ENV.PYNCCL_SYMMETRIC.value
    if override is not None:
        return (
            (max_size_bytes, "FREETOKEN_PYNCCL_SYMMETRIC=1")
            if override
            else (0, "FREETOKEN_PYNCCL_SYMMETRIC=0")
        )
    if is_full_nvlink(uuids):
        return (max_size_bytes, "full NVLink detected")
    return (0, "non-NVLink topology or NVML unavailable")


def init_pynccl(
    *,
    tp_rank: int,
    tp_size: int,
    tp_cpu_group: torch.distributed.ProcessGroup,
    max_size_bytes: int = 0,
) -> PyNCCLCommunicator:
    import torch

    max_size_bytes = max(0, min(max_size_bytes, ENV.PYNCCL_MAX_BUFFER_SIZE.value))

    cls = _get_pynccl_wrapper_cls()
    host().load_nccl()  # open libnccl on every rank before the broadcast, so a bad NCCL fails all ranks the same way

    sym_bytes, reason = _resolve_symmetric_bytes(
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_cpu_group=tp_cpu_group,
        max_size_bytes=max_size_bytes,
    )
    if tp_rank == 0:
        payload: list[Any] = [host().create_nccl_uid(), sym_bytes]
    else:
        payload = [None, None]
    torch.distributed.broadcast_object_list(
        payload,
        src=0,
        group=tp_cpu_group,
    )

    nccl_id, effective_max_bytes = payload
    assert not nccl_id is None, f"Failed to get NCCL unique ID on {tp_rank = }"
    assert isinstance(effective_max_bytes, int)

    # bypass type checking for the FFI object
    comm = cls(tp_rank, tp_size, effective_max_bytes, nccl_id)  # type: ignore
    if tp_rank == 0:
        try:
            from freetoken.utils import init_logger

            log = init_logger(__name__)
        except ImportError:
            import logging

            log = logging.getLogger(__name__)
        if effective_max_bytes > 0:
            log.info("PyNCCL symmetric window enabled (%d bytes; %s)", effective_max_bytes, reason)
        else:
            log.info("PyNCCL symmetric window disabled (%s)", reason)
    return comm
