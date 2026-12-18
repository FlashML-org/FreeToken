"""Device type of the GPU backend, and the torch.cuda -> torch.xpu bridge for Intel GPUs."""

from __future__ import annotations

import contextlib
import functools
from types import SimpleNamespace

import torch


@functools.cache
def is_xpu() -> bool:
    """True when torch has no CUDA/ROCm device but has an Intel XPU."""
    if torch.version.cuda is not None or getattr(torch.version, "hip", None) is not None:
        return False
    return hasattr(torch, "xpu") and torch.xpu.is_available()


DEVICE_TYPE = "xpu" if is_xpu() else "cuda"


def _xpu_mem_get_info(device=None) -> tuple[int, int]:
    try:
        return torch.xpu.mem_get_info(device)
    except RuntimeError:
        # without Level Zero Sysman the driver has no device-wide count
        from freetoken.utils.logger import init_logger

        init_logger(__name__).warning_once(
            "the driver reports no device-wide free memory, so memory used by other processes is not counted; lower --memory-ratio if the GPU is shared"
        )
        total = torch.xpu.get_device_properties(device).total_memory
        return total - torch.xpu.memory_reserved(device), total


class _XpuProps:
    """XPU device properties under the CUDA attribute names that kernels read."""

    def __init__(self, device=None):
        self._props = props = torch.xpu.get_device_properties(device)
        # an Xe-core (subslice) is the unit a work-group runs on, like an SM
        self.multi_processor_count = props.gpu_subslice_count
        self.shared_memory_per_block = self.shared_memory_per_block_optin = props.local_mem_size
        self.is_integrated = props.is_integrated_gpu
        self.warp_size = 16

    def __getattr__(self, name):
        return getattr(self._props, name)


def _install_xpu_bridge() -> None:
    cuda, xpu = torch.cuda, torch.xpu
    for name in (
        "is_available", "is_initialized", "current_device", "device_count", "set_device", "device",
        "synchronize", "Stream", "Event", "stream", "current_stream", "set_stream", "graph",
        "is_current_stream_capturing", "empty_cache", "get_device_name",
        "memory_allocated", "memory_reserved", "reset_peak_memory_stats", "_sleep",
    ):
        setattr(cuda, name, getattr(xpu, name))
    cuda.CUDAGraph = xpu.XPUGraph
    cuda.default_stream = xpu.current_stream
    cuda.get_device_properties = _XpuProps
    cuda.get_device_capability = lambda device=None: (0, 0)
    cuda.mem_get_info = _xpu_mem_get_info
    cuda.nvtx = SimpleNamespace(range=lambda *args, **kwargs: contextlib.nullcontext())
    cuda.memory._set_allocator_settings = lambda settings: None
    xpu.Stream.cuda_stream = property(lambda s: s.sycl_queue)


if is_xpu():
    _install_xpu_bridge()
