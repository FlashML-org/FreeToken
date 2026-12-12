"""bf16 Linear: the low-M Triton kernel where it beats cuBLAS on this GPU, else torch; no scheme."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from freetoken.utils.arch import get_rocm_gfx_arch

from ..registry import LayerKind, register_method
from ..scheme import QuantKind
from .base import LinearConfig, LinearKernel, LinearMethod


class TorchLinearKernel(LinearKernel):
    name = "torch"

    def apply(self, layer: Any, x: torch.Tensor) -> torch.Tensor:
        # an fp32 activation stream (DeepSeek-V4's compressors) upcasts the bf16 weight on the fly, as the reference does
        w, b = layer.weight, layer.bias
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
            b = b.to(x.dtype) if b is not None else None
        return F.linear(x, w, b)


class TritonLinearKernel(TorchLinearKernel):
    """Low-M BF16 projections, with architecture-specific shapes and a torch fallback."""

    name = "triton"

    def worth_it(self, cfg: LinearConfig) -> bool:
        # gfx1201 GEMV is opt-in with --quant-backend linear.none=triton.
        from freetoken.kernel.triton.bf16_linear import triton_path_enabled

        return torch.cuda.is_available() and triton_path_enabled(torch.cuda.current_device())

    def apply(self, layer: Any, x: torch.Tensor) -> torch.Tensor:
        from freetoken.kernel.triton.bf16_linear import bf16_linear

        if x.dtype != layer.weight.dtype:
            return super().apply(layer, x)
        if x.is_cuda and layer.bias is None and get_rocm_gfx_arch() == "gfx1201":
            from freetoken.kernel.triton.gfx1201_bf16_gemv import try_gemv

            if (out := try_gemv(x, layer.weight)) is not None:
                return out
        return bf16_linear(x, layer.weight, layer.bias)


@register_method(QuantKind.NONE, LayerKind.LINEAR)
class UnquantizedLinearMethod(LinearMethod):
    candidates = (TritonLinearKernel, TorchLinearKernel)
    split_dims = {"weight": (0, 1)}

    def create_weights(self, layer: Any) -> None:
        g = self.cfg
        layer.weight = torch.empty(g.out_features, g.in_features)
