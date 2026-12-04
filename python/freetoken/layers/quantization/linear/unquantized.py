"""bf16 Linear: one kernel (torch), no scheme."""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F

from freetoken.utils.arch import get_rocm_gfx_arch

from ..registry import LayerKind, register_method
from ..scheme import QuantKind
from .base import LinearKernel, LinearMethod


_USE_GFX1201_GEMV = os.getenv("FREETOKEN_RDNA4_BF16_GEMV") == "1"


class TorchLinearKernel(LinearKernel):
    name = "torch"

    def apply(self, layer: Any, x: torch.Tensor) -> torch.Tensor:
        # an fp32 activation stream (DeepSeek-V4's compressors) upcasts the bf16 weight on the fly, as the reference does
        w, b = layer.weight, layer.bias
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
            b = b.to(x.dtype) if b is not None else None
        if (
            _USE_GFX1201_GEMV
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and b is None
            and x.ndim >= 1
            and x.shape[-1] == w.shape[1]
            and x.numel() == w.shape[1]
            and not (torch.is_grad_enabled() and (x.requires_grad or w.requires_grad))
            and get_rocm_gfx_arch() == "gfx1201"
        ):
            from freetoken.kernel.triton.gfx1201_bf16_gemv import try_gemv

            output = try_gemv(x, w)
            if output is not None:
                return output
        return F.linear(x, w, b)


@register_method(QuantKind.NONE, LayerKind.LINEAR)
class UnquantizedLinearMethod(LinearMethod):
    candidates = (TorchLinearKernel,)

    def create_weights(self, layer: Any) -> None:
        g = self.cfg
        layer.weight = torch.empty(g.out_features, g.in_features)
