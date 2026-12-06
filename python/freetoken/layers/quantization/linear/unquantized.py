"""bf16 Linear: the low-M Triton kernel where it beats cuBLAS on this GPU, else torch; no scheme."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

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
    """``bf16_linear``: per call, the split-K Triton kernel where its architecture's rule says it beats cuBLAS, else torch."""

    name = "triton"

    def worth_it(self, cfg: LinearConfig) -> bool:
        # NOTE: usable everywhere, so `linear=triton` (aimed at the quantized tables) still builds; bf16_linear runs torch where no rule is timed
        from freetoken.kernel.triton.bf16_linear import triton_path_enabled

        return torch.cuda.is_available() and triton_path_enabled(torch.cuda.current_device())

    def apply(self, layer: Any, x: torch.Tensor) -> torch.Tensor:
        from freetoken.kernel.triton.bf16_linear import bf16_linear

        if x.dtype != layer.weight.dtype:
            return super().apply(layer, x)
        return bf16_linear(x, layer.weight, layer.bias)


@register_method(QuantKind.NONE, LayerKind.LINEAR)
class UnquantizedLinearMethod(LinearMethod):
    candidates = (TritonLinearKernel, TorchLinearKernel)
    split_dims = {"weight": (0, 1)}

    def create_weights(self, layer: Any) -> None:
        g = self.cfg
        layer.weight = torch.empty(g.out_features, g.in_features)
