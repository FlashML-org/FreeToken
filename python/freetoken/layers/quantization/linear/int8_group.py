"""int8 weight with one bf16 scale per 32 input elements (ModelOpt INT8_PB_WO)."""

from __future__ import annotations

from typing import Any

import torch

from ..registry import LayerKind, register_method
from ..scheme import INT8_GROUP as GROUP, QuantKind
from .base import LinearKernel, LinearMethod


class TritonInt8GroupLinearKernel(LinearKernel):
    """W8A16: CUDA-core GEMV at M <= 2, a tensor-core GEMM template above."""

    name = "triton"

    def finalize(self, layer: Any) -> None:
        from freetoken.kernel.triton.int8_group_linear import gemm_counters

        layer._gemm_counters = gemm_counters(layer.weight.shape[0], layer.weight.device)

    def apply(self, layer: Any, x: torch.Tensor) -> torch.Tensor:
        from freetoken.kernel.triton.int8_group_linear import int8_group_linear

        return int8_group_linear(x, layer.weight, layer.weight_scale, layer._gemm_counters, layer.bias)


@register_method(QuantKind.INT8_GROUP, LayerKind.LINEAR)
class Int8GroupLinearMethod(LinearMethod):
    candidates = (TritonInt8GroupLinearKernel,)
    split_dims = {"weight": (0, 1), "weight_scale": (0, 1)}

    def create_weights(self, layer: Any) -> None:
        g = self.cfg
        if g.in_features % GROUP:
            raise ValueError(f"int8 group quant needs in_features divisible by {GROUP}, got {g.in_features}")
        layer.weight = torch.empty(g.out_features, g.in_features, dtype=torch.int8)
        layer.weight_scale = torch.empty(g.out_features, g.in_features // GROUP, dtype=torch.bfloat16)
