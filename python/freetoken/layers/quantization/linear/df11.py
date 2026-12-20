"""DF11 Linear: the bf16 weight compressed losslessly at load, decoded bit-for-bit into a shared scratch before each GEMM."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from ..registry import LayerKind, register_method
from ..scheme import QuantKind
from .base import LinearConfig, LinearKernel, LinearMethod
from .unquantized import TorchLinearKernel

DF11_KEYS = ("low8", "bitstream", "chunk_start", "lut")

# decodes on one stream run one layer at a time, so the DF11 linears share one scratch per stream, sized to the largest weight on the device
_SCRATCH: dict[tuple[torch.device, int | None], torch.Tensor] = {}
_LARGEST: dict[torch.device, int] = {}
_GEMM = TorchLinearKernel()


def _scratch(n: int, device: torch.device) -> torch.Tensor:
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    buf = _SCRATCH.get(key)
    if buf is None:
        # the first stream to decode takes the buffer finalize sized, so a single stream allocates no more than one
        buf = _SCRATCH.pop((device, None), None)
    if buf is None or buf.numel() < n:
        buf = torch.empty(max(n, _LARGEST.get(device, 0)), dtype=torch.int16, device=device)
    _SCRATCH[key] = buf
    return buf[:n]


def df11_install(layer: Any, compressed: dict) -> None:
    """Replace ``layer.weight`` with the DF11 tensors of ``compressed``."""
    del layer.weight
    for key in DF11_KEYS:
        setattr(layer, key, compressed[key])
    layer.df11_meta = compressed["meta"]


def df11_bundle(layer: Any) -> dict:
    return {**{key: getattr(layer, key) for key in DF11_KEYS}, "meta": layer.df11_meta}


class Df11LinearKernel(LinearKernel):
    name = "triton"

    def unusable_reason(self, cfg: LinearConfig) -> str | None:
        # the model is built under its dtype, which the loader casts the checkpoint weight to
        dtype = torch.get_default_dtype()
        return None if dtype == torch.bfloat16 else f"DF11 compresses bf16 weights, the model runs {dtype}"

    def finalize(self, layer: Any) -> None:
        from freetoken.kernel.triton.df11 import df11_compress

        df11_install(layer, df11_compress(layer.weight.cuda()))
        # sized here, not in the first forward: every buffer starts at the largest size, so none grows (and frees memory a captured graph reads); a side stream gets its own inside its first capture, from the graph pool
        device = layer.low8.device
        _LARGEST[device] = max(_LARGEST.get(device, 0), layer.out_features * layer.in_features)
        buf = _SCRATCH.get((device, None))
        if buf is None or buf.numel() < _LARGEST[device]:
            _SCRATCH[(device, None)] = torch.empty(_LARGEST[device], dtype=torch.int16, device=device)

    def apply(self, layer: Any, x: torch.Tensor) -> torch.Tensor:
        from freetoken.kernel.triton.df11_decode import df11_decompress

        out = _scratch(layer.out_features * layer.in_features, x.device).view(layer.out_features, layer.in_features)
        return _GEMM.apply(SimpleNamespace(weight=df11_decompress(df11_bundle(layer), out=out), bias=layer.bias), x)


@register_method(QuantKind.DF11, LayerKind.LINEAR)
class Df11LinearMethod(LinearMethod):
    candidates = (Df11LinearKernel,)
    split_dims = {"weight": (0, 1)}
    online = True

    @classmethod
    def refuses(cls, layer: Any) -> str | None:
        from freetoken.layers.embedding import ParallelLMHead

        if isinstance(layer, ParallelLMHead):
            return "the LM head would decode its whole weight every step"
        return None

    def create_weights(self, layer: Any) -> None:
        layer.weight = torch.empty(self.cfg.out_features, self.cfg.in_features)
