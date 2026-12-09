"""The linear side: per-layer config, the kernel ABC and the Method base."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from ..method import QuantMethod
from ..scheme import QuantScheme


@dataclass(frozen=True)
class LinearConfig:
    """What a linear kernel may look at to accept or decline a layer: the TP-local shape and the weight scheme."""

    in_features: int
    out_features: int
    # fused segments along N; a plain linear is one segment
    output_sizes: tuple[int, ...] = ()
    scheme: QuantScheme | None = None

    def __post_init__(self) -> None:
        if not self.output_sizes:
            object.__setattr__(self, "output_sizes", (self.out_features,))
        if sum(self.output_sizes) != self.out_features:
            raise ValueError(f"output_sizes {self.output_sizes} do not sum to {self.out_features}")

    @classmethod
    def from_layer(cls, layer: Any, scheme: QuantScheme | None) -> "LinearConfig":
        return cls(layer.in_features, layer.out_features, tuple(layer.output_sizes), scheme)


class LinearKernel(ABC):
    """One backend for one linear kind: says whether it can run a layer, then finalizes and applies it."""

    name: ClassVar[str]

    def unusable_reason(self, cfg: LinearConfig) -> str | None:
        return None

    def worth_it(self, cfg: LinearConfig) -> bool:
        return True

    def finalize(self, layer: Any) -> None:
        pass

    @abstractmethod
    def apply(self, layer: Any, x: torch.Tensor) -> torch.Tensor: ...


# (size, max_ways) parts of a fused dim: None splits across all ranks, 1 stays whole, k > 1 cuts into min(k, tp) slices
Segments = tuple[tuple[int, int | None], ...]


class LinearMethod(QuantMethod):
    """Declares a linear layer's weights for its kind; finalize and apply go to the kernel."""

    # for each tensor create_weights makes, its dims that run along the layer's (output, input); None = no such dim
    # a method that leaves this None cannot be split across GPUs
    split_dims: ClassVar[dict[str, tuple[int | None, int | None]] | None] = None

    @abstractmethod
    def create_weights(self, layer: Any) -> None: ...

    def finalize(self, layer: Any) -> None:
        self.kernel.finalize(layer)

    def apply(self, layer: Any, x: torch.Tensor) -> torch.Tensor:
        return self.kernel.apply(layer, x)

    def split_layout(self, layer: Any, axis: int, segments: Segments) -> dict[str, tuple[int, Segments]]:
        """For each tensor of ``layer`` split along ``axis`` (0 = output, 1 = input): its cut dim and ``segments`` scaled to its size there."""
        if self.split_dims is None:
            raise ValueError(f"{layer.prefix}: tensor parallelism cannot shard {self.kind.value} linear weights")
        dims = {**self.split_dims, "bias": (0, None)}
        local = layer.out_features if axis == 0 else layer.in_features
        layout = {}
        for name, t in vars(layer).items():
            if name.startswith("_") or not isinstance(t, torch.Tensor):
                continue
            if name not in dims:
                raise ValueError(f"{layer.prefix}: {type(self).__name__}.split_dims does not list {name}")
            dim = dims[name][axis]
            if dim is None:
                continue
            n = t.shape[dim]
            if any(size * n % local for size, _ in segments):
                raise ValueError(f"{layer.prefix}: parts {segments} do not map onto the {n} entries of {name} dim {dim}")
            layout[name] = (dim, tuple((size * n // local, max_ways) for size, max_ways in segments))
        return layout
