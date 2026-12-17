from __future__ import annotations

from typing import ClassVar, List

import torch
from freetoken.distributed import ParallelGroup, ShardPart, ShardSpec, get_parallel
from freetoken.utils import div_even

from .base import BaseOP
from .quantization import LayerKind, QuantConfig, quant_method_for
from .quantization.linear.base import Segments


def _register_split(layer: BaseOP, axis: int, full_size: int, group: ParallelGroup, segments: Segments | None = None) -> None:
    # split_layout raises for formats that cannot be split, and those still serve one GPU
    if group.size == 1:
        return
    for name, (dim, parts) in layer.quant_method.split_layout(layer, axis, segments or (ShardPart(full_size),)).items():
        layer.register_shard(name, ShardSpec(dim, None if segments is None else parts))
    if axis == 1 and layer.bias is not None:
        layer.register_shard("bias", ShardSpec(once=True))


class _LinearTPImpl(BaseOP):
    """Real implementation of a linear layer with tensor parallelism.

    The weights are declared and applied by ``quant_method``, picked from ``quant_config`` by
    the layer's ``prefix``; without a config the layer is plain bf16."""

    quant_layer_kind = LayerKind.LINEAR
    # the dim this layer type splits across its group: 0 = output rows, 1 = input columns, None = whole on every rank
    split_axis: ClassVar[int | None] = None

    def __init__(
        self,
        full_isize: int,
        full_osize: int,
        local_isize: int,
        local_osize: int,
        has_bias: bool,
        *,
        output_sizes: List[int] | None = None,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
        group: ParallelGroup | None = None,
        segments: Segments | None = None,
    ):
        self._group = group
        self.full_input_size = full_isize
        self.full_output_size = full_osize
        self.local_input_size = local_isize
        self.local_output_size = local_osize
        self.has_bias = has_bias
        self.prefix = prefix
        # the TP-local shape the quant method declares weights for; fused projections list their segments
        self.in_features = local_isize
        self.out_features = local_osize
        self.output_sizes = tuple(output_sizes or (local_osize,))
        self.quant_method = quant_method_for(quant_config, self, prefix)
        self.quant_method.create_weights(self)
        self.bias = torch.empty(local_osize) if has_bias else None
        self._lora = None
        if self.split_axis is not None:
            full = full_osize if self.split_axis == 0 else full_isize
            _register_split(self, self.split_axis, full, group, segments)

    def finalize(self) -> None:
        self.quant_method.finalize(self)

    def _apply_with_lora(self, x: torch.Tensor) -> torch.Tensor:
        y = self.quant_method.apply(self, x)
        if self._lora is not None:
            y = self._lora.apply(x, y)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._apply_with_lora(x)


class LinearReplicated(_LinearTPImpl):
    """
    Linear layer where weights are replicated (not sharded) across all TP ranks.
    Each GPU holds the full weight matrix.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
        *,
        output_sizes: List[int] | None = None,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ):
        super().__init__(
            full_isize=input_size,
            full_osize=output_size,
            local_isize=input_size,
            local_osize=output_size,
            has_bias=has_bias,
            output_sizes=output_sizes,
            quant_config=quant_config,
            prefix=prefix,
        )


class LinearColParallelMerged(_LinearTPImpl):
    split_axis = 0

    def __init__(
        self,
        input_size: int,
        output_sizes: List[int],
        has_bias: bool,
        *,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
        group: ParallelGroup | None = None,
    ):
        group = group or get_parallel().tp
        tp_output_sizes = [div_even(size, group.size) for size in output_sizes]
        output_size = sum(output_sizes)
        tp_output_size = sum(tp_output_sizes)
        super().__init__(
            input_size, output_size, input_size, tp_output_size, has_bias,
            output_sizes=tp_output_sizes, quant_config=quant_config, prefix=prefix,
            group=group, segments=tuple(ShardPart(size) for size in output_sizes),
        )


class LinearColParallel(_LinearTPImpl):
    """Single column-parallel linear projection sharded along output rows (axis 0).

    When ``num_heads`` is given, shards by head (replicating one head per rank when ``num_heads < group.size``).
    """

    split_axis = 0

    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
        *,
        num_heads: int | None = None,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
        group: ParallelGroup | None = None,
    ):
        group = group or get_parallel().tp
        segments: Segments | None = None
        if num_heads is not None:
            local_heads = div_even(num_heads, group.size, allow_replicate=True)
            local_output_size = local_heads * div_even(output_size, num_heads)
            segments = (ShardPart(output_size, max_ways=num_heads),)
        else:
            local_output_size = div_even(output_size, group.size)
        super().__init__(
            input_size, output_size, input_size, local_output_size, has_bias,
            quant_config=quant_config, prefix=prefix, group=group, segments=segments,
        )


class LinearQKVMerged(_LinearTPImpl):
    split_axis = 0

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_qo_heads: int,
        num_kv_heads: int,
        has_bias: bool,
        *,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
        group: ParallelGroup | None = None,
    ):
        group = group or get_parallel().tp

        local_num_qo = div_even(num_qo_heads, group.size)
        local_num_kv = div_even(num_kv_heads, group.size, allow_replicate=True)
        full_q, full_kv = num_qo_heads * head_dim, num_kv_heads * head_dim
        full_isize = hidden_size
        full_osize = full_q + 2 * full_kv
        local_isize = hidden_size
        local_osize = (local_num_qo + 2 * local_num_kv) * head_dim
        super().__init__(
            full_isize, full_osize, local_isize, local_osize, has_bias,
            output_sizes=[local_num_qo * head_dim, local_num_kv * head_dim, local_num_kv * head_dim],
            quant_config=quant_config, prefix=prefix,
            group=group,
            segments=(
                ShardPart(full_q),
                ShardPart(full_kv, max_ways=num_kv_heads),
                ShardPart(full_kv, max_ways=num_kv_heads),
            ),
        )


class LinearOProj(_LinearTPImpl):
    split_axis = 1

    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
        *,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
        group: ParallelGroup | None = None,
    ):
        group = group or get_parallel().tp
        full_isize = input_size
        full_osize = output_size
        local_isize = div_even(input_size, group.size)
        local_osize = output_size
        super().__init__(
            full_isize, full_osize, local_isize, local_osize, has_bias,
            quant_config=quant_config, prefix=prefix, group=group,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self._apply_with_lora(x)
        return self._group.all_reduce(y)


class LinearRowParallel(_LinearTPImpl):
    split_axis = 1

    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
        *,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
        group: ParallelGroup | None = None,
    ):
        group = group or get_parallel().tp
        local_input_size = div_even(input_size, group.size)
        local_output_size = output_size
        super().__init__(
            input_size, output_size, local_input_size, local_output_size, has_bias,
            quant_config=quant_config, prefix=prefix, group=group,
        )

    def forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        """``reduce=False`` returns this rank's partial sum, for a caller that folds it into a later all-reduce."""
        y = self._apply_with_lora(x)
        if reduce:
            y = self._group.all_reduce(y)
        return y
