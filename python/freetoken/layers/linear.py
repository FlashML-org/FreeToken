from __future__ import annotations

from typing import List

import torch
from freetoken.distributed import ParallelGroup, get_parallel
from freetoken.utils import div_even

from .base import BaseOP
from .quantization import LayerKind, QuantConfig, quant_method_for
from .quantization.scheme import QuantKind, fp8_block_size


def _register_linear_shards(
    layer: BaseOP,
    axis: int,
    group: ParallelGroup,
    segments: tuple[tuple[int, bool], ...] | None = None,
) -> None:
    """Attach ShardSpecs for every sharded tensor created by ``layer.quant_method``."""
    from freetoken.distributed.plan import AxisShard, SegmentedShard, ShardSpec

    spec: ShardSpec = SegmentedShard(axis, segments) if segments is not None else AxisShard(axis)
    kind = layer.quant_method.kind

    if kind in (QuantKind.NONE, QuantKind.DF11):
        layer.register_shard("weight", spec, group=group)
    elif kind is QuantKind.FP8_BLOCK:
        block = fp8_block_size(layer.quant_method.cfg.scheme)
        layer.register_shard("weight", spec, group=group)
        if segments is not None:
            if any(size % block != 0 for size, _ in segments):
                raise ValueError(
                    f"{getattr(layer, 'prefix', '') or type(layer).__name__}: block-fp8 segmented shard requires "
                    f"segment sizes divisible by {block}, got {segments}"
                )
            scale_spec: ShardSpec = SegmentedShard(axis, tuple((size // block, split) for size, split in segments))
        else:
            scale_spec = AxisShard(axis)
        layer.register_shard("weight_scale_inv", scale_spec, group=group)
    elif kind is QuantKind.MXFP8:
        layer.register_shard("weight", spec, group=group)
        layer.register_shard("weight_scale_inv", spec, group=group)
    elif kind is QuantKind.FP8_TENSOR:
        layer.register_shard("weight", spec, group=group)
        if axis == 0:
            layer.register_shard("weight_scale", spec, group=group)
    elif kind is QuantKind.NVFP4:
        layer.register_shard("weight", spec, group=group)
        layer.register_shard("weight_scale", spec, group=group)
        if axis == 0:
            layer.register_shard("weight_global", spec, group=group)
    else:
        raise ValueError(
            f"{getattr(layer, 'prefix', '') or type(layer).__name__}: tensor parallelism cannot shard {kind.value} linear weights"
        )

    if axis == 0 and getattr(layer, "bias", None) is not None:
        layer.register_shard("bias", spec, group=group)


class _LinearTPImpl(BaseOP):
    """Real implementation of a linear layer with tensor parallelism.

    The weights are declared and applied by ``quant_method``, picked from ``quant_config`` by
    the layer's ``prefix``; without a config the layer is plain bf16."""

    quant_layer_kind = LayerKind.LINEAR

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
    ):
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

    def finalize(self) -> None:
        self.quant_method.finalize(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_method.apply(self, x)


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
        self._group = group
        super().__init__(
            input_size, output_size, input_size, tp_output_size, has_bias,
            output_sizes=tp_output_sizes, quant_config=quant_config, prefix=prefix,
        )
        if group.size > 1:
            _register_linear_shards(self, axis=0, group=group, segments=tuple((size, True) for size in output_sizes))


class LinearColParallel(_LinearTPImpl):
    """Single column-parallel linear projection sharded evenly along output rows (axis 0)."""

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
        local_output_size = div_even(output_size, group.size)
        self._group = group
        super().__init__(
            input_size, output_size, input_size, local_output_size, has_bias,
            quant_config=quant_config, prefix=prefix,
        )
        if group.size > 1:
            _register_linear_shards(self, axis=0, group=group)


class LinearQKVMerged(_LinearTPImpl):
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
        full_isize = hidden_size
        full_osize = (num_qo_heads + 2 * num_kv_heads) * head_dim
        local_isize = hidden_size
        local_osize = (local_num_qo + 2 * local_num_kv) * head_dim
        self._group = group
        super().__init__(
            full_isize, full_osize, local_isize, local_osize, has_bias,
            output_sizes=[local_num_qo * head_dim, local_num_kv * head_dim, local_num_kv * head_dim],
            quant_config=quant_config, prefix=prefix,
        )


class LinearOProj(_LinearTPImpl):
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
        self._group = group
        self._tp_size = group.size
        super().__init__(
            full_isize, full_osize, local_isize, local_osize, has_bias,
            quant_config=quant_config, prefix=prefix,
        )
        if group.size > 1:
            _register_linear_shards(self, axis=1, group=group)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.quant_method.apply(self, x)
        return self._group.all_reduce(y)


class LinearRowParallel(_LinearTPImpl):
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
        self._group = group
        self._tp_size = group.size
        super().__init__(
            input_size, output_size, local_input_size, local_output_size, has_bias,
            quant_config=quant_config, prefix=prefix,
        )
        if group.size > 1:
            _register_linear_shards(self, axis=1, group=group)

    def forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        """``reduce=False`` returns this rank's partial sum, for a caller that folds it into a later all-reduce."""
        y = self.quant_method.apply(self, x)
        if reduce:
            y = self._group.all_reduce(y)
        return y
