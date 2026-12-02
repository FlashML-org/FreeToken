from __future__ import annotations

from typing import List, Sequence

import torch
from freetoken.distributed import Comm, DistributedCommunicator, DistributedInfo, NoOpComm, get_tp_info
from freetoken.utils import div_even

from .base import BaseOP
from .quantization import LayerKind, QuantConfig, quant_method_for
from .quantization.scheme import QuantKind, fp8_block_size


def _resolve_tp(
    tp_info: DistributedInfo | None,
    comm: Comm | None,
    *,
    needs_comm: bool,
) -> tuple[DistributedInfo, Comm]:
    """Resolve explicit plan tp_info/comm or fall back to legacy global TP state."""
    if tp_info is None:
        tp_info = get_tp_info()
        if comm is None:
            comm = DistributedCommunicator() if (needs_comm and tp_info.size > 1) else NoOpComm()
    elif comm is None:
        comm = NoOpComm()
    return tp_info, comm


def _register_linear_shards(
    layer: BaseOP,
    axis: int,
    segments: tuple[tuple[int, bool], ...] | None = None,
) -> None:
    """Attach ShardSpecs for every sharded tensor created by ``layer.quant_method``."""
    from freetoken.distributed.plan import AxisShard, SegmentedShard, ShardSpec

    spec: ShardSpec = SegmentedShard(axis, segments) if segments is not None else AxisShard(axis)
    kind = layer.quant_method.kind

    if kind in (QuantKind.NONE, QuantKind.DF11):
        layer.register_shard("weight", spec)
    elif kind is QuantKind.FP8_BLOCK:
        block = fp8_block_size(layer.quant_method.cfg.scheme)
        layer.register_shard("weight", spec)
        if segments is not None:
            if any(size % block != 0 for size, _ in segments):
                raise ValueError(
                    f"{getattr(layer, 'prefix', '') or type(layer).__name__}: block-fp8 segmented shard requires "
                    f"segment sizes divisible by {block}, got {segments}"
                )
            scale_spec: ShardSpec = SegmentedShard(axis, tuple((size // block, split) for size, split in segments))
        else:
            scale_spec = AxisShard(axis)
        layer.register_shard("weight_scale_inv", scale_spec)
    elif kind is QuantKind.MXFP8:
        layer.register_shard("weight", spec)
        layer.register_shard("weight_scale_inv", spec)
    elif kind is QuantKind.FP8_TENSOR:
        layer.register_shard("weight", spec)
        if axis == 0:
            layer.register_shard("weight_scale", spec)
    elif kind is QuantKind.NVFP4:
        layer.register_shard("weight", spec)
        layer.register_shard("weight_scale", spec)
        if axis == 0:
            layer.register_shard("weight_global", spec)
    else:
        raise ValueError(
            f"{getattr(layer, 'prefix', '') or type(layer).__name__}: tensor parallelism cannot shard {kind.value} linear weights"
        )

    if axis == 0 and getattr(layer, "bias", None) is not None:
        layer.register_shard("bias", spec)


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
        split_segments: Sequence[bool] | None = None,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
        tp_info: DistributedInfo | None = None,
    ):
        tp_info, _ = _resolve_tp(tp_info, None, needs_comm=False)
        splits = tuple(split_segments) if split_segments is not None else (True,) * len(output_sizes)
        if len(splits) != len(output_sizes):
            raise ValueError(f"split_segments length {len(splits)} does not match output_sizes length {len(output_sizes)}")
        tp_output_sizes = [div_even(size, tp_info.size) if split else size for size, split in zip(output_sizes, splits)]
        output_size = sum(output_sizes)
        tp_output_size = sum(tp_output_sizes)
        self._tp_info = tp_info
        super().__init__(
            input_size, output_size, input_size, tp_output_size, has_bias,
            output_sizes=tp_output_sizes, quant_config=quant_config, prefix=prefix,
        )
        if tp_info.size > 1 and any(splits):
            segments = tuple(zip(output_sizes, splits))
            _register_linear_shards(self, axis=0, segments=segments)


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
        tp_info: DistributedInfo | None = None,
    ):
        tp_info, _ = _resolve_tp(tp_info, None, needs_comm=False)
        local_output_size = div_even(output_size, tp_info.size)
        self._tp_info = tp_info
        super().__init__(
            input_size, output_size, input_size, local_output_size, has_bias,
            quant_config=quant_config, prefix=prefix,
        )
        if tp_info.size > 1:
            _register_linear_shards(self, axis=0)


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
    ):
        tp_info = get_tp_info()

        local_num_qo = div_even(num_qo_heads, tp_info.size)
        local_num_kv = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        full_isize = hidden_size
        full_osize = (num_qo_heads + 2 * num_kv_heads) * head_dim
        local_isize = hidden_size
        local_osize = (local_num_qo + 2 * local_num_kv) * head_dim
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
        tp_info: DistributedInfo | None = None,
        comm: Comm | None = None,
    ):
        tp_info, comm = _resolve_tp(tp_info, comm, needs_comm=True)
        full_isize = input_size
        full_osize = output_size
        local_isize = div_even(input_size, tp_info.size)
        local_osize = output_size
        self._tp_info = tp_info
        self._comm = comm
        self._tp_size = tp_info.size
        super().__init__(
            full_isize, full_osize, local_isize, local_osize, has_bias,
            quant_config=quant_config, prefix=prefix,
        )
        if tp_info.size > 1:
            _register_linear_shards(self, axis=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.quant_method.apply(self, x)
        return self._comm.all_reduce(y)


class LinearRowParallel(_LinearTPImpl):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
        *,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
        tp_info: DistributedInfo | None = None,
        comm: Comm | None = None,
    ):
        tp_info, comm = _resolve_tp(tp_info, comm, needs_comm=True)
        local_input_size = div_even(input_size, tp_info.size)
        local_output_size = output_size
        self._tp_info = tp_info
        self._comm = comm
        self._tp_size = tp_info.size
        super().__init__(
            input_size, output_size, local_input_size, local_output_size, has_bias,
            quant_config=quant_config, prefix=prefix,
        )
        if tp_info.size > 1:
            _register_linear_shards(self, axis=1)

    def forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        """``reduce=False`` returns this rank's partial sum, for a caller that folds it into a later all-reduce."""
        y = self.quant_method.apply(self, x)
        if reduce:
            y = self._comm.all_reduce(y)
        return y
