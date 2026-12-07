from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import torch

from freetoken.layers import (
    BaseOP,
    LinearColParallelMerged,
    LinearRowParallel,
    gelu_and_mul,
    gelu_tanh_and_mul,
    silu_and_mul,
)
from freetoken.utils import nvtx_annotate

if TYPE_CHECKING:
    import torch

    from freetoken.core import Batch
    from freetoken.distributed import ParallelGroup
    from freetoken.layers.quantization import QuantConfig

    from .config import ModelConfig


class BaseLLMModel(ABC, BaseOP):
    @abstractmethod
    def forward(self) -> torch.Tensor: ...

    @contextmanager
    def forward_host_ctx(self, batch: Batch, use_graph: bool):
        """Around one forward dispatch: enter before it is enqueued, exit right after. A backend that feeds the forward from host memory overrides this."""
        yield


@runtime_checkable
class SupportsMultimodal(Protocol):
    """What the engine asks of a model that serves multimodal items; the text forward takes its token embeddings from embed_input_ids."""

    def encode(self, item: MMItem) -> torch.Tensor:
        """``[item.num_tokens, D]`` soft tokens for one item of any modality the family serves, on the model device."""
        ...

    def place_encoder_weights(self, mode: str) -> None:
        """Every encoder tower's weights: ``gpu`` resident or ``host`` streamed from pinned banks."""
        ...


class FeatureSink(Protocol):
    """Where a forward hands per-row hidden states to a draft model; set on ``batch.features``.

    A CUDA graph replays the sink it was captured with, never the one set at replay: write only to buffers the draft owns, keep no per-step state on the sink.
    """

    wanted_layers: frozenset[int]

    def final_hidden(self, x: torch.Tensor) -> None:
        """Every row's final hidden state, once per forward: the LM head's input, or what the model hands over itself before the head."""
        ...

    def layer_output(self, layer_id: int, x: torch.Tensor, residual: torch.Tensor | None = None, num_streams: int = 1) -> None:
        """A layer's output rows, ``x + residual`` (``x`` alone when ``residual`` is None), ``[T, num_streams*H]`` stream-major; called only for layers in ``wanted_layers``. The sum is left to the sink, so it adds only the rows it keeps. The forward may overwrite ``x`` and ``residual`` afterwards, so copy what is kept."""
        ...


def embed_input_ids(embed_tokens, input_ids: torch.Tensor, batch: Batch) -> torch.Tensor:
    """Token embeddings of the batch; on a chunk with multimodal rows, batch.mm_embeds' leading columns replace the rows batch.mm_rows."""
    if batch.mm_embeds is None:
        return embed_tokens.forward(input_ids)
    # multimodal rows carry content pad ids above the vocab: clamp for the lookup, the copy overwrites those rows
    x = embed_tokens.forward(input_ids.clamp(max=embed_tokens.num_embeddings - 1))
    x.index_copy_(0, batch.mm_rows, batch.mm_embeds[:, : x.shape[1]].to(x.dtype))
    return x


class GatedMLP(BaseOP):
    def __init__(
        self,
        config: ModelConfig,
        *,
        intermediate_size: int | None = None,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ):
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_up_proj = LinearColParallelMerged(
            config.hidden_size,
            [intermediate_size, intermediate_size],
            has_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )

        fn_map = {"silu": silu_and_mul, "gelu": gelu_and_mul, "gelu_tanh": gelu_tanh_and_mul}
        act_fn = fn_map.get(config.hidden_act, None)
        if act_fn is None:
            raise ValueError(f"Unsupported activation function: {config.hidden_act}")
        self.act_fn = act_fn
        self.down_proj = LinearRowParallel(
            intermediate_size,
            config.hidden_size,
            has_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )

    @nvtx_annotate("MLP")
    def forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        gate_up = self.gate_up_proj.forward(x)
        del x
        y = self.act_fn(gate_up)
        del gate_up
        return self.down_proj.forward(y, reduce=reduce)


def validate_gqa_parallel(tp: ParallelGroup, model_config: ModelConfig, model_path: str | None = None) -> None:
    """Validate a GQA model's geometry and checkpoint compatibility under ``tp`` before GPU allocation."""
    n = tp.size
    if n == 1:
        return
    c = model_config
    name = c.architectures[0]
    kv_groups = [g for g in c.attention_groups if g.kind in ("full", "swa")]
    kv_counts = {g.num_kv_heads for g in kv_groups} or {c.num_kv_heads}
    splits: dict[str, bool] = {
        f"{c.num_qo_heads} query heads": c.num_qo_heads % n == 0,
        f"a {c.vocab_size}-token vocab": c.vocab_size % n == 0,
    }
    for nkv in sorted(kv_counts):
        splits[f"{nkv} KV heads"] = nkv % n == 0 or n % nkv == 0
    has_dense_mlp = (not c.moe_enabled) or c.first_k_dense_replace > 0 or c.model_type == "gemma4"
    if has_dense_mlp and c.intermediate_size > 0:
        splits[f"the {c.intermediate_size}-wide MLP"] = c.intermediate_size % n == 0
    if c.moe_enabled:
        shared = c.shared_expert_intermediate_size or (c.moe_intermediate_size * c.n_shared_experts)
        if shared > 0:
            splits[f"the {shared}-wide shared expert"] = shared % n == 0
    if (e_args := getattr(c, "gemma4_e_args", None)) is not None:
        if e_args.per_layer_vocab_size > 0:
            splits[f"a {e_args.per_layer_vocab_size}-token per-layer vocab"] = e_args.per_layer_vocab_size % n == 0
        if e_args.kv_shared_intermediate_size > 0:
            splits[f"the {e_args.kv_shared_intermediate_size}-wide KV-shared MLP"] = e_args.kv_shared_intermediate_size % n == 0
    for what, ok in splits.items():
        if not ok:
            raise ValueError(f"{name} cannot split {what} {n} ways; pass a --tp that does")
    if model_path is not None and c.is_moe:
        from freetoken.distributed.plan import validate_split_expert_checkpoint

        validate_split_expert_checkpoint(model_path)


__all__ = ["BaseLLMModel", "GatedMLP", "validate_gqa_parallel"]
