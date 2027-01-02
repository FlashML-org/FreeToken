"""Mistral Large 5 MTP draft: the checkpoint's own ``mtp_layers.0`` block.

The reference drafter runs that block single-stream (no wide residual, no
lightning indexer): ``mtp_norm(mtp_layers.0(mtp_linear(cat(norm_e(emb(next)),
norm_h(h)))))`` under the target's lm head. The block is built with the
target's own ``DecoderLayer`` under single-block args, and the wide-residual
members -- which have no MTP tensors -- are dropped before the state dict.
"""

from __future__ import annotations

import dataclasses
import os
from typing import TYPE_CHECKING

import torch

from freetoken.layers import LinearReplicated, OPList
from freetoken.layers.base import BaseOP
from freetoken.layers.norm import RMSNorm
from freetoken.layers.quantization import finalize_quant
from freetoken.models.config import FullAttentionGroupConfig
from freetoken.utils import torch_dtype

from .model import DecoderLayer
from .weight import iter_mtp_expert_pieces, iter_mtp_weights

if TYPE_CHECKING:
    from typing import Any

    from freetoken.layers.embedding import VocabParallelEmbedding
    from freetoken.models.config import ModelConfig


def draft_config(config: ModelConfig) -> ModelConfig:
    """One full-attention layer with the target's geometry."""
    groups = [g for g in config.attention_groups if isinstance(g, FullAttentionGroupConfig)]
    group = groups[0] if groups else config.default_full_attention_group()
    return dataclasses.replace(
        config,
        num_layers=1,
        attention_groups=(dataclasses.replace(group, layer_ids=(0,)),),
    )


class MistralLarge5MTPDraft(BaseOP):
    """The next token's hidden from the next token's embedding and the target's hidden."""

    # the draft MTPProposer picks from the target's backends
    attention_backend = None
    draft_config = staticmethod(draft_config)

    @staticmethod
    def relay_width(config: ModelConfig) -> int:
        return config.hidden_size

    @staticmethod
    def check_source(path: str, target_path: str) -> None:
        from freetoken.models.gguf.reader import is_gguf_path
        from freetoken.models.loader import safetensors_weight_map

        if is_gguf_path(path):
            raise ValueError(f"the mistral_large5 MTP draft is the trunk's own mtp_layers.0 block, not {path}")
        if os.path.isdir(path) and not any(name.startswith("mtp_layers.") for name in safetensors_weight_map(path)):
            raise ValueError(f"{path} has no mtp_layers.* tensors")

    def __init__(self, config: Any, target_model) -> None:
        args = config.ml5_args
        draft_args = dataclasses.replace(
            args,
            block_mixers=("full_attention",),
            block_ffns=("moe",),
            num_layers=1,
        )
        self.config = draft_config(config)
        hidden = args.hidden_size
        self.mtp_linear = LinearReplicated(2 * hidden, hidden, has_bias=False)
        self.mtp_norm_e = RMSNorm(hidden, eps=args.norm_eps)
        self.mtp_norm_h = RMSNorm(hidden, eps=args.norm_eps)
        self.layers = OPList([DecoderLayer(draft_args, 0, self.config, 0, None)])
        layer = self.layers.op_list[0]
        # the block's wide-residual members have no MTP tensors and the single-stream
        # draft path never reads them: drop them so the state dict stays strict
        del layer.attention_connection, layer.ffn_connection, layer.shortcut_moe_reader
        self.mtp_norm = RMSNorm(hidden, eps=args.norm_eps)
        # the target's own module; an underscore name keeps it out of this module's state dict
        self._embed_tokens = target_model.model.embed_tokens

    @classmethod
    def load(cls, config: ModelConfig, target_model, model_path: str, device: torch.device, dtype: torch.dtype) -> MistralLarge5MTPDraft:
        with torch.device("meta"), torch_dtype(dtype):
            draft = cls(config, target_model)
        expected = draft.state_dict()
        loaded = {}
        for name, tensor in iter_mtp_weights(model_path, device):
            if name not in expected:
                raise ValueError(f"{model_path}: unexpected MTP tensor {name!r}")
            loaded[name] = tensor.to(device=device, dtype=expected[name].dtype)
        if missing := sorted(set(expected) - set(loaded)):
            raise ValueError(f"{model_path}: MTP tensors missing: {missing}")
        draft.load_state_dict(loaded)
        from freetoken.moe.expert_banks import attach_resident_banks, build_expert_banks

        # packed by the layer's own expert method, as the target's resident layers are
        moe = layer_moe = draft.layers.op_list[0].experts
        banks = build_expert_banks(moe.quant_method, 1, iter_mtp_expert_pieces(model_path), device=device, resident=True)
        attach_resident_banks([layer_moe], banks)
        # not the root: it reaches the target's embedding, which the target finalized already
        finalize_quant(draft.mtp_linear)
        finalize_quant(draft.layers)
        return draft

    @property
    def embed_tokens(self) -> VocabParallelEmbedding:
        return self._embed_tokens

    def forward_hidden(self, embeds: torch.Tensor, prev_hidden: torch.Tensor) -> torch.Tensor:
        """Draft hidden of each row from the embedding of its token and the hidden of the position before it."""
        x = self.mtp_linear.forward(
            torch.cat([self.mtp_norm_e.forward(embeds), self.mtp_norm_h.forward(prev_hidden)], dim=-1)
        )
        layer = self.layers.op_list[0]
        assert layer.ffn_norm is not None and layer.shortcut_moe_pre_norm is not None
        # the reference single-stream pre-norm path: attn residual, then the
        # latent-moe reads its shortcut from the post-attention residual
        s = x + layer.attention.forward(layer.attention_norm.forward(x))  # type: ignore[call-arg]
        ffn_in = layer.ffn_norm.forward(s)
        shortcut_in = layer.shortcut_moe_pre_norm.forward(s)
        routed, shared = layer._moe_forward(ffn_in, shortcut_in)
        return self.mtp_norm.forward(s + routed + shared)

    def head_input(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden
