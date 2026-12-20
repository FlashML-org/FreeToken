"""Mistral Large 5 (model_type mistral_large5; NemoChonk-Nano-95B-A7B-Preview).

40 decoder blocks from a 72-char hybrid_layer_pattern: GDP linear attention or
NoPE sparse MQA (with a lightning indexer) mixers, each with a latent shortcut
MoE (512 mxfp4 experts top-10 + 1 shared), a dense MLP, or no FFN, wired by a
3-stream wide residual. params.json is the config, tekken.json the tokenizer.

P0 scope: dense attention (indexer filtered), the engine offload layer for the
latent MoE experts, wide residual and fp8 fold; the lightning indexer, MTP and
vision tower are P1.
"""

from .config import (
    MistralLarge5Args,
    blocks_of_sublayers,
    build_params_shim,
    load_args,
    parse_config,
    parse_hybrid_layer_pattern,
)
from .model import MistralLarge5ForConditionalGeneration, MistralLarge5Model
from .tokenizer import load_tekken_tokenizer
from .weight import iter_expert_pieces, iter_vision_weights, iter_weights

__all__ = [
    "MistralLarge5Args",
    "MistralLarge5ForConditionalGeneration",
    "MistralLarge5Model",
    "blocks_of_sublayers",
    "build_params_shim",
    "iter_expert_pieces",
    "iter_vision_weights",
    "iter_weights",
    "load_args",
    "load_tekken_tokenizer",
    "parse_config",
    "parse_hybrid_layer_pattern",
]
