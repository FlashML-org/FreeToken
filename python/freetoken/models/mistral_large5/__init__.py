"""Mistral Large 5 (model_type mistral_large5; NemoChonk-Nano-95B-A7B-Preview).

40 decoder blocks from a 72-char hybrid_layer_pattern: GDP linear attention or
NoPE sparse MQA (with a lightning indexer) mixers, each with a latent shortcut
MoE (512 mxfp4 experts top-10 + 1 shared), a dense MLP, or no FFN, wired by a
3-stream wide residual. params.json is the config, tekken.json the tokenizer.

P0 scope: config fold + tekken tokenizer + checkpoint plumbing. The model and
weight modules arrive with the decoder phase.
"""

from .config import (
    MistralLarge5Args,
    blocks_of_sublayers,
    build_params_shim,
    load_args,
    parse_config,
    parse_hybrid_layer_pattern,
)
from .tokenizer import load_tekken_tokenizer

__all__ = [
    "MistralLarge5Args",
    "blocks_of_sublayers",
    "build_params_shim",
    "load_args",
    "load_tekken_tokenizer",
    "parse_config",
    "parse_hybrid_layer_pattern",
]
