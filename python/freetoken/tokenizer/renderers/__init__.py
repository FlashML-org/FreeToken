from __future__ import annotations

from transformers import PreTrainedTokenizerBase

from .base import ChatRenderer
from .dsv4 import Dsv4Renderer, load_dsv4_encoder
from .jinja import JinjaRenderer


def select_renderer(tokenizer: PreTrainedTokenizerBase) -> ChatRenderer:
    encoder = load_dsv4_encoder(tokenizer)
    if encoder is not None:
        return Dsv4Renderer(tokenizer, encoder)
    return JinjaRenderer(tokenizer)


__all__ = ["ChatRenderer", "Dsv4Renderer", "JinjaRenderer", "select_renderer"]
