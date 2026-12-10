from __future__ import annotations

from transformers import PreTrainedTokenizerBase

from freetoken.utils import is_qwen4_checkpoint

from .base import ChatRenderError, ChatRenderer
from .dsv4 import Dsv4Renderer, load_dsv4_encoder
from .jinja import JinjaRenderer
from .qwen4 import Qwen4Renderer


def select_renderer_class(model_path: str) -> type[ChatRenderer]:
    """The renderer class the server uses before any tokenizer is loaded; DSV4 is told apart only once one is."""
    if is_qwen4_checkpoint(model_path):
        return Qwen4Renderer
    return JinjaRenderer


def select_renderer(tokenizer: PreTrainedTokenizerBase, model_path: str) -> ChatRenderer:
    cls = select_renderer_class(model_path)
    if cls is not JinjaRenderer:
        return cls(tokenizer)
    encoder = load_dsv4_encoder(tokenizer)
    if encoder is not None:
        return Dsv4Renderer(tokenizer, encoder)
    return JinjaRenderer(tokenizer)


__all__ = [
    "ChatRenderError",
    "ChatRenderer",
    "Dsv4Renderer",
    "JinjaRenderer",
    "Qwen4Renderer",
    "select_renderer",
    "select_renderer_class",
]
