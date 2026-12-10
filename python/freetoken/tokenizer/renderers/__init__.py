from __future__ import annotations

from transformers import PreTrainedTokenizerBase

from freetoken.utils import is_qwen4_checkpoint

from .base import ChatRenderError, ChatRenderer, join_text_parts
from .dsv4 import Dsv4Renderer, load_dsv4_encoder
from .jinja import JinjaRenderer
from .qwen4 import Qwen4Renderer

# hf: the chat template, or the DeepSeek-V4 encoder a checkpoint ships without one; dsv4: that encoder even next to a template
TOKENIZER_MODES = ("auto", "hf", "dsv4", "qwen4")


def resolve_tokenizer_mode(model_path: str) -> str:
    """The mode ``auto`` stands for."""
    return "qwen4" if is_qwen4_checkpoint(model_path) else "hf"


def select_renderer_class(tokenizer_mode: str) -> type[ChatRenderer]:
    """The renderer class for a resolved mode, for callers that hold no tokenizer; hf maps to JinjaRenderer."""
    return {"qwen4": Qwen4Renderer, "dsv4": Dsv4Renderer}.get(tokenizer_mode, JinjaRenderer)


def select_renderer(tokenizer: PreTrainedTokenizerBase, tokenizer_mode: str = "auto") -> ChatRenderer:
    if tokenizer_mode == "auto":
        tokenizer_mode = resolve_tokenizer_mode(getattr(tokenizer, "name_or_path", "") or "")
    if tokenizer_mode == "qwen4":
        return Qwen4Renderer(tokenizer)
    encoder = load_dsv4_encoder(tokenizer, force=tokenizer_mode == "dsv4")
    if encoder is not None:
        return Dsv4Renderer(tokenizer, encoder)
    if tokenizer_mode == "dsv4":
        raise ValueError("--tokenizer-mode dsv4 needs a checkpoint with encoding/encoding_dsv4.py or encoding/encoding.py")
    return JinjaRenderer(tokenizer)


__all__ = [
    "TOKENIZER_MODES",
    "ChatRenderError",
    "ChatRenderer",
    "Dsv4Renderer",
    "JinjaRenderer",
    "Qwen4Renderer",
    "join_text_parts",
    "resolve_tokenizer_mode",
    "select_renderer",
    "select_renderer_class",
]
