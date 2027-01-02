from __future__ import annotations

from transformers import PreTrainedTokenizerBase

from freetoken.utils import cached_load_hf_config

from .base import ChatRenderError, ChatRenderer, join_text_parts
from .dsv4 import Dsv41Renderer, Dsv4Renderer
from .jinja import JinjaRenderer
from .nemochonk import NanoRenderer
from .qwen4 import Qwen4Renderer

# hf: the chat template; the others: that family's chat encoder
TOKENIZER_MODES = ("auto", "hf", "dsv4", "dsv41", "qwen4", "nemochonk")

_RENDERERS: dict[str, type[ChatRenderer]] = {
    "nemochonk": NanoRenderer,
    "dsv4": Dsv4Renderer,
    "dsv41": Dsv41Renderer,
    "qwen4": Qwen4Renderer,
}
# Registry architecture -> the mode auto picks. GGUFs map through their registry keys; a Qwen4 GGUF gets its own from its tokenizer (models/gguf/config.py)
_ARCH_TO_MODE = {
    "NemoChonkForCausalLM": "nemochonk",
    "DeepseekV4ForCausalLM": "dsv4",
    "DeepseekV4GGUFForCausalLM": "dsv4",
    "DeepseekV41ForCausalLM": "dsv41",
    "DeepseekV41GGUFForCausalLM": "dsv41",
    "Qwen4MoeForConditionalGeneration": "qwen4",
    "Qwen4MoeGGUFForCausalLM": "qwen4",
}


def resolve_tokenizer_mode(model_path: str) -> str:
    """The mode ``auto`` stands for."""
    try:
        architectures = cached_load_hf_config(model_path).architectures or []
    except Exception:  # noqa: BLE001 -- an unreadable checkpoint fails later with the loader's own error
        return "hf"
    return _ARCH_TO_MODE.get(architectures[0] if architectures else "", "hf")


def select_renderer_class(tokenizer_mode: str) -> type[ChatRenderer]:
    """The renderer class for a resolved mode, for callers that hold no tokenizer; hf maps to JinjaRenderer."""
    return _RENDERERS.get(tokenizer_mode, JinjaRenderer)


def select_renderer(tokenizer: PreTrainedTokenizerBase, tokenizer_mode: str = "auto") -> ChatRenderer:
    if tokenizer_mode == "auto":
        tokenizer_mode = resolve_tokenizer_mode(getattr(tokenizer, "name_or_path", "") or "")
    return select_renderer_class(tokenizer_mode)(tokenizer)


__all__ = [
    "TOKENIZER_MODES",
    "ChatRenderError",
    "ChatRenderer",
    "Dsv41Renderer",
    "Dsv4Renderer",
    "JinjaRenderer",
    "Qwen4Renderer",
    "join_text_parts",
    "resolve_tokenizer_mode",
    "select_renderer",
    "select_renderer_class",
]
