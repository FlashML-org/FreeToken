from __future__ import annotations

import json
from typing import Any

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerBase

from ..effort import EFFORT_SCALE
from .base import ChatRenderError, ChatRenderer
from .qwen4_encoding import Qwen4ChatEncoder

# Effort names clients send, onto the four the encoder accepts (SGLang's table)
_EFFORTS = {
    "none": "off",
    "off": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "ultra": "xhigh",
    "max": "xhigh",
}
_ENCODER_KWARGS = ("enable_thinking", "reasoning_effort", "preserve_thinking")


class Qwen4SegmentTokenizer:
    """Tokenizes the encoder's segments: protocol text may hold control tokens, message text never does."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self._full = tokenizer.backend_tokenizer
        spec = json.loads(self._full.to_str())
        spec["added_tokens"] = []
        self._plain = Tokenizer.from_str(json.dumps(spec))

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        tok = self._full if allow_special else self._plain
        return tok.encode(text, add_special_tokens=False).ids


def _encoder_effort(value: Any) -> str:
    if isinstance(value, str) and value.strip().lower() in _EFFORTS:
        return _EFFORTS[value.strip().lower()]
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 0.99:
        # numbers take the nearest named level on the engine's effort scale, so 0.9 and "high" agree
        return _EFFORTS[min(EFFORT_SCALE, key=lambda name: (abs(EFFORT_SCALE[name] - value), -EFFORT_SCALE[name]))]
    raise ChatRenderError(
        f"unsupported reasoning_effort {value!r} for Qwen4; expected one of {sorted(_EFFORTS)} or a number in [0, 0.99]"
    )


class Qwen4Renderer(ChatRenderer):
    """Renders with the Qwen4 checkpoint's chat encoder, tokenizing each segment on its own."""

    add_special_tokens = False
    resolves_effort = True
    _reorderer = Qwen4ChatEncoder(None)  # its tool-result reordering never tokenizes

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        super().__init__(tokenizer)
        self.encoder = Qwen4ChatEncoder(Qwen4SegmentTokenizer(tokenizer))

    @classmethod
    def prepare_request(
        cls, messages: list[dict[str, Any]], chat_template_kwargs: dict[str, Any] | None
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        kwargs = dict(chat_template_kwargs or {})
        if kwargs.get("chat_template") is not None:
            raise ChatRenderError("Qwen4 renders with its checkpoint encoder and accepts no chat_template")
        if kwargs.get("continue_final_message"):
            raise ChatRenderError("Qwen4 rendering does not support continue_final_message")
        if kwargs.get("add_generation_prompt") not in (None, True):
            raise ChatRenderError("Qwen4 rendering always adds the generation prompt")
        for key in ("enable_thinking", "preserve_thinking"):
            if kwargs.get(key) is not None and not isinstance(kwargs[key], bool):
                raise ChatRenderError(f"unsupported {key} {kwargs[key]!r} for Qwen4; expected true or false")

        # Resolve the thinking state once, so the parser reads the same enable_thinking the prompt was built from
        enable = kwargs.get("enable_thinking")
        effort = kwargs.get("reasoning_effort")
        if effort is not None:
            effort = _encoder_effort(effort)
            if enable is not None and enable != (effort != "off"):
                raise ChatRenderError(
                    f"conflicting thinking settings for Qwen4: enable_thinking={enable!r} with reasoning_effort={effort!r}"
                )
        elif enable is False:
            effort = "off"
        if effort is not None:
            kwargs["reasoning_effort"] = effort
            kwargs["enable_thinking"] = effort != "off"
        # The encoder renders tool results in call order; order them before image refs are collected so images fill their own slots
        return cls._reorderer._reorder_tool_results(messages), kwargs

    def render_text(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any],
        *, images: list[bytes] | None = None,
    ) -> str:
        tools, kwargs = self._encoder_args(tools, chat_template_kwargs)
        try:
            return self.encoder.render_string(messages, tools, add_generation_prompt=True, **kwargs)
        except ValueError as exc:
            raise ChatRenderError(str(exc)) from exc

    def render_ids(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any],
        *, images: list[bytes] | None = None,
    ) -> list[int]:
        tools, kwargs = self._encoder_args(tools, chat_template_kwargs)
        try:
            return self.encoder.render_tokens(messages, tools, add_generation_prompt=True, **kwargs)
        except ValueError as exc:
            raise ChatRenderError(str(exc)) from exc

    @staticmethod
    def _encoder_args(
        tools: list[dict[str, Any]] | None, chat_template_kwargs: dict[str, Any]
    ) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
        if tools is None:
            tools = chat_template_kwargs.get("tools")
        return tools, {k: chat_template_kwargs[k] for k in _ENCODER_KWARGS if k in chat_template_kwargs}
