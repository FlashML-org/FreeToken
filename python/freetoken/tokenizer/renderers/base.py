from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from transformers import PreTrainedTokenizerBase


def join_text_parts(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages whose content is only text parts get that text as one string, as chat templates expect."""
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
            m = {**m, "content": "".join(p.get("text") or "" for p in content)}
        out.append(m)
    return out


class ChatRenderError(ValueError):
    """The request cannot be rendered for this model (a client error)."""


def reject_encoder_kwargs(chat_template_kwargs: dict[str, Any], family: str) -> None:
    """Reject the template kwargs a checkpoint encoder has no knob for."""
    if chat_template_kwargs.get("chat_template") is not None:
        raise ChatRenderError(f"{family} renders with its checkpoint encoder and accepts no chat_template")
    if chat_template_kwargs.get("continue_final_message"):
        raise ChatRenderError(f"{family} rendering does not support continue_final_message")
    if chat_template_kwargs.get("add_generation_prompt") not in (None, True):
        raise ChatRenderError(f"{family} rendering always adds the generation prompt")


class ChatRenderer(ABC):
    """Turns a chat request (messages, tools, template kwargs, images) into the prompt the model was trained on."""

    add_special_tokens: ClassVar[bool]
    # True: prepare_request settles reasoning_effort / enable_thinking, so the generic effort quantization is skipped
    resolves_effort: ClassVar[bool] = False

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

    @classmethod
    def prepare_request(
        cls, messages: list[dict[str, Any]], chat_template_kwargs: dict[str, Any] | None
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """Rewrite a request before the server collects its images and builds its parsers; needs no tokenizer."""
        return messages, chat_template_kwargs

    @abstractmethod
    def render_text(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any],
        *, images: list[bytes] | None = None,
    ) -> str:
        """The prompt as text, for request validation and the template probes."""

    def render_ids(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any],
        *, images: list[bytes] | None = None,
    ) -> list[int]:
        """The prompt token ids the engine runs."""
        prompt = self.render_text(messages, tools, chat_template_kwargs, images=images)
        return self.tokenizer.encode(prompt, add_special_tokens=self.add_special_tokens)
