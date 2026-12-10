from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from transformers import PreTrainedTokenizerBase


class ChatRenderer(ABC):
    """Turns a chat request (messages, tools, template kwargs, images) into the prompt the model was trained on."""

    add_special_tokens: ClassVar[bool]

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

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
