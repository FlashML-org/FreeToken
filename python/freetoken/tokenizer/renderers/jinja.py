from __future__ import annotations

from typing import Any

from .base import ChatRenderer, join_text_parts


class JinjaRenderer(ChatRenderer):
    """Renders with the checkpoint's Jinja chat template."""

    # A jinja chat template owns every special token (HF's apply_chat_template
    # tokenizes with add_special_tokens=False for the same reason): tokenizers
    # that auto-add bos (muse-glimmer's, llama's) would otherwise double it --
    # the template already rendered one.
    add_special_tokens = False

    def render_text(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any],
        *, images: list[bytes] | None = None,
    ) -> str:
        messages = join_text_parts(messages)
        if any(m.get("role") == "developer" for m in messages):
            # OpenAI's "developer" is the newer spelling of "system". Templates that do not
            # name it drop it, raise on it, or render it as a role the model never saw.
            if "developer" not in str(self.tokenizer.chat_template):
                messages = [{**m, "role": "system"} if m.get("role") == "developer" else m for m in messages]
        # Broadcast the effort in every spelling the ecosystem's templates read
        # (muse-glimmer grades ``reasoning_strength``; Jinja ignores undeclared
        # variables) -- the same rule the thinking toggles use. An explicit
        # caller-provided spelling wins over the broadcast.
        if "reasoning_effort" in chat_template_kwargs:
            chat_template_kwargs = dict(chat_template_kwargs)
            chat_template_kwargs.setdefault(
                "reasoning_strength", chat_template_kwargs["reasoning_effort"]
            )
        if tools is not None:
            chat_template_kwargs = {**chat_template_kwargs, "tools": tools}
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **chat_template_kwargs,
        )
        assert isinstance(prompt, str)
        return prompt
