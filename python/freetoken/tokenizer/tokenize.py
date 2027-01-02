from __future__ import annotations

import json
import threading
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Callable, List

import torch
from freetoken.message import TokenizeMsg, UserMsg
from freetoken.utils import init_logger
from transformers import PreTrainedTokenizerBase

if TYPE_CHECKING:
    from freetoken.mm.processor import MMProcessor

from .effort import (
    EffortProfile,
    ThinkingProfile,
    budget_to_effort,
    probe_effort_profile,
    probe_thinking_profile,
    quantize_effort,
    thinking_off_kwargs,
)
from .inline_system import has_inline_system, normalize_inline_system, probe_inline_system
from .renderers import select_renderer

logger = init_logger(__name__)


_EFFORT_PROBE_MESSAGES = [{"role": "user", "content": "ping"}]


class TokenizeManager:
    def __init__(
        self, tokenizer: PreTrainedTokenizerBase, mm_processor: MMProcessor | None = None, *, tokenizer_mode: str = "auto"
    ) -> None:
        self.tokenizer = tokenizer
        self.mm_processor = mm_processor  # None: the model takes no images
        # The server passes the mode it resolved once; "auto" can only read name_or_path, which GGUF tokenizers lack
        self.renderer = select_renderer(tokenizer, tokenizer_mode)
        self._effort_profile: EffortProfile | None = None
        self._thinking_profile: ThinkingProfile | None = None
        self._effort_lock = threading.Lock()
        self._logged_effort_maps: set[tuple[Any, str | int | None]] = set()
        self._inline_system_lock = threading.Lock()
        self._inline_system_modes: dict[str, str] = {}

    def tokenize(self, msgs: List[TokenizeMsg]) -> List[UserMsg]:
        results: List[UserMsg] = []
        # TODO: batch tokenization
        for msg in msgs:
            images = msg.images
            if isinstance(msg.text, list):
                messages, kwargs, images = self._chat_inputs(msg)
                ids = self.renderer.render_ids(messages, msg.tools, kwargs, images=images)
            else:
                ids = self.tokenizer.encode(msg.text)
            input_ids = torch.tensor(ids, dtype=torch.int32)
            grammar = self._grammar_for(msg) if isinstance(msg.text, list) else None
            if images:
                if self.mm_processor is None:
                    raise ValueError("image input is not supported for this model")
                mm = self.mm_processor.apply(input_ids, images)
                results.append(
                    UserMsg(
                        uid=msg.uid,
                        input_ids=mm.input_ids,
                        sampling_params=msg.sampling_params,
                        grammar=grammar,
                        mm_items=mm.mm_items,
                        mrope_positions=mm.mrope_positions,
                        mrope_delta=mm.mrope_delta,
                    )
                )
            else:
                results.append(
                    UserMsg(
                        uid=msg.uid,
                        input_ids=input_ids,
                        sampling_params=msg.sampling_params,
                        grammar=grammar,
                    )
                )
        return results

    def _grammar_for(self, msg: TokenizeMsg) -> str | None:
        """Rendered Lark grammar for a chat request, or None when unconstrained.

        Only tekken tokenizers produce a grammar; any failure degrades to
        unconstrained generation instead of failing the request.
        """
        if not (msg.tools or msg.tool_choice is not None or msg.response_format):
            return None
        from freetoken.engine.grammar import build_grammar

        return build_grammar(
            self.tokenizer,
            tools=msg.tools,
            tool_choice=msg.tool_choice,
            response_format=msg.response_format,
            parallel_tool_calls=msg.parallel_tool_calls,
        )

    def render_prompt(self, msg: TokenizeMsg) -> str:
        """The template/encoder half of ``tokenize``, exposed so the frontend can
        validate a request before committing an SSE stream. Sanitizes
        ``reasoning_effort`` first (or runs the renderer's ``prepare_request``):
        every render path (worker, frontend validation, count_tokens) must
        resolve it identically."""
        if not isinstance(msg.text, list):
            return msg.text
        messages, kwargs, images = self._chat_inputs(msg)
        return self.renderer.render_text(messages, msg.tools, kwargs, images=images)

    def _chat_inputs(self, msg: TokenizeMsg) -> tuple[list[dict[str, Any]], dict[str, Any], list[bytes] | None]:
        images = msg.images
        base_kwargs = dict(msg.chat_template_kwargs or {})
        # Anthropic budget_tokens: a frontend-only concept, mapped onto the
        # checkpoint's gear here (the profile is known only worker-side).
        # Injected before either branch so resolves_effort renderers (DSV4,
        # Qwen4) validate the gear instead of silently losing the budget.
        budget = base_kwargs.pop("thinking_budget_tokens", None)
        if budget is not None and "reasoning_effort" not in base_kwargs:
            gear = budget_to_effort(budget, self.effort_profile())
            if gear is not None:
                base_kwargs["reasoning_effort"] = gear
        if self.renderer.resolves_effort:
            messages, kwargs = self.renderer.prepare_request(msg.text, base_kwargs)
        else:
            messages = msg.text
            kwargs = self._sanitize_effort(base_kwargs)
            if kwargs.get("enable_thinking") is False:
                kwargs = thinking_off_kwargs(kwargs, self.thinking_profile())
        # Templates that read response_format (Mistral's tekken template
        # renders it into [MODEL_SETTINGS]) get the validated wire value;
        # Jinja templates ignore undeclared kwargs, so this is safe elsewhere.
        if msg.response_format is not None:
            kwargs = {**(kwargs or {}), "response_format": msg.response_format}
        if msg.inline_system_policy is not None:
            if msg.inline_system_policy not in ("auto", "preserve", "fold"):
                raise ValueError(f"invalid inline system policy: {msg.inline_system_policy}")
            if has_inline_system(messages):
                mode = msg.inline_system_policy
                if mode == "auto":
                    mode = self.inline_system_mode(msg.tools, kwargs)
                messages = normalize_inline_system(messages, mode)
                # A system message moved past tool results can join runs that prepare_request orders by call, so order them again
                messages, images = reorder_with_images(
                    messages, images, lambda m: self.renderer.prepare_request(m, msg.chat_template_kwargs)[0]
                )
        return messages, kwargs, images

    def inline_system_mode(self, tools: list[dict] | None, kwargs: dict[str, Any]) -> str:
        key = json.dumps([tools, kwargs], sort_keys=True)
        with self._inline_system_lock:
            if key not in self._inline_system_modes:
                mode, reason = probe_inline_system(
                    lambda messages: self._render(messages, deepcopy(tools), deepcopy(kwargs)), self.tokenizer
                )
                if len(self._inline_system_modes) >= 128:
                    self._inline_system_modes.pop(next(iter(self._inline_system_modes)))
                self._inline_system_modes[key] = mode
                logger.info("Anthropic inline system policy: %s (%s)", mode, reason)
            return self._inline_system_modes[key]

    def _render(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any],
        *, images: list[bytes] | None = None,
    ) -> str:
        """Raw render, no effort sanitation — the probe needs unsupported values
        to actually reach the template so rejection is observable."""
        return self.renderer.render_text(messages, tools, chat_template_kwargs, images=images)

    def effort_profile(self) -> EffortProfile:
        """The checkpoint's effort vocabulary, probed on first use and cached
        for the process lifetime."""
        with self._effort_lock:
            if self._effort_profile is None:
                self._effort_profile = probe_effort_profile(self._probe_render)
                logger.info(
                    "reasoning-effort profile: supported=%s default=%s",
                    sorted(self._effort_profile.supported) or "(none)",
                    self._effort_profile.default,
                )
            return self._effort_profile

    def thinking_profile(self) -> ThinkingProfile:
        """The checkpoint's thinking controls (toggle behavior + effort
        vocabulary), probed on first use and cached for the process lifetime.
        Feeds the /v1/cache/status gear derivation."""
        efforts = self.effort_profile()
        with self._effort_lock:
            if self._thinking_profile is None:
                self._thinking_profile = probe_thinking_profile(self._probe_render, efforts)
            return self._thinking_profile

    def _probe_render(
        self, kwargs: dict[str, Any], tools: list[dict[str, Any]] | None
    ) -> str:
        return self._render(_EFFORT_PROBE_MESSAGES, tools, kwargs)

    def _sanitize_effort(self, chat_template_kwargs: dict[str, Any]) -> dict[str, Any]:
        if "reasoning_effort" not in chat_template_kwargs:
            return chat_template_kwargs
        raw = chat_template_kwargs.get("reasoning_effort")
        mapped = quantize_effort(raw, self.effort_profile())
        if mapped == raw:
            return chat_template_kwargs
        # raw is client-controlled and may be unhashable (a JSON list/dict).
        key = (raw if isinstance(raw, str) else repr(raw), mapped)
        if key not in self._logged_effort_maps:
            self._logged_effort_maps.add(key)
            logger.info(
                "reasoning_effort %r is not supported by this checkpoint; using %s",
                raw,
                mapped if mapped is not None else "the template default",
            )
        sanitized = dict(chat_template_kwargs)
        if mapped is None:
            del sanitized["reasoning_effort"]
        else:
            sanitized["reasoning_effort"] = mapped
        return sanitized


def reorder_with_images(
    messages: list[dict[str, Any]],
    images: list[bytes] | None,
    reorder: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[bytes] | None]:
    """``reorder(messages)``, with ``images`` permuted to stay with the image parts they fill."""
    parts = image_parts(messages)
    if not images or len(parts) != len(images):
        return reorder(messages), images
    tag = "freetoken_image_index"
    for k, part in enumerate(parts):
        part[tag] = k
    try:
        messages = reorder(messages)
        order = [part.pop(tag) for part in image_parts(messages)]
    finally:
        for part in parts:
            part.pop(tag, None)
    return messages, [images[k] for k in order]


def image_parts(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        part
        for message in messages if isinstance(message.get("content"), list)
        for part in message["content"] if isinstance(part, dict) and part.get("type") == "image"
    ]
