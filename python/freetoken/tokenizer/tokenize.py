from __future__ import annotations

import json
import threading
from copy import deepcopy
from typing import TYPE_CHECKING, Any, List

import torch
from freetoken.message import TokenizeMsg, UserMsg
from freetoken.utils import init_logger
from transformers import PreTrainedTokenizerBase

if TYPE_CHECKING:
    from freetoken.mm.processor import MMProcessor

from .effort import (
    EffortProfile,
    ThinkingProfile,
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
        self, tokenizer: PreTrainedTokenizerBase, mm_processor: MMProcessor | None = None, *, model_path: str | None = None
    ) -> None:
        self.tokenizer = tokenizer
        self.mm_processor = mm_processor  # None: the model takes no images
        # GGUF tokenizers carry no name_or_path, so the server passes the checkpoint path
        self.renderer = select_renderer(tokenizer, model_path if model_path is not None else getattr(tokenizer, "name_or_path", "") or "")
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
            if isinstance(msg.text, list):
                messages, kwargs = self._chat_inputs(msg)
                ids = self.renderer.render_ids(messages, msg.tools, kwargs, images=msg.images)
            else:
                ids = self.tokenizer.encode(msg.text)
            input_ids = torch.tensor(ids, dtype=torch.int32)
            if msg.images:
                if self.mm_processor is None:
                    raise ValueError("image input is not supported for this model")
                mm = self.mm_processor.apply(input_ids, msg.images)
                results.append(
                    UserMsg(
                        uid=msg.uid,
                        input_ids=mm.input_ids,
                        sampling_params=msg.sampling_params,
                        mm_items=mm.mm_items,
                        mrope_positions=mm.mrope_positions,
                        mrope_delta=mm.mrope_delta,
                    )
                )
            else:
                results.append(
                    UserMsg(uid=msg.uid, input_ids=input_ids, sampling_params=msg.sampling_params)
                )
        return results

    def render_prompt(self, msg: TokenizeMsg) -> str:
        """The template/encoder half of ``tokenize``, exposed so the frontend can
        validate a request before committing an SSE stream. Sanitizes
        ``reasoning_effort`` first (or runs the renderer's ``prepare_request``):
        every render path (worker, frontend validation, count_tokens) must
        resolve it identically."""
        if not isinstance(msg.text, list):
            return msg.text
        messages, kwargs = self._chat_inputs(msg)
        return self.renderer.render_text(messages, msg.tools, kwargs, images=msg.images)

    def _chat_inputs(self, msg: TokenizeMsg) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if self.renderer.resolves_effort:
            messages, kwargs = self.renderer.prepare_request(msg.text, msg.chat_template_kwargs)
        else:
            messages = msg.text
            kwargs = self._sanitize_effort(msg.chat_template_kwargs or {})
            if kwargs.get("enable_thinking") is False:
                kwargs = thinking_off_kwargs(kwargs, self.thinking_profile())
        if msg.inline_system_policy is not None:
            if msg.inline_system_policy not in ("auto", "preserve", "fold"):
                raise ValueError(f"invalid inline system policy: {msg.inline_system_policy}")
            if has_inline_system(messages):
                mode = msg.inline_system_policy
                if mode == "auto":
                    mode = self.inline_system_mode(msg.tools, kwargs)
                messages = normalize_inline_system(messages, mode)
        return messages, kwargs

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

