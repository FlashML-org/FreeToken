"""Tekken tokenizer for Mistral native releases (tekken.json, no HF tokenizer files).

``MistralCommonBackend`` wraps ``mistral_common``'s TekkenTokenizer and satisfies
the engine's PreTrainedTokenizerBase duck contract (apply_chat_template, encode,
decode, eos/pad ids). The v15 tekken format (model_settings builder, reasoning
effort) needs mistral_common >= 1.13.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from typing import Any

from freetoken.utils.hf import optional_hf_file

TEKKEN_NAME = "tekken.json"
# private-use codepoints: absent from any BPE vocab, so the sentinel's subword
# run is stable when spliced into the rendered prompt
_IMAGE_SENTINEL = "\ue000\ue001"


class _TekkenChatTokenizer:
    """MistralCommonBackend whose chat template accepts the server's bare
    ``{"type": "image"}`` parts.

    The server renders with ``tokenize=False`` and then re-encodes the text, but
    tekken ``encode`` is plain BPE with no special-token handling: every control
    token (``[INST]``, ``[IMG]``) would shatter back into text fragments. So the
    render path computes ids once through the tokenized-template path (where
    specials stay atomic), splices image placeholders in, and pairs them with
    the rendered text; the matching ``encode`` returns the stored ids.
    """

    def __init__(self, tokenizer: Any, image_token_id: int) -> None:
        object.__setattr__(self, "_tk", tokenizer)
        self._image_token_id = image_token_id
        self._pair: OrderedDict[str, list[int]] = OrderedDict()
        try:
            enc = tokenizer(_IMAGE_SENTINEL, add_special_tokens=False)
        except TypeError:
            enc = None
        if enc is not None and "input_ids" in enc:
            self._sentinel_ids = list(enc["input_ids"])
        else:
            self._sentinel_ids = list(tokenizer.encode(_IMAGE_SENTINEL))
        self._image_surface = self._find_image_surface(tokenizer, image_token_id)

    @classmethod
    def _find_image_surface(cls, tokenizer: Any, image_token_id: int) -> str:
        # a readable placeholder in the rendered text; the real ids come from
        # the paired encode, not from round-tripping this string
        for cand in (lambda: tokenizer.convert_ids_to_tokens(image_token_id), lambda: tokenizer.decode([image_token_id])):
            try:
                surface = cand()
            except Exception:  # backend may lack either API; next candidate covers it
                continue
            if surface:
                return surface
        raise ValueError(
            f"image token id {image_token_id} has no surface form"
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tk, name)

    def _render_image_parts(self, messages: list[dict]) -> list[dict]:
        rendered = []
        for message in messages:
            content = message.get("content")
            if isinstance(content, list) and any(
                isinstance(p, dict) and p.get("type") == "image" for p in content
            ):
                content = [
                    {"type": "text", "text": _IMAGE_SENTINEL}
                    if isinstance(p, dict) and p.get("type") == "image"
                    else p
                    for p in content
                ]
                message = {**message, "content": content}
            rendered.append(message)
        return rendered

    def _ids(self, rendered: list[dict], add_generation_prompt: bool, **kwargs: Any) -> list[int]:
        ids = self._tk.apply_chat_template(
            rendered,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        if not isinstance(ids, list):
            ids = list(ids["input_ids"])  # BatchEncoding is not a dict subclass
        # BPE may merge the sentinel's edge chars with adjacent text, so match
        # the context-stable core and leave merged edge tokens as harmless
        # whitespace-like remnants next to the image placeholder
        sent = self._sentinel_ids
        core = sent[1:-1] if len(sent) >= 4 else sent
        if not core:
            return ids
        out, i = [], 0
        while i < len(ids):
            if ids[i : i + len(core)] == core:
                out.append(self._image_token_id)
                i += len(core)
            else:
                out.append(ids[i])
                i += 1
        return out

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> Any:
        rendered = self._render_image_parts(messages)
        # The ML5 template grades thinking only via reasoning_effort (low/high/max,
        # default high) and ignores enable_thinking/thinking_mode, so a generic
        # thinking-off request would render at full effort. Translate the toggle
        # onto the template's own vocabulary: off -> the lowest gear.
        if "reasoning_effort" not in kwargs and (
            kwargs.get("enable_thinking") is False or kwargs.get("thinking_mode") == "disabled"
        ):
            kwargs = {**kwargs, "reasoning_effort": "low"}
        ids = self._ids(rendered, add_generation_prompt, **kwargs)
        if tokenize:
            return ids
        text = self._tk.apply_chat_template(
            rendered,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        text = text.replace(_IMAGE_SENTINEL, self._image_surface)
        if len(self._pair) >= 16:
            self._pair.popitem(last=False)
        self._pair[text] = ids
        return text

    def encode(self, text: str, **kwargs: Any) -> Any:
        ids = self._pair.get(text)
        if ids is None:
            return self._tk.encode(text, **kwargs)
        if kwargs.get("return_tensors") == "pt":
            import torch

            return torch.tensor([ids], dtype=torch.int64)
        return list(ids)


def load_tekken_tokenizer(model_path: str) -> Any:
    tekken = optional_hf_file(model_path, TEKKEN_NAME)
    if tekken is None:
        raise ValueError(
            f"{model_path}: no {TEKKEN_NAME} found for the tekken tokenizer"
        )
    try:
        from transformers.tokenization_mistral_common import MistralCommonBackend
    except ImportError as exc:
        raise ImportError(
            f"serving {model_path} needs the Mistral tekken tokenizer: "
            "pip install 'mistral_common>=1.13' (v15 tekken format)"
        ) from exc
    # MistralCommonBackend takes the file path, not a MistralTokenizer object.
    tokenizer = MistralCommonBackend(str(tekken))
    if tokenizer.eos_token_id is None:
        raise ValueError(f"{tekken}: tekken tokenizer has no eos token")
    image_token_id = _image_token_id(model_path)
    if image_token_id is not None:
        tokenizer = _TekkenChatTokenizer(tokenizer, image_token_id)
    return tokenizer


def _image_token_id(model_path: str) -> int | None:
    params = optional_hf_file(model_path, "params.json")
    if params is None:
        return None
    try:
        with open(params, encoding="utf-8") as f:
            ve = json.load(f).get("vision_encoder") or {}
        return int(ve["image_token_id"])
    except (OSError, ValueError, KeyError):
        return None


__all__ = ["TEKKEN_NAME", "load_tekken_tokenizer"]
