"""Tekken tokenizer for Mistral native releases (tekken.json, no HF tokenizer files).

``MistralCommonBackend`` wraps ``mistral_common``'s TekkenTokenizer and satisfies
the engine's PreTrainedTokenizerBase duck contract (apply_chat_template, encode,
decode, eos/pad ids). The v15 tekken format (model_settings builder, reasoning
effort) needs mistral_common >= 1.13.
"""

from __future__ import annotations

import json
from typing import Any

from freetoken.utils.hf import optional_hf_file

TEKKEN_NAME = "tekken.json"
# private-use codepoints: absent from any BPE vocab, so the sentinel's subword
# run is stable when spliced into the rendered prompt
_IMAGE_SENTINEL = "\ue000\ue001"


class _TekkenChatTokenizer:
    """MistralCommonBackend whose chat template accepts the server's bare
    ``{"type": "image"}`` parts: they render as one [IMG] placeholder token."""

    def __init__(self, tokenizer: Any, image_token_id: int) -> None:
        object.__setattr__(self, "_tk", tokenizer)
        self._image_token_id = image_token_id
        try:
            enc = tokenizer("x", add_special_tokens=False)
        except TypeError:
            enc = None
        if enc is not None and "input_ids" in enc:
            # probe: text encodes verbatim; MistralCommonBackend.encode prepends BOS
            sent = tokenizer(_IMAGE_SENTINEL, add_special_tokens=False)["input_ids"]
        else:
            sent = list(tokenizer.encode(_IMAGE_SENTINEL))
            bos = getattr(tokenizer, "bos_token_id", None)
            if bos is not None and sent and sent[0] == bos:
                sent = sent[1:]
        self._sentinel_ids = list(sent)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tk, name)

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> Any:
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
        ids = self._tk.apply_chat_template(
            rendered,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        if not isinstance(ids, list):
            ids = list(ids["input_ids"])  # BatchEncoding is not a dict subclass
        sent, out, i = self._sentinel_ids, [], 0
        while i < len(ids):
            if ids[i : i + len(sent)] == sent:
                out.append(self._image_token_id)
                i += len(sent)
            else:
                out.append(ids[i])
                i += 1
        return out if tokenize else self._tk.decode(out)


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
