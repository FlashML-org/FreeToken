"""Tekken tokenizer for Mistral native releases (tekken.json, no HF tokenizer files).

``MistralCommonBackend`` wraps ``mistral_common``'s TekkenTokenizer and satisfies
the engine's PreTrainedTokenizerBase duck contract (apply_chat_template, encode,
decode, eos/pad ids). The v15 tekken format (model_settings builder, reasoning
effort) needs mistral_common >= 1.13.
"""

from __future__ import annotations

from typing import Any

from freetoken.utils.hf import optional_hf_file

TEKKEN_NAME = "tekken.json"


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
    return tokenizer


__all__ = ["TEKKEN_NAME", "load_tekken_tokenizer"]
