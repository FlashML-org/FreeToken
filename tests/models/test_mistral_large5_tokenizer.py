from __future__ import annotations

from freetoken.models.mistral_large5.tokenizer import _TekkenChatTokenizer


class _FakeTekken:
    """Records the kwargs the template is rendered with; returns fixed ids."""

    def __init__(self):
        self.calls = []

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1, 2, 3]}

    def encode(self, text, **kwargs):
        # Distinct from the template ids: a cache miss shatters [IMG] into BPE
        # fragments, which the mm processor then rejects as no image block.
        return [999]

    def convert_ids_to_tokens(self, token_id):
        return "<image>"

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kwargs):
        self.calls.append(dict(kwargs))
        return [42, 13, 1] if tokenize else "rendered"


def _tokenizer():
    return _TekkenChatTokenizer(_FakeTekken(), image_token_id=42)


def test_thinking_off_translates_to_low_effort():
    tk = _tokenizer()
    tk.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=True, enable_thinking=False)
    assert tk._tk.calls[-1]["reasoning_effort"] == "low"
    tk.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=True, thinking_mode="disabled")
    assert tk._tk.calls[-1]["reasoning_effort"] == "low"


def test_text_render_then_encode_returns_template_ids():
    # JinjaRenderer.render_ids renders with tokenize=False, then re-encodes the
    # text; encode must return the paired template ids, not the BPE shatter.
    tk = _tokenizer()
    text = tk.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image"}]}],
        tokenize=False,
    )
    assert tk.encode(text, add_special_tokens=False) == [42, 13, 1]


def test_explicit_effort_and_default_are_untouched():
    tk = _tokenizer()
    tk.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=True, reasoning_effort="high")
    assert tk._tk.calls[-1]["reasoning_effort"] == "high"
    tk.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=True)
    assert "reasoning_effort" not in tk._tk.calls[-1]
