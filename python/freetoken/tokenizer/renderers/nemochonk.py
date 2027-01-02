from __future__ import annotations

from pathlib import Path

from .base import ChatRenderer, ChatRenderError, join_text_parts, reject_encoder_kwargs


class NanoTokenizer:
    def __init__(self, model_path):
        try:
            from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        except ImportError as exc:
            raise ImportError("install the freetoken[nemochonk] extra for Tekken") from exc

        self.name_or_path = str(model_path)
        self.chat = MistralTokenizer.from_file(str(Path(model_path) / "tekken.json"))
        self.base = self.chat.instruct_tokenizer.tokenizer
        self.eos_token_id = self.base.eos_id
        self.bos_token_id = self.base.bos_id
        self.pad_token_id = self.base.pad_id
        self.vocab_size = self.base.n_words
        self.all_special_ids = list(self.base.special_ids)

    def __len__(self):
        return self.vocab_size

    def get_added_vocab(self):
        return {self.decode([i]): i for i in self.all_special_ids}

    def encode(self, text, add_special_tokens=True, return_tensors=None):
        ids = self.base.encode(text, bos=add_special_tokens, eos=False)
        if return_tensors is None:
            return ids
        if return_tensors == "pt":
            import torch

            return torch.tensor([ids], dtype=torch.long)
        raise ValueError("NanoTokenizer supports lists and PyTorch tensors")

    def decode(self, ids, skip_special_tokens=False, **kwargs):
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        policy = SpecialTokenPolicy.IGNORE if skip_special_tokens else SpecialTokenPolicy.KEEP
        if isinstance(ids, int):
            ids = [ids]
        return self.base.decode([int(i) for i in ids], special_token_policy=policy)

    def batch_decode(self, sequences, **kwargs):
        return [self.decode(ids, **kwargs) for ids in sequences]


class NanoRenderer(ChatRenderer):
    resolves_effort = True
    add_special_tokens = False

    def render_ids(self, messages, tools, chat_template_kwargs, *, images=None):
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        kwargs = chat_template_kwargs or {}
        reject_encoder_kwargs(kwargs, "NemoChonk")
        if images or tools:
            raise ChatRenderError("NemoChonk currently supports text chat only")
        messages = [{**m, "role": "system"} if m["role"] == "developer" else m
                    for m in join_text_parts(messages)]
        effort = kwargs.get("reasoning_effort") or "high"
        if effort not in ("low", "high", "max"):
            raise ChatRenderError("NemoChonk reasoning_effort must be low, high or max")
        try:
            req = ChatCompletionRequest.from_openai(messages=messages, reasoning_effort=effort)
            return self.tokenizer.chat.encode_chat_completion(req).tokens
        except (ValueError, TypeError) as exc:
            raise ChatRenderError(str(exc)) from exc

    def render_text(self, messages, tools, chat_template_kwargs, *, images=None):
        return self.tokenizer.decode(self.render_ids(messages, tools, chat_template_kwargs, images=images))
