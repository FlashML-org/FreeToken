from __future__ import annotations

import functools
import json
import re
import uuid
from collections.abc import Callable
from types import ModuleType
from typing import Any

from tokenizers import Tokenizer

from . import dsv4_encoding, dsv41_encoding
from ..inline_system import InlineSystemError, normalize_inline_system
from .base import ChatRenderError, ChatRenderer, reject_encoder_kwargs

# Effort names clients send, onto the encoders' tiers ("off" turns thinking off); deepseek-recipe's table
_EFFORTS = {
    "none": "off",
    "off": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "high",
    "ultra": "max",
    "max": "max",
}
_THINKING_MODES = {"thinking": True, "enabled": True, "chat": False, "disabled": False}
# Client text is wrapped in these (with a per-call nonce) so its added-token spellings encode as plain text, as vLLM's V4.1 tokenizer does
_ESCAPE_OPEN = "\ue000"
_ESCAPE_CLOSE = "\ue001"
_IMAGE_PLACEHOLDER = dsv4_encoding.IMAGE_PLACEHOLDER
# The only added tokens assistant content and reasoning keep as tokens (vLLM, deepseek-recipe)
_ASSISTANT_SPECIAL_TOKENS = frozenset({
    "<｜ref｜>", "<｜/ref｜>", "<｜box｜>", "<｜/box｜>", "<｜point｜>", "<｜/point｜>", "<｜polygon｜>", "<｜/polygon｜>",
})


def _explicit_thinking(kwargs: dict[str, Any], family: str) -> bool | None:
    """The thinking state the request sets with thinking_mode / thinking / enable_thinking, or None."""
    states = set()
    mode = kwargs.get("thinking_mode")
    if mode is not None:
        if not isinstance(mode, str) or mode not in _THINKING_MODES:
            raise ChatRenderError(f"unsupported thinking_mode {mode!r} for {family}; expected one of {sorted(_THINKING_MODES)}")
        states.add(_THINKING_MODES[mode])
    for key in ("thinking", "enable_thinking"):
        if kwargs.get(key) is not None:
            if not isinstance(kwargs[key], bool):
                raise ChatRenderError(f"unsupported {key} {kwargs[key]!r} for {family}; expected true or false")
            states.add(kwargs[key])
    if len(states) > 1:
        raise ChatRenderError(f"conflicting thinking settings for {family}")
    return states.pop() if states else None


class Dsv4Renderer(ChatRenderer):
    """Renders with the DeepSeek-V4 chat encoder (``dsv4_encoding``)."""

    # the encoder writes BOS itself
    add_special_tokens = False
    resolves_effort = True
    encoder: ModuleType = dsv4_encoding
    family = "DeepSeek-V4"
    default_effort: str = "high"
    # V4 has no system turn token: a system message after the first turn would run into its neighbours
    fold_inline_system = True

    @classmethod
    def encoder_effort(cls, value: Any) -> str | int:
        if isinstance(value, str) and value.strip().lower() in _EFFORTS:
            return _EFFORTS[value.strip().lower()]
        raise ChatRenderError(f"unsupported reasoning_effort {value!r} for {cls.family}; expected one of {sorted(_EFFORTS)}")

    @classmethod
    def prepare_request(
        cls, messages: list[dict[str, Any]], chat_template_kwargs: dict[str, Any] | None
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if not messages:
            raise ChatRenderError(f"{cls.family} needs at least one message")
        kwargs = dict(chat_template_kwargs or {})
        reject_encoder_kwargs(kwargs, cls.family)
        thinking = _explicit_thinking(kwargs, cls.family)
        if kwargs.get("drop_thinking") is not None and not isinstance(kwargs["drop_thinking"], bool):
            raise ChatRenderError(f"unsupported drop_thinking {kwargs['drop_thinking']!r} for {cls.family}; expected true or false")
        effort = kwargs.pop("reasoning_effort", None)
        if effort is not None:
            effort = cls.encoder_effort(effort)
        if thinking is None:
            thinking = effort != "off"
        kwargs.pop("thinking", None)
        kwargs.pop("thinking_mode", None)
        kwargs["enable_thinking"] = thinking
        if thinking:
            kwargs["reasoning_effort"] = cls.default_effort if effort in (None, "off") else effort
        # developer is system here, as in SGLang; the V4 encoder would drop developer turns in thinking mode and V4.1 rejects them
        messages = [{**m, "role": "system"} if m.get("role") == "developer" else m for m in messages]
        if cls.fold_inline_system:
            messages = [_join_system_text(m) for m in messages]
            try:
                messages = normalize_inline_system(messages, "fold")
            except InlineSystemError as exc:
                raise ChatRenderError(str(exc)) from exc
        # The encoder renders tool results in call order; order them before image refs are collected so images fill their own slots
        return _order_tool_results(messages), kwargs

    def render_text(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any],
        *, images: list[bytes] | None = None,
    ) -> str:
        return self._render(messages, tools, chat_template_kwargs, images)

    def render_ids(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any],
        *, images: list[bytes] | None = None,
    ) -> list[int]:
        """The prompt ids, with every added-token spelling in client text encoded as plain text."""
        nonce = uuid.uuid4().hex
        prompt = self._render(messages, tools, chat_template_kwargs, images, self._escapes(nonce))
        if nonce not in prompt:
            return self.tokenizer.encode(prompt, add_special_tokens=False)
        # Added tokens outside the escaped spans are the protocol's; the text between two of them is encoded whole, without the added vocabulary
        added = self.tokenizer.get_added_vocab()
        regions: list[str] = []
        special_ids: list[int] = []
        run: list[str] = []
        for index, part in enumerate(re.split(f"{_ESCAPE_OPEN}{nonce}:(.*?){_ESCAPE_CLOSE}", prompt, flags=re.DOTALL)):
            if index % 2:
                run.append(part)
                continue
            pos = 0
            for m in self._added_tokens_re.finditer(part):
                run.append(part[pos:m.start()])
                regions.append("".join(run))
                run.clear()
                special_ids.append(added[m.group(0)])
                pos = m.end()
            run.append(part[pos:])
        regions.append("".join(run))
        encodings = self._plain_tokenizer.encode_batch(regions, add_special_tokens=False)
        ids: list[int] = []
        for encoding, special_id in zip(encodings, special_ids):
            ids.extend(encoding.ids)
            ids.append(special_id)
        ids.extend(encodings[-1].ids)
        return ids

    def _escapes(self, nonce: str) -> tuple[Callable[[str], str], Callable[[str], str]] | None:
        if self._added_tokens_re is None:
            return None
        return _escaper(self._added_tokens_re, self._token_edges, nonce), _escaper(self._assistant_tokens_re, self._token_edges, nonce)

    @functools.cached_property
    def _added_tokens_re(self) -> re.Pattern[str] | None:
        return _added_tokens_pattern(list(self.tokenizer.get_added_vocab()))

    @functools.cached_property
    def _assistant_tokens_re(self) -> re.Pattern[str] | None:
        return _added_tokens_pattern([t for t in self.tokenizer.get_added_vocab() if t not in _ASSISTANT_SPECIAL_TOKENS])

    @functools.cached_property
    def _token_edges(self) -> tuple[frozenset[str], frozenset[str], int]:
        tokens = list(self.tokenizer.get_added_vocab())
        heads = frozenset(t[:i] for t in tokens for i in range(1, len(t)))
        tails = frozenset(t[i:] for t in tokens for i in range(1, len(t)))
        return heads, tails, max(map(len, tokens), default=0)

    @functools.cached_property
    def _plain_tokenizer(self) -> Tokenizer:
        spec = json.loads(self.tokenizer.backend_tokenizer.to_str())
        spec["added_tokens"] = []
        return Tokenizer.from_str(json.dumps(spec))

    def _render(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any],
        images: list[bytes] | None,
        escapes: tuple[Callable[[str], str], Callable[[str], str]] | None = None,
    ) -> str:
        # Text parts stay apart: the encoders join content blocks with a blank line
        rendered_messages = [dict(message) for message in messages]
        image_data = iter(images) if images is not None else None
        for message in rendered_messages:
            if isinstance(message.get("content"), list):
                content = []
                for part in message["content"]:
                    if isinstance(part, dict) and part.get("type") == "image":
                        # Prerender still has refs; the tokenizer worker receives fetched bytes.
                        # The checkpoint encoder validates sources even when rendering only text.
                        ref = part.get("freetoken_ref")
                        if image_data is not None:
                            try:
                                part = {"type": "image", "data": next(image_data)}
                            except StopIteration:
                                raise ValueError("image blocks outnumber fetched images") from None
                        elif ref is not None:
                            key = "data" if ref["kind"] == "b64" else "url"
                            part = {"type": "image", key: ref["data"]}
                    content.append(part)
                message["content"] = content
            if message.get("tool_calls"):
                message["tool_calls"] = _dsv4_tool_calls(message["tool_calls"])
        if escapes is not None:
            rendered_messages = [_escape_message(m, *escapes) for m in rendered_messages]
            tools = _escape_deep(tools, escapes[0])
        # The encoders reject the image placeholder in text; client text gets it back after rendering, as plain text
        image_mark = f"{_ESCAPE_OPEN}{uuid.uuid4().hex}{_ESCAPE_CLOSE}"
        hide = functools.partial(_replace_text, old=_IMAGE_PLACEHOLDER, new=image_mark)
        rendered_messages = [_map_message_text(m, hide) for m in rendered_messages]
        rendered_messages = self._encoder_messages(rendered_messages, tools)

        # The effort goes to the encoder as given: prepare_request already mapped it, and the probes need the encoder's own validation
        thinking = _explicit_thinking(chat_template_kwargs, self.family) is not False
        effort = chat_template_kwargs.get("reasoning_effort")
        if effort is None:
            effort = self.default_effort
        extra = {"drop_thinking": chat_template_kwargs["drop_thinking"]} if chat_template_kwargs.get("drop_thinking") is not None else {}
        try:
            prompt = self.encoder.encode_messages(
                rendered_messages,
                thinking_mode="thinking" if thinking else "chat",
                reasoning_effort=effort if thinking else None,
                **extra,
            )
        except (AssertionError, ValueError, NotImplementedError) as exc:
            # the encoders reject bad input with assert and NotImplementedError too
            raise ChatRenderError(_strip_escapes(str(exc).replace(image_mark, _IMAGE_PLACEHOLDER))) from exc
        last = rendered_messages[-1].get("role") if rendered_messages else None
        if last == "assistant" or (last == "system" and len(rendered_messages) == 1):
            # the encoders open no assistant turn after a final assistant message or a lone system message; deepseek-recipe and vLLM do
            prompt += dsv4_encoding.ASSISTANT_SP_TOKEN + (dsv4_encoding.thinking_start_token if thinking else dsv4_encoding.thinking_end_token)
        return prompt.replace(image_mark, _IMAGE_PLACEHOLDER)

    def _encoder_messages(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        # V4 has no system turn token, so adjacent system messages would run together; join them as deepseek-recipe does
        merged: list[dict[str, Any]] = []
        for m in messages:
            prev = merged[-1] if merged else None
            if (
                prev is not None and prev.get("role") == "system" and m.get("role") == "system"
                and all(isinstance(x.get("content"), (str, type(None))) for x in (prev, m))
            ):
                merged[-1] = {**prev, "content": "\n\n".join(c for c in (prev.get("content"), m.get("content")) if c)}
                continue
            merged.append(m)
        if tools:
            _attach_tools_to_dsv4_messages(merged, tools)
        return merged


class Dsv41Renderer(Dsv4Renderer):
    """Renders with the DeepSeek-V4.1 chat encoder (``dsv41_encoding``), which also takes a 1-100 effort budget."""

    encoder = dsv41_encoding
    family = "DeepSeek-V4.1"
    fold_inline_system = False

    @classmethod
    def encoder_effort(cls, value: Any) -> str | int:
        if type(value) is int and 1 <= value <= 100:
            return value
        if isinstance(value, str) and value.strip().lower() in _EFFORTS:
            return _EFFORTS[value.strip().lower()]
        raise ChatRenderError(
            f"unsupported reasoning_effort {value!r} for {cls.family}; expected one of {sorted(_EFFORTS)} or an integer in [1, 100]"
        )

    def _encoder_messages(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        if tools:
            # A later system message is a turn of its own, so tools go to the head (deepseek-recipe does the same)
            if not (messages and messages[0].get("role") == "system"):
                messages.insert(0, {"role": "system", "content": ""})
            messages[0]["tools"] = tools
        return messages


def _added_tokens_pattern(tokens: list[str]) -> re.Pattern[str] | None:
    """Matches the longest of ``tokens`` at each position; a trie keeps it fast for the ~1300 DeepSeek added tokens (vLLM's builder)."""
    if not tokens:
        return None
    trie: dict[str, Any] = {}
    for token in tokens:
        node = trie
        for char in token:
            node = node.setdefault(char, {})
        node[""] = {}

    def build(node: dict[str, Any]) -> str:
        branches = [re.escape(char) + build(child) for char, child in node.items() if char]
        if not branches:
            return ""
        if "" in node:
            return f"(?:{'|'.join(branches)})?"
        return branches[0] if len(branches) == 1 else f"(?:{'|'.join(branches)})"

    return re.compile(build(trie))


def _escaper(pattern: re.Pattern[str] | None, edges: tuple[frozenset[str], frozenset[str], int], nonce: str) -> Callable[[str], str]:
    prefix = f"{_ESCAPE_OPEN}{nonce}:"
    heads, tails, longest = edges

    def escape(text: Any) -> Any:
        if pattern is None or not isinstance(text, str):
            return text
        text = pattern.sub(lambda m: f"{prefix}{m.group(0)}{_ESCAPE_CLOSE}", text)
        # The encoders write some fields side by side, so a token's head at the end of one and its tail at the start of the next would join
        n = next((n for n in range(min(longest, len(text)), 0, -1) if text[-n:] in heads), 0)
        if n:
            text = f"{text[:-n]}{prefix}{text[-n:]}{_ESCAPE_CLOSE}"
        n = next((n for n in range(min(longest, len(text)), 0, -1) if text[:n] in tails), 0)
        if n:
            text = f"{prefix}{text[:n]}{_ESCAPE_CLOSE}{text[n:]}"
        return text

    return escape


def _strip_escapes(text: str) -> str:
    return re.sub(f"{_ESCAPE_OPEN}[0-9a-f]{{32}}:|{_ESCAPE_CLOSE}", "", text)


def _escape_deep(value: Any, escape: Callable[[str], str]) -> Any:
    """Every key and string of a JSON-like value escaped."""
    if isinstance(value, dict):
        return {_escape_deep(k, escape): _escape_deep(v, escape) for k, v in value.items()}
    if isinstance(value, list):
        return [_escape_deep(v, escape) for v in value]
    return escape(value) if isinstance(value, str) else value


def _join_system_text(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get("content")
    if message.get("role") == "system" and isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
        return {**message, "content": "\n\n".join(p.get("text") or "" for p in content)}
    return message


def _replace_text(text: Any, old: str, new: str) -> Any:
    return text.replace(old, new) if isinstance(text, str) else text


def _map_message_text(message: dict[str, Any], fn: Callable[[Any], Any]) -> dict[str, Any]:
    message = dict(message)
    content = message.get("content")
    if isinstance(content, list):
        message["content"] = [{**p, "text": fn(p.get("text"))} if isinstance(p, dict) and p.get("type") == "text" else p for p in content]
    elif "content" in message:
        message["content"] = fn(content)
    if "reasoning_content" in message:
        message["reasoning_content"] = fn(message["reasoning_content"])
    return message


def _escape_message(message: dict[str, Any], escape: Callable[[str], str], escape_assistant: Callable[[str], str]) -> dict[str, Any]:
    """Escape the client text of one message: content, reasoning, and tool-call names and arguments (vLLM's V4.1 field set)."""
    text_escape = escape_assistant if message.get("role") == "assistant" else escape
    message = dict(message)
    content = message.get("content")
    if isinstance(content, str):
        message["content"] = text_escape(content)
    elif isinstance(content, list):
        message["content"] = [{**p, "text": text_escape(p.get("text"))} if isinstance(p, dict) and p.get("type") == "text" else p for p in content]
    if isinstance(message.get("reasoning_content"), str):
        message["reasoning_content"] = text_escape(message["reasoning_content"])
    if message.get("tool_calls"):
        calls = []
        for tc in message["tool_calls"]:
            fn = dict(tc["function"])
            fn["name"] = escape(fn.get("name"))
            fn["arguments"] = json.dumps(_escape_deep(json.loads(fn["arguments"]), escape), ensure_ascii=False)
            calls.append({**tc, "function": fn})
        message["tool_calls"] = calls
    return message


def _order_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tool results in the order the encoders' sort_tool_results_by_call_order gives them: by call index, within each run of user and tool messages."""
    out = list(messages)
    order: dict[str, int] = {}
    i = 0
    while i < len(out):
        role = out[i].get("role")
        if role == "assistant" and out[i].get("tool_calls"):
            order = {}
            for idx, tc in enumerate(out[i]["tool_calls"]):
                tc_id = tc.get("id") or (tc.get("function") or {}).get("id", "")
                if tc_id:
                    order[tc_id] = idx
        if role not in ("user", "tool"):
            i += 1
            continue
        end = i
        while end < len(out) and out[end].get("role") in ("user", "tool"):
            end += 1
        slots = [k for k in range(i, end) if out[k].get("role") == "tool"]
        if len(slots) > 1 and order:
            ranked = sorted((out[k] for k in slots), key=lambda m: order.get(m.get("tool_call_id", ""), 0))
            for k, m in zip(slots, ranked):
                out[k] = m
        i = end
    return out


def _dsv4_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """The dsv4 encoder's contract is ``function.arguments`` = JSON-object STRING
    (it json.loads then iterates .items()); a dict (what ``render_messages``
    produces for Jinja templates) trips its bare-except fallback, which wraps the
    whole payload in a bogus parameter literally named ``arguments``. Re-serialize
    here. Copies each tool-call dict: the outer message copy is shallow, so these
    are shared with the caller."""
    rendered = []
    for tc in tool_calls:
        tc = dict(tc)
        fn = dict(tc.get("function") or {})
        if not isinstance(fn.get("name"), str):
            raise ChatRenderError("tool call function.name must be a string")
        fn["arguments"] = _dsv4_arguments_str(fn.get("arguments"))
        tc["function"] = fn
        rendered.append(tc)
    return rendered


def _dsv4_arguments_str(arguments: Any) -> str:
    """Missing/empty means no arguments (vLLM parity); anything else that is not
    a JSON object is rejected -- ValueError becomes a per-request "could not
    encode request" error, never a worker crash -- matching sglang's
    validate-then-400. A non-object would otherwise raise uncaught in the
    encoder's .items() or be wrapped as garbage."""
    if arguments is None or (isinstance(arguments, str) and not arguments.strip()):
        return "{}"
    if isinstance(arguments, dict):
        return json.dumps(arguments, ensure_ascii=False)
    shown = f"{arguments!r:.200}"
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as err:
            raise ChatRenderError(
                f"tool call function.arguments must be valid JSON, got {shown}"
            ) from err
        if isinstance(parsed, dict):
            return arguments
    raise ChatRenderError(f"tool call function.arguments must be a JSON object, got {shown}")


def _attach_tools_to_dsv4_messages(messages: list[dict], tools: list[dict]) -> None:
    for message in messages:
        if message.get("role") == "system":
            message["tools"] = tools
            return
    messages.insert(0, {"role": "system", "content": "", "tools": tools})
