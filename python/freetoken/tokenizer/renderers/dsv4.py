from __future__ import annotations

import importlib.util
import json
import os
from types import ModuleType
from typing import Any

from transformers import PreTrainedTokenizerBase

from ..effort import resolve_thinking_mode
from .base import ChatRenderer, join_text_parts


def load_dsv4_encoder(tokenizer: PreTrainedTokenizerBase, *, force: bool = False) -> ModuleType | None:
    """The checkpoint's DeepSeek-V4 encoder module; unless ``force``, only when it ships no chat template."""
    if not force and getattr(tokenizer, "chat_template", None):
        return None
    model_path = getattr(tokenizer, "name_or_path", None) or getattr(tokenizer, "_name_or_path", "")
    if not model_path:
        return None
    # DeepSeek-V4 ships encoding/encoding_dsv4.py, V4.1 encoding/encoding.py; same encode_messages contract
    encoder_path = next(
        (p for p in (os.path.join(str(model_path), "encoding", name) for name in ("encoding_dsv4.py", "encoding.py")) if os.path.isfile(p)),
        None,
    )
    if encoder_path is None:
        return None
    spec = importlib.util.spec_from_file_location("encoding_dsv4", encoder_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "encode_messages"):
        return None
    return module


class Dsv4Renderer(ChatRenderer):
    """Renders with the ``encode_messages`` module a DeepSeek-V4 checkpoint ships instead of a chat template."""

    add_special_tokens = True

    def __init__(self, tokenizer: PreTrainedTokenizerBase, encoder: ModuleType) -> None:
        super().__init__(tokenizer)
        self.encoder = encoder

    def render_text(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any],
        *, images: list[bytes] | None = None,
    ) -> str:
        rendered_messages = [dict(message) for message in join_text_parts(messages)]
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
        if tools:
            _attach_tools_to_dsv4_messages(rendered_messages, tools)

        # No effort filtering here: the caller sanitized already, and the probe
        # needs raw values to reach the encoder's own validation.
        return self.encoder.encode_messages(
            rendered_messages,
            thinking_mode=resolve_thinking_mode(chat_template_kwargs, tools),
            reasoning_effort=chat_template_kwargs.get("reasoning_effort"),
        )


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
            raise ValueError(
                f"tool call function.arguments must be valid JSON, got {shown}"
            ) from err
        if isinstance(parsed, dict):
            return arguments
    raise ValueError(f"tool call function.arguments must be a JSON object, got {shown}")


def _attach_tools_to_dsv4_messages(messages: list[dict], tools: list[dict]) -> None:
    for message in messages:
        if message.get("role") == "system":
            message["tools"] = tools
            return
    messages.insert(0, {"role": "system", "content": "", "tools": tools})
