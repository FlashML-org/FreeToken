"""Jinja-free rendering of the Mistral chat grammar (the Lark grammar
``GrammarFactory`` builds with Jinja templates), for xgrammar compilation.

Only the two variants the factory can select are rendered: ``think`` when the
tokenizer is v13+ with ``[THINK]``/``[/THINK]`` tokens, else ``base``. Special
tokens are written as ``<[id]>`` and JSON schemas as ``%json <schema>``, both
of which xgrammar's ``compile_lark`` accepts directly (verified against the
official templates). Tools are the OpenAI wire dicts; ``strict`` is honored
when present, matching the factory's strict/non-strict split.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any

_EMPTY_OBJECT = {"type": "object", "properties": {}, "additionalProperties": False}
# GrammarFactory's get_schema: json_object, and json_schema without strict,
# both fall back to any JSON object or array.
_JSON_OBJECT_OR_ARRAY = {"anyOf": [{"type": "object"}, {"type": "array"}]}


def _special(special_token_id: Callable[[str], int | None], name: str) -> str:
    token_id = special_token_id(name)
    if token_id is None:
        raise ValueError(f"tokenizer has no special token {name!r}")
    return f"<[{token_id}]>"


def _is_named(choice: Any) -> bool:
    return isinstance(choice, Mapping) and choice.get("type") == "function"


def _mode_from_choice(choice: Any) -> str:
    if choice == "auto" or choice is None:
        return "auto"
    if choice == "none":
        return "none"
    if choice in ("required", "any"):
        return "required"
    raise ValueError(f"unknown tool_choice: {choice!r}")


def _extract_json_schema(response_format: Mapping[str, Any]) -> dict[str, Any]:
    fmt = response_format.get("type")
    if fmt == "json_object":
        return _JSON_OBJECT_OR_ARRAY
    if fmt == "json_schema":
        json_schema = response_format.get("json_schema") or {}
        if not json_schema.get("strict", False):
            # grammar rendering only (model settings keeps the schema): a
            # non-strict schema is not enforceable, so fall back like
            # GrammarFactory.get_schema does
            return _JSON_OBJECT_OR_ARRAY
        schema = json_schema.get("schema")
        if not isinstance(schema, dict):
            raise ValueError("response_format json_schema needs a 'json_schema.schema' dict")
        return schema
    raise ValueError(f"unsupported response_format type: {fmt!r}")


def _resolve(
    tools: list[dict[str, Any]] | None,
    tool_choice: Any,
    response_format: dict[str, Any] | None,
) -> tuple[str | None, list[dict[str, Any]] | None, dict[str, Any] | None, bool, bool]:
    """(mode, tools, json_schema, json_only, force_tool_names); tools None = no fcalls.

    Mirrors GrammarFactory's _text_grammar_spec / _json_grammar_spec.
    """
    if response_format is not None and response_format.get("type") not in (None, "text"):
        # text (or a typeless format) is plain text: fall through to the
        # tool logic so tools still constrain instead of going unconstrained
        schema = _extract_json_schema(response_format)
        if tools and tool_choice not in (None, "auto", "none"):
            raise ValueError("json_schema/json_object cannot be combined with tool_choice other than auto/none")
        if tools and tool_choice != "none":
            return "auto", tools, schema, False, False
        return "none", None, schema, True, False
    if not tools:
        if tool_choice is None or tool_choice == "auto":
            return None, None, None, False, False  # unconstrained text
        if tool_choice == "none":
            return "none", None, None, False, False
        raise ValueError("tool_choice required/any or a named tool without tools")
    if _is_named(tool_choice):
        # GrammarFactory pins a named choice to that one tool; filter here so
        # an unfiltered template-visible list cannot re-admit the others.
        name = tool_choice.get("function", {}).get("name")
        selected = [t for t in tools if (t.get("function") or {}).get("name") == name]
        if not selected:
            raise ValueError(f"tool_choice names a tool that is not available: {name!r}")
        return "required", selected, None, False, True
    return _mode_from_choice(tool_choice), tools, None, False, False


def _tool_name(fn: Mapping[str, Any]) -> str:
    # OpenAI's tool-name class; anything else would be forced by the grammar
    # and then dropped by the function-call parser
    name = fn.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError(f"invalid tool name: {name!r}")
    return json.dumps(name)


def _tool_call_grammar(
    tools: list[dict[str, Any]] | None,
    mode: str,
    force_tool_names: bool,
    parallel: bool,
    special_token_id: Callable[[str], int | None],
) -> str:
    if mode == "none" or not tools:
        return ""
    if not any((t.get("function") or {}).get("strict") for t in tools):
        if force_tool_names:
            # GrammarFactory: one entry, the names as a union, arguments
            # unconstrained -- a non-strict tool's parameters are not a schema.
            names = " | ".join(_tool_name(t["function"]) for t in tools)
            if len(tools) > 1:
                names = f"({names})"
            entries = [(names, '{"type":"object"}')]
        else:
            # Mistral's factory uses /.+/ here, but that lets the model emit
            # names like read" that clients reject; restrict to OpenAI's name class
            entries = [("/[a-zA-Z0-9_-]+/", '{"type":"object"}')]
    else:
        # At least one strict tool: every tool gets a literal-name entry,
        # strict ones with their parameters, non-strict ones with any object.
        entries = []
        for tool in tools:
            fn = tool["function"]
            params = (fn.get("parameters") or _EMPTY_OBJECT) if fn.get("strict") else {"type": "object"}
            entries.append((_tool_name(fn), json.dumps(params, separators=(",", ":"))))
    calls = " | ".join(
        f"{_special(special_token_id, '[TOOL_CALLS]')} SAFE_WS? {name} "
        f"{_special(special_token_id, '[ARGS]')} SAFE_WS? %json {args} SAFE_WS?"
        for name, args in entries
    )
    if parallel or len(entries) > 1:
        calls = f"({calls})"
    if parallel:
        calls += "+"
    return calls


def _base_grammar(mode: str, fcall: str, json_schema: dict[str, Any] | None, json_only: bool) -> str:
    if json_only:
        return f"start: SAFE_WS? %json {json.dumps(json_schema, separators=(',', ':'))}\n"
    body = {"auto": "content | (precall? fcalls)", "required": "fcalls", "none": "content"}[mode]
    lines = [f"start: body | SAFE_WS? %json {json.dumps(json_schema, separators=(',', ':'))}"
             if json_schema is not None else "start: body"]
    if fcall:
        lines += [f"body: {body}", f"fcalls: precall? {fcall}", r"precall: /[^[]+/"]
    else:
        lines.append(f"body: {body}")
    # a single regex, not a group repeated with +: xgrammar's accept_token is
    # O(history) per call on the nested loop, so decode slows as output grows
    lines += ["content: /(.|\\n)+/", "SAFE_WS: /[ \\t\\r\\n]{1,8}/"]
    return "\n".join(lines) + "\n"


def _think_grammar(
    mode: str,
    fcall: str,
    json_schema: dict[str, Any] | None,
    json_only: bool,
    think_with_json: bool,
    special_token_id: Callable[[str], int | None],
) -> str:
    begin = _special(special_token_id, "[THINK]")
    end = _special(special_token_id, "[/THINK]")
    schema = json.dumps(json_schema, separators=(",", ":"))
    json_grammar = f"think? SAFE_WS? %json {schema}" if think_with_json else "SAFE_WS? %json"
    if json_only:
        start = f"start: {json_grammar}"
    elif json_schema is not None:
        start = f"start: body | {json_grammar}"
    else:
        start = "start: body"
    body = {"auto": "think? (content | fcalls)", "required": "think? fcalls", "none": "think? content"}[mode]
    lines = [start, f"body: {body}"]
    if fcall:
        # Pre-call text must never swallow [TOOL_CALLS] as regex text: with a
        # plain `content` prefix the mask stays unconstrained and a required
        # call can be deferred forever. A `precall` token with no '[' forces
        # the call path (free text still flows through `content` in auto).
        if json_schema is not None and not json_only:
            lines.append(f"fcalls: pretool_content? {fcall}")
            # flattened from the factory's repeated alternation: same language,
            # one regex, no nested + loop (accept_token is O(history) per call)
            lines.append(r"pretool_content: /([ \t\r\n]+|[ \t\r\n]*[^{\[\s](.|\n)*)/")
        else:
            lines.append(f"fcalls: precall? {fcall}")
            lines.append(r"precall: /[^[]+/")
    lines.append(f"think: {begin} think_content {end}")
    # xgrammar regexes match special tokens by text, so a plain `content`
    # inside think would swallow [/THINK] as text and the block would never
    # close (the mask stays unconstrained for the whole think). Forbid a
    # leading '[' on every content token: [/THINK] is then the only exit
    # and no special token can be consumed as think text. A lone `+` loop
    # keeps the rule closable -- an optional second segment traps the DFA
    # in the content loop instead.
    lines.append(r"think_content: /[^[]+/")
    lines += [r"content: /(.|\n)+/", r"SAFE_WS: /[ \t\r\n]{1,8}/"]
    return "\n".join(lines) + "\n"


def build_mistral_grammar(
    *,
    special_token_id: Callable[[str], int | None],
    version_num: int,
    supports_model_settings: bool,
    tools: list[dict[str, Any]] | None,
    tool_choice: Any = None,
    response_format: dict[str, Any] | None = None,
    parallel_tool_calls: bool = True,
) -> str | None:
    """The Lark grammar for a chat request, or None when unconstrained text.

    ``tools`` are the template-visible OpenAI tool dicts (already filtered for a
    named tool_choice, as the chat template sees them).
    """
    mode, tools, json_schema, json_only, force_tool_names = _resolve(
        tools, tool_choice, response_format
    )
    if mode is None:
        return None
    if json_schema is not None and tools and not json_only and mode == "auto":
        mode = "required"  # json + tools in auto mode: the factory promotes to required
    fcall = _tool_call_grammar(tools, mode, force_tool_names, parallel_tool_calls, special_token_id)
    if version_num >= 13 and special_token_id("[THINK]") is not None and special_token_id("[/THINK]") is not None:
        return _think_grammar(mode, fcall, json_schema, json_only, supports_model_settings, special_token_id)
    return _base_grammar(mode, fcall, json_schema, json_only)
