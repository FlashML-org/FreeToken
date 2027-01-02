from __future__ import annotations

import pytest

from freetoken.models.mistral_large5.grammar import build_mistral_grammar

_IDS = {
    "[TOOL_CALLS]": 9,
    "[ARGS]": 32,
    "[THINK]": 34,
    "[/THINK]": 35,
}


def special(name: str) -> int | None:
    return _IDS.get(name)


def build(**kwargs):
    return build_mistral_grammar(
        special_token_id=special,
        version_num=kwargs.pop("version_num", 15),
        supports_model_settings=kwargs.pop("supports_model_settings", True),
        **kwargs,
    )


def _tool(name: str, **function) -> dict:
    return {"type": "function", "function": {"name": name, **function}}


def test_text_without_tools_is_unconstrained():
    assert build(tools=None) is None
    assert build(tools=None, tool_choice="auto") is None


def test_required_without_tools_raises():
    with pytest.raises(ValueError, match="without tools"):
        build(tools=None, tool_choice="required")


def test_auto_tools_non_strict_uses_any_name_and_object_args():
    grammar = build(tools=[_tool("get_weather"), _tool("get_time")])
    assert "start: body" in grammar
    assert "body: think? (content | fcalls)" in grammar
    # names are restricted to the OpenAI class: /.+/ let the model emit read"
    assert "(<[9]> SAFE_WS? /[a-zA-Z0-9_-]+/ <[32]> SAFE_WS? %json {\"type\":\"object\"} SAFE_WS?)+" in grammar
    assert "/.+/" not in grammar
    # think_content forbids a leading '[' so [/THINK] cannot be swallowed as text
    assert "think: <[34]> think_content <[35]>" in grammar
    assert "think_content: /[^[]+/" in grammar


def test_named_choice_forces_tool_names():
    grammar = build(
        tools=[_tool("get_weather")],
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
    )
    assert "body: think? fcalls" in grammar
    assert '"get_weather"' in grammar
    assert "/.+/" not in grammar


def test_strict_tools_use_their_parameters():
    params = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    grammar = build(tools=[_tool("get_weather", strict=True, parameters=params)])
    assert '%json {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}' in grammar
    assert 'SAFE_WS? "get_weather" <[32]>' in grammar


def test_none_mode_is_content_only():
    grammar = build(tools=[_tool("get_weather")], tool_choice="none")
    assert "body: think? content" in grammar
    assert "fcalls" not in grammar


def test_json_object_only():
    # GrammarFactory: json_object constrains to any JSON object or array
    grammar = build(
        tools=None, response_format={"type": "json_object"}, parallel_tool_calls=False
    )
    assert grammar.startswith(
        'start: think? SAFE_WS? %json {"anyOf":[{"type":"object"},{"type":"array"}]}'
    )
    assert "fcalls" not in grammar


def test_text_format_with_tools_still_constrains_tools():
    # text is plain text: the tool logic applies, not the JSON path. The
    # %json in fcalls is the tool arguments schema, not a response constraint.
    grammar = build(tools=[_tool("get_weather")], response_format={"type": "text"})
    assert "fcalls" in grammar
    assert "start: body" in grammar
    assert build(tools=None, response_format={"type": "text"}) is None


def test_non_strict_json_schema_falls_back_to_object_or_array():
    grammar = build(
        tools=None,
        response_format={
            "type": "json_schema",
            "json_schema": {"strict": False, "schema": {"type": "object", "properties": {"x": {}}}},
        },
    )
    assert '"anyOf":[{"type":"object"},{"type":"array"}]' in grammar
    assert '"properties"' not in grammar


def test_strict_json_schema_keeps_its_schema():
    grammar = build(
        tools=None,
        response_format={
            "type": "json_schema",
            "json_schema": {"strict": True, "schema": {"type": "object", "properties": {"x": {}}}},
        },
    )
    assert '"properties":{"x":{}}' in grammar


def test_json_format_with_required_tool_choice_raises():
    with pytest.raises(ValueError, match="tool_choice"):
        build(
            tools=[_tool("get_weather")],
            tool_choice="required",
            response_format={"type": "json_object"},
        )


def test_json_schema_with_tools_promotes_auto_to_required():
    grammar = build(
        tools=[_tool("get_weather")],
        response_format={"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
    )
    assert "body: think? fcalls" in grammar
    # non-strict json_schema falls back to anyOf object/array (GrammarFactory)
    assert 'start: body | think? SAFE_WS? %json {"anyOf":[{"type":"object"},{"type":"array"}]}' in grammar


def test_base_variant_before_v13():
    grammar = build(tools=[_tool("get_weather")], version_num=12)
    assert "body: content | (precall? fcalls)" in grammar
    assert "precall: /[^[]+/" in grammar
    assert "[THINK]" not in grammar and "<[34]>" not in grammar


def test_missing_think_token_falls_back_to_base():
    def no_think(name: str) -> int | None:
        return _IDS.get(name) if "THINK" not in name else None

    grammar = build_mistral_grammar(
        special_token_id=no_think, version_num=15, supports_model_settings=True,
        tools=[_tool("get_weather")],
    )
    assert "body: content | (precall? fcalls)" in grammar


def test_missing_tool_calls_token_raises():
    def no_calls(name: str) -> int | None:
        return None if name == "[TOOL_CALLS]" else _IDS.get(name)

    with pytest.raises(ValueError, match="\\[TOOL_CALLS\\]"):
        build_mistral_grammar(
            special_token_id=no_calls, version_num=15, supports_model_settings=True,
            tools=[_tool("get_weather")],
        )
