from __future__ import annotations

import json

from freetoken.server.function_call_parser import FunctionCallParser

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}},
        },
    },
]


def _parse(text):
    return FunctionCallParser(TOOLS, tool_call_parser="mistral_large5").parse_non_stream(text)


def test_basic_and_parallel_calls():
    result = _parse(
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        '[TOOL_CALLS]get_time[ARGS]{"zone": "UTC"}'
    )
    assert result.normal_text == ""
    assert [c.name for c in result.calls] == ["get_weather", "get_time"]
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}


def test_name_flowing_straight_into_args_object():
    result = _parse('[TOOL_CALLS]get_weather{"city": "Oslo"}')
    assert len(result.calls) == 1 and result.calls[0].name == "get_weather"


def test_call_id_suffix_is_stripped_from_name():
    result = _parse('[TOOL_CALLS]get_weather[CALL_ID]abc123[ARGS]{"city": "Paris"}')
    assert len(result.calls) == 1
    assert result.calls[0].name == "get_weather"
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}


def test_leading_and_trailing_prose_survive():
    result = _parse('Let me check. [TOOL_CALLS]get_weather[ARGS]{"city": "Paris"} Done.')
    assert len(result.calls) == 1
    assert "Let me check." in result.normal_text
    assert "Done." in result.normal_text


def test_bad_args_do_not_sink_sibling_call():
    result = _parse(
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        '[TOOL_CALLS]get_time[ARGS]{not json}'
    )
    assert [c.name for c in result.calls] == ["get_weather"]
    # the failed attempt stays visible as content instead of vanishing
    assert "get_time" in result.normal_text


def test_args_without_brace_is_preserved():
    result = _parse('[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]get_time[ARGS]')
    assert [c.name for c in result.calls] == ["get_weather"]
    assert "get_time" in result.normal_text


def test_all_bad_returns_raw_text():
    result = _parse('[TOOL_CALLS]get_weather[ARGS]nope')
    assert result.calls == []
    assert "[TOOL_CALLS]" in result.normal_text
