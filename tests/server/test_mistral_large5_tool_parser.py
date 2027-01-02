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


def test_args_without_brace_is_dropped_not_preserved():
    # A segment whose args never close is a truncated call, not content:
    # the complete sibling survives, the fragment does not leak as text.
    result = _parse('[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]get_time[ARGS]')
    assert [c.name for c in result.calls] == ["get_weather"]
    assert "get_time" not in result.normal_text
    assert "[TOOL_CALLS]" not in result.normal_text


def test_truncated_call_returns_empty_content():
    # Only a truncated call and nothing else: no fabricated call, no wire
    # markup in the reply (finish_reason stays length upstream).
    result = _parse('[TOOL_CALLS]get_weather[ARGS]nope')
    assert result.calls == []
    assert result.normal_text == ""


def test_invalid_name_is_dropped_not_forwarded():
    # a quote inside the name can never round-trip through a client; the call
    # must surface as content instead of being forwarded as a broken tool call
    result = _parse('[TOOL_CALLS]get_weather"[ARGS]{"city": "Paris"}')
    assert result.calls == []
    assert 'get_weather"' in result.normal_text


def test_streaming_invalid_name_is_dropped_not_forwarded():
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral_large5")
    calls = []
    for chunk in '[TOOL_CALLS]get_weather"[ARGS]{"city": "Paris"}':
        _, chunk_calls = parser.parse_stream_chunk(chunk)
        calls.extend(chunk_calls)
    assert calls == []


def test_streaming_text_between_calls_is_not_lost():
    # prose between two calls in one chunk must stream as text, not vanish
    # with the first segment (detect_and_parse keeps it in leftovers)
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral_large5")
    wire = (
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"} between '
        '[TOOL_CALLS]get_time[ARGS]{"zone": "UTC"} tail'
    )
    texts = []
    calls = []
    for chunk in wire:
        text, chunk_calls = parser.parse_stream_chunk(chunk)
        texts.append(text)
        calls.extend(chunk_calls)
    # each call streams as a name fragment then an arguments fragment
    assert [c.name for c in calls if c.name] == ["get_weather", "get_time"]
    joined = "".join(texts) + parser.finish_stream()
    assert "between" in joined and "tail" in joined
    # and the non-stream view agrees on both calls and the prose
    result = _parse(wire)
    assert [c.name for c in result.calls] == ["get_weather", "get_time"]
    assert "between" in result.normal_text and "tail" in result.normal_text


def test_streaming_truncated_call_is_dropped_not_leaked():
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral_large5")
    wire = 'Let me check. [TOOL_CALLS]bash[ARGS]{"command": "ls /'
    texts = []
    calls = []
    for chunk in wire:
        text, chunk_calls = parser.parse_stream_chunk(chunk)
        texts.append(text)
        calls.extend(chunk_calls)
    joined = "".join(texts) + parser.finish_stream()
    assert calls == []
    assert "Let me check." in joined
    assert "[TOOL_CALLS]" not in joined and "[ARGS]" not in joined
    # and the non-stream view agrees
    result = _parse(wire)
    assert result.calls == []
    assert "Let me check." in result.normal_text
    assert "[TOOL_CALLS]" not in result.normal_text and "[ARGS]" not in result.normal_text


def test_streaming_complete_then_truncated_keeps_first_call_only():
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral_large5")
    wire = (
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        '[TOOL_CALLS]get_time[ARGS]{"zone": "UT'
    )
    texts = []
    calls = []
    for chunk in wire:
        text, chunk_calls = parser.parse_stream_chunk(chunk)
        texts.append(text)
        calls.extend(chunk_calls)
    assert [c.name for c in calls if c.name] == ["get_weather"]
    joined = "".join(texts) + parser.finish_stream()
    assert "[TOOL_CALLS]" not in joined and "[ARGS]" not in joined
    result = _parse(wire)
    assert [c.name for c in result.calls] == ["get_weather"]
    assert "[TOOL_CALLS]" not in result.normal_text


def test_streaming_bad_args_are_visible_and_do_not_stick():
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral_large5")
    wire = 'Let me check. [TOOL_CALLS]get_weather[ARGS]{"city": "Paris"]} Done.'
    texts = []
    calls = []
    for chunk in wire:
        text, chunk_calls = parser.parse_stream_chunk(chunk)
        texts.append(text)
        calls.extend(chunk_calls)
    assert calls == []
    assert parser.detector._buffer == ""
    assert "get_weather[ARGS]" in "".join(texts) + parser.finish_stream()
    assert "Done." in "".join(texts) + parser.finish_stream()


def test_bare_call_without_opener_parses_non_stream():
    # grammar off, so the model skipped [TOOL_CALLS]: a bare name[ARGS]
    # call is still a call, not normal text
    result = _parse('Let me check. get_weather[ARGS]{"city": "Paris"}')
    assert len(result.calls) == 1 and result.calls[0].name == "get_weather"
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}
    assert "Let me check." in result.normal_text
    assert "[ARGS]" not in result.normal_text


def test_bare_truncated_call_is_dropped_non_stream():
    result = _parse('get_weather[ARGS]{"city: "Par')
    assert result.calls == []
    assert "[ARGS]" not in result.normal_text


def test_streaming_bare_call_parses_and_holds_until_args_close():
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral_large5")
    wire = 'Checking. get_weather[ARGS]{"city": "Paris"} Done.'
    texts = []
    calls = []
    for chunk in wire:
        text, chunk_calls = parser.parse_stream_chunk(chunk)
        texts.append(text)
        calls.extend(chunk_calls)
    assert [c.name for c in calls if c.name] == ["get_weather"]
    assert json.loads(calls[-1].parameters) == {"city": "Paris"}
    joined = "".join(texts) + parser.finish_stream()
    assert "Checking." in joined and "Done." in joined
    assert "[ARGS]" not in joined


def test_streaming_bare_truncated_call_is_dropped_not_leaked():
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral_large5")
    wire = 'get_weather[ARGS]{"city: "Par'
    texts = []
    calls = []
    for chunk in wire:
        text, chunk_calls = parser.parse_stream_chunk(chunk)
        texts.append(text)
        calls.extend(chunk_calls)
    assert calls == []
    joined = "".join(texts) + parser.finish_stream()
    assert "[ARGS]" not in joined and "get_weather" not in joined
    assert parser.detector._buffer == ""


def test_bare_marker_in_prose_stays_text():
    # no valid tool name before the marker: ordinary text, not a call
    result = _parse("See the [ARGS] section for details.")
    assert result.calls == []
    assert "[ARGS]" in result.normal_text
