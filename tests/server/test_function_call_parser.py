from __future__ import annotations

import json

import pytest

from freetoken.server.function_call_parser import FunctionCallParser, SUPPORTED_TOOL_CALL_PARSERS


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
]

OPENCODE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {"filePath": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
            },
        },
    },
]


@pytest.mark.parametrize("parser_name", SUPPORTED_TOOL_CALL_PARSERS)
def test_supported_parser_names_instantiate(parser_name):
    parser = FunctionCallParser(TOOLS, tool_call_parser=parser_name)

    result = parser.parse_non_stream("plain text")

    assert result.normal_text == "plain text"
    assert result.calls == []


def test_mistral_parser_accepts_tool_calls_tag():
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral")

    result = parser.parse_non_stream(
        '[TOOL_CALLS] [{"name":"get_weather","arguments":{"city":"Paris"}}]'
    )

    assert result.normal_text == ""
    assert len(result.calls) == 1
    assert result.calls[0].name == "get_weather"
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}


@pytest.mark.parametrize(
    ("parser_name", "text"),
    [
        (
            "mistral",
            '[TOOL_CALLS] [{"name":"get_weather","arguments":{"city":"Paris"}}]',
        ),
        (
            "qwen25",
            '<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>',
        ),
        (
            "llama3",
            '<|python_tag|>{"name":"get_weather","arguments":{"city":"Paris"}}',
        ),
    ],
)
def test_base_json_parsers_use_declared_tool_index(parser_name, text):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "other_tool",
                "parameters": {"type": "object"},
            },
        },
        TOOLS[0],
    ]
    parser = FunctionCallParser(tools, tool_call_parser=parser_name)

    result = parser.parse_non_stream(text)

    assert len(result.calls) == 1
    assert result.calls[0].name == "get_weather"
    assert result.calls[0].tool_index == 1


def test_base_json_parsers_forward_unknown_tools_by_default():
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral")

    result = parser.parse_non_stream(
        '[TOOL_CALLS] [{"name":"not_declared","arguments":{"city":"Paris"}}]'
    )

    assert len(result.calls) == 1
    assert result.calls[0].tool_index == -1
    assert result.calls[0].name == "not_declared"
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}


@pytest.mark.parametrize(
    "text",
    [
        '<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>',
    ],
)
def test_parser_accepts_common_tagged_tool_call_shapes(text):
    parser = FunctionCallParser(TOOLS, tool_call_parser="qwen25")

    result = parser.parse_non_stream(text)

    assert len(result.calls) == 1
    assert result.calls[0].name == "get_weather"
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}


def test_gemma4_parser_accepts_compact_tool_call_shape():
    parser = FunctionCallParser(TOOLS, tool_call_parser="gemma4")

    result = parser.parse_non_stream('<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>')

    assert len(result.calls) == 1
    assert result.calls[0].name == "get_weather"
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}


def test_gemma4_parser_accepts_namespaced_tool_name():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "superpowers:using_superpowers",
                "parameters": {"type": "object"},
            },
        }
    ]
    parser = FunctionCallParser(tools, tool_call_parser="gemma4")

    result = parser.parse_non_stream(
        "<|tool_call>call:superpowers:using_superpowers{}<tool_call|>"
    )

    assert result.normal_text == ""
    assert len(result.calls) == 1
    assert result.calls[0].name == "superpowers:using_superpowers"
    assert json.loads(result.calls[0].parameters) == {}


def test_gemma4_parser_forwards_namespaced_skill_without_declared_tool():
    parser = FunctionCallParser(TOOLS, tool_call_parser="gemma4")

    result = parser.parse_non_stream(
        "<|tool_call>call:superpowers:using_superpowers{}<tool_call|>"
    )

    assert result.normal_text == ""
    assert len(result.calls) == 1
    assert result.calls[0].name == "superpowers:using_superpowers"
    assert json.loads(result.calls[0].parameters) == {}


def test_gpt_oss_parser_accepts_namespaced_tool_name():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "superpowers:using_superpowers",
                "parameters": {"type": "object"},
            },
        }
    ]
    parser = FunctionCallParser(tools, tool_call_parser="gpt_oss")

    result = parser.parse_non_stream(
        "<|start|>assistant<|channel|>commentary "
        "to=functions.superpowers:using_superpowers <|constrain|>json<|message|>{}<|end|>"
    )

    assert result.normal_text == ""
    assert len(result.calls) == 1
    assert result.calls[0].name == "superpowers:using_superpowers"
    assert json.loads(result.calls[0].parameters) == {}


@pytest.mark.parametrize(
    ("parser_name", "text", "expected_name", "expected_args"),
    [
        (
            "qwen3_coder",
            "<tool_call><function=read><parameter=filePath>/tmp/test_calc.py</parameter></function></tool_call>",
            "read",
            {"filePath": "/tmp/test_calc.py"},
        ),
        (
            "glm47",
            "<tool_call>read<arg_key>filePath</arg_key><arg_value>/tmp/test_calc.py</arg_value></tool_call>",
            "read",
            {"filePath": "/tmp/test_calc.py"},
        ),
        (
            "minimax",
            "<minimax:tool_call><invoke name=\"read\"><parameter name=\"filePath\">"
            "/tmp/test_calc.py</parameter></invoke></minimax:tool_call>",
            "read",
            {"filePath": "/tmp/test_calc.py"},
        ),
        (
            "gpt_oss",
            "<|channel|>analysis<|message|>Need files.<|end|><|start|>assistant"
            "<|channel|>commentary to=functions.glob <|constrain|>json<|message|>"
            "{\"pattern\":\"**/*.py\",\"path\":\"/tmp/ws\"}",
            "glob",
            {"pattern": "**/*.py", "path": "/tmp/ws"},
        ),
        (
            "deepseekv32",
            "<｜DSML｜function_calls><｜DSML｜invoke name=\"read\">"
            "<｜DSML｜parameter name=\"filePath\" string=\"true\">/tmp/test_calc.py</｜DSML｜parameter>"
            "</｜DSML｜invoke></｜DSML｜function_calls>",
            "read",
            {"filePath": "/tmp/test_calc.py"},
        ),
        (
            "deepseekv32",
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"read\">"
            "<｜DSML｜parameter name=\"filePath\">/tmp/test_calc.py</｜DSML｜parameter>"
            "</｜DSML｜invoke></｜DSML｜tool_calls>",
            "read",
            {"filePath": "/tmp/test_calc.py"},
        ),
    ],
)
def test_parser_accepts_family_specific_tool_call_shapes(
    parser_name, text, expected_name, expected_args
):
    parser = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser=parser_name)

    result = parser.parse_non_stream(text)

    assert result.normal_text in ("", "Need files.")
    assert len(result.calls) == 1
    assert result.calls[0].name == expected_name
    assert json.loads(result.calls[0].parameters) == expected_args


# --------------------------------------------------------------------------- #
# Streaming incremental parsing (parse_stream_chunk)
# --------------------------------------------------------------------------- #
def _feed(parser, chunks):
    """Feed chunks through the streaming parser; return (per-chunk normal texts, calls)."""
    texts, calls = [], []
    for chunk in chunks:
        normal, chunk_calls = parser.parse_stream_chunk(chunk)
        texts.append(normal)
        calls.extend(chunk_calls)
    return texts, calls


@pytest.mark.parametrize("parser_name", ["qwen25", "glm47", "gemma4", "minimax", "deepseekv32", "qwen3_coder"])
def test_streaming_plain_text_releases_per_chunk(parser_name):
    # A pure-text response must stream out chunk by chunk, not buffer to the end.
    parser = FunctionCallParser(TOOLS, tool_call_parser=parser_name)
    texts, calls = _feed(parser, ["Hello ", "world."])
    assert texts == ["Hello ", "world."]
    assert calls == []
    assert parser.finish_stream() == ""


def test_streaming_partial_tag_holdback_then_release():
    # Text held back as a suspected tag prefix must be released once disambiguated.
    parser = FunctionCallParser(TOOLS, tool_call_parser="qwen25")
    texts, _ = _feed(parser, ["Hi <", "there"])
    assert "".join(texts) + parser.finish_stream() == "Hi <there"


def test_dsv32_streaming_partial_prefix_not_dropped():
    # Regression: the non-tool branch used to clear the whole buffer but return only
    # the newest chunk, dropping text held back as a suspected partial bot_token.
    parser = FunctionCallParser(TOOLS, tool_call_parser="deepseekv32")
    texts, calls = _feed(parser, ["a<", "b"])
    assert "".join(texts) + parser.finish_stream() == "a<b"
    assert calls == []


def test_streaming_finish_stream_releases_held_tail():
    parser = FunctionCallParser(TOOLS, tool_call_parser="qwen25")
    texts, calls = _feed(parser, ["text <tool"])
    assert calls == []
    assert "".join(texts) + parser.finish_stream() == "text <tool"


def test_dsv32_streaming_multi_param_args_prefix_stable():
    # The DSML streaming state machine emits prefix-stable fragments (vLLM-style):
    # '{"key":"' at parameter open, escaped value chars, '"' at close, '}' at
    # invoke close — concatenation IS the final arguments JSON.
    parser = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="deepseekv32")
    assert parser.args_fragments_prefix_stable() is True
    block = (
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="glob">\n'
        '<｜DSML｜parameter name="pattern" string="true">*.py</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="path" string="true">/src</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls>"
    )
    chunks = [block[i : i + 7] for i in range(0, len(block), 7)]
    _, calls = _feed(parser, chunks)
    named = [c for c in calls if c.name]
    assert len(named) == 1 and named[0].name == "glob"
    joined = "".join(c.parameters for c in calls if c.name is None)
    assert json.loads(joined) == {"pattern": "*.py", "path": "/src"}
    # multiple argument fragments streamed mid-call, not one blob at close
    assert sum(1 for c in calls if c.name is None) >= 4
    # detector parse state agrees (used as the truncation fallback)
    assert json.loads(parser.unstreamed_arguments(named[0].tool_index)) == {
        "pattern": "*.py",
        "path": "/src",
    }


V41_BLOCK = (
    "<｜DSML｜ calls>\n"
    '<｜DSML｜ invoke name="glob">\n'
    '<｜DSML｜ parameter name="pattern" string="true">*.py</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="path" string="true">/src</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>"
)


def test_dsv41_dsml_tags_lead_with_a_space():
    """DeepSeek-V4.1 leads every DSML tag name with a space (its encoder's ``<｜DSML｜ calls>``):
    the V3.2 detector sees no tool call there, the V4.1 one parses it whole and streamed."""
    text = "Let me look.\n\n" + V41_BLOCK
    assert not FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="deepseekv32").has_tool_call(text)
    parser = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="deepseekv41")
    assert parser.has_tool_call(text)
    result = parser.parse_non_stream(text)
    assert result.normal_text == "Let me look."
    assert [(c.name, json.loads(c.parameters)) for c in result.calls] == [("glob", {"pattern": "*.py", "path": "/src"})]

    streamed = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="deepseekv41")
    texts, calls = _feed(streamed, [text[i : i + 5] for i in range(0, len(text), 5)])
    assert "".join(texts).strip() + streamed.finish_stream() == "Let me look."
    assert [c.name for c in calls if c.name] == ["glob"]
    assert json.loads("".join(c.parameters for c in calls if c.name is None)) == {"pattern": "*.py", "path": "/src"}


def test_streaming_support_flags():
    # Every registered detector is incremental-safe (buffered fallback remains as
    # the escape hatch for future formats, exercised via monkeypatch in
    # test_streaming_model_matrix.py::test_non_streaming_detector_falls_back_to_buffered_parse).
    for name in SUPPORTED_TOOL_CALL_PARSERS:
        assert FunctionCallParser(TOOLS, tool_call_parser=name).supports_streaming() is True


QWEN4_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string"},
                    "count": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "verbose": {"type": "boolean"},
                    "options": {"type": "object"},
                    "tags": {"type": "array"},
                    "maybe": {"type": ["integer", "null"]},
                },
            },
        },
    },
    TOOLS[0],
]

QWEN4_BLOCK = (
    "<tool_call>\n<function=read>\n"
    "<parameter=filePath>\n/tmp/test_calc.py\n</parameter>\n"
    "</function>\n</tool_call>"
)


def test_qwen4_parser_ignores_bare_function_tag():
    # A bare <function=> is reasoning text until the <tool_call> envelope opens;
    # qwen3_coder (and the old qwen4 fallback) would false-trigger a call here.
    text = "Let me run <function=read> on it."
    parser = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="qwen4")
    assert parser.has_tool_call(text) is False
    result = parser.parse_non_stream(text)
    assert result.normal_text == text
    assert result.calls == []


def test_qwen4_parser_accepts_envelope_call():
    parser = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="qwen4")
    text = "Let me check the files. " + QWEN4_BLOCK
    assert parser.has_tool_call(text) is True
    result = parser.parse_non_stream(text)
    assert result.normal_text == "Let me check the files. "
    assert len(result.calls) == 1
    assert result.calls[0].name == "read"
    assert json.loads(result.calls[0].parameters) == {"filePath": "/tmp/test_calc.py"}


@pytest.mark.parametrize(
    ("schema", "raw", "expected"),
    [
        pytest.param({"type": "string"}, "75001", "75001", id="string-keeps-digits"),
        pytest.param({"type": "integer"}, "75001", 75001, id="integer-converts"),
        pytest.param(None, "75001", 75001, id="undeclared-parses-json"),
        pytest.param({"type": "number"}, "3.0", 3.0, id="number-keeps-float"),
        pytest.param({"type": "integer"}, "3.0", 3, id="integer-float-to-int"),
        pytest.param({"type": "string"}, "null", "null", id="string-keeps-null"),
        pytest.param(None, "null", None, id="undeclared-null"),
        pytest.param({"type": "integer"}, "null", "null", id="integer-rejects-null"),
        pytest.param(None, "yes", "yes", id="undeclared-word-stays-string"),
        pytest.param({"type": "boolean"}, "true", True, id="boolean-true"),
        pytest.param({"type": "boolean"}, "True", "True", id="boolean-rejects-capitalized"),
        pytest.param({"type": "object"}, '{"a": 1}', {"a": 1}, id="object-parses"),
        pytest.param({"type": "object"}, "nope", "nope", id="object-keeps-raw"),
        pytest.param({"type": "array"}, "[1, 2]", [1, 2], id="array-parses"),
        pytest.param({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "5", 5, id="anyof-first-non-null"),
    ],
)
def test_qwen4_param_decoding_table(schema, raw, expected):
    """Checkpoint semantics (``qwen4_detector._decode_value``): decode by schema
    type, else JSON-when-it-parses; failed conversions keep the raw text."""
    from freetoken.server.function_call_parser import _qwen4_decode_value

    assert _qwen4_decode_value(raw, schema) == expected


def test_qwen4_param_decoding_end_to_end():
    parser = FunctionCallParser(QWEN4_TOOLS, tool_call_parser="qwen4")
    text = (
        "<tool_call>\n<function=read>\n"
        "<parameter=filePath>\n/tmp/x.py\n</parameter>\n"
        "<parameter=count>\n75001\n</parameter>\n"
        "<parameter=ratio>\n3.0\n</parameter>\n"
        "<parameter=verbose>\ntrue\n</parameter>\n"
        "<parameter=maybe>\nnull\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    result = parser.parse_non_stream(text)
    assert len(result.calls) == 1
    # NB: under an integer-or-null union the checkpoint infers "integer" (first
    # non-null) and keeps "null" raw -- only an untyped or null-typed param
    # decodes to None. This matches qwen4_detector._decode_value exactly.
    assert json.loads(result.calls[0].parameters) == {
        "filePath": "/tmp/x.py",
        "count": 75001,
        "ratio": 3.0,
        "verbose": True,
        "maybe": "null",
    }


def test_qwen4_stream_matches_non_stream():
    parser = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="qwen4")
    reference = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="qwen4")
    text = "Let me check the files. " + QWEN4_BLOCK
    expected = reference.parse_non_stream(text)
    chunks = [text[i : i + 5] for i in range(0, len(text), 5)]
    streamed = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="qwen4")
    texts, calls = _feed(streamed, chunks)
    assert "".join(texts) + streamed.finish_stream() == expected.normal_text
    named = [c for c in calls if c.name]
    assert [c.name for c in named] == [c.name for c in expected.calls]
    joined = "".join(c.parameters for c in calls if c.name is None)
    assert json.loads(joined or "{}") == json.loads(expected.calls[0].parameters)


def _load_reference_qwen4_detector(ref_dir: str):
    """Import the checkpoint's own ``qwen4_detector.py`` with stub sglang modules.

    The reference imports only sglang's detector base and result types; the stub
    provides the same container shapes so the checkpoint's parsing logic runs
    unmodified. Used as the independent reference for parity tests.
    """
    import importlib.util
    import sys
    import types
    from dataclasses import dataclass, field

    for name in ("sglang", "sglang.srt", "sglang.srt.function_call"):
        sys.modules.setdefault(name, types.ModuleType(name))

    @dataclass
    class StreamingParseResult:
        normal_text: str = ""
        calls: list = field(default_factory=list)

    @dataclass
    class ToolCallItem:
        tool_index: int
        name: str | None = None
        parameters: str = ""

    class BaseFormatDetector:
        def __init__(self):
            self._buffer = ""
            self.current_tool_id = -1
            self.prev_tool_call_arr = []
            self.streamed_args_for_tool = []

    base_mod = types.ModuleType("sglang.srt.function_call.base_format_detector")
    base_mod.BaseFormatDetector = BaseFormatDetector
    core_mod = types.ModuleType("sglang.srt.function_call.core_types")
    core_mod.StreamingParseResult = StreamingParseResult
    core_mod.ToolCallItem = ToolCallItem
    sys.modules["sglang.srt.function_call.base_format_detector"] = base_mod
    sys.modules["sglang.srt.function_call.core_types"] = core_mod

    import os

    path = os.path.join(ref_dir, "qwen4_detector.py")
    spec = importlib.util.spec_from_file_location("qwen4_reference_detector", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


QWEN4_PARITY_CASES = [
    "Let me check the files. " + QWEN4_BLOCK,
    "<tool_call>\n<function=read>\n<parameter=filePath>\n/tmp/x.py\n</parameter>\n"
    "<parameter=count>\n75001\n</parameter>\n</function>\n</tool_call>",
    "prefix <tool_call>\n<function=read>\n<parameter=filePath>\nnull\n</parameter>\n</function>\n</tool_call>",
    "no calls here, just <function=read> text",
    "two calls <tool_call>\n<function=read>\n<parameter=filePath>\na\n</parameter>\n</function>\n</tool_call>"
    " middle <tool_call>\n<function=read>\n<parameter=filePath>\nb\n</parameter>\n</function>\n</tool_call>",
]


@pytest.mark.needs_weights
def test_qwen4_parser_matches_checkpoint_detector():
    """Parity against the checkpoint's own detector outputs (independent reference).

    Needs ``FREETOKEN_QWEN4_REF`` pointing at a Qwen4 checkpoint directory
    (contains ``qwen4_detector.py``), e.g. a local clone of Qwen/Qwen4-35B-A3B.
    """
    import os

    ref_dir = os.environ.get("FREETOKEN_QWEN4_REF")
    if not ref_dir:
        pytest.skip("set FREETOKEN_QWEN4_REF to a Qwen4 checkpoint dir")
    ref = _load_reference_qwen4_detector(ref_dir)
    tools = [
        {"type": "function", "function": {"name": "read", "parameters": {
            "type": "object", "properties": {
                "filePath": {"type": "string"}, "count": {"type": "integer"}}}}}
    ]
    for text in QWEN4_PARITY_CASES:
        ours = FunctionCallParser(tools, tool_call_parser="qwen4").parse_non_stream(text)
        theirs = ref.Qwen4Detector().detect_and_parse(text, tools)
        assert ours.normal_text == theirs.normal_text, text
        assert [(c.name, json.loads(c.parameters)) for c in ours.calls] == [
            (c.name, json.loads(c.parameters)) for c in theirs.calls
        ], text
