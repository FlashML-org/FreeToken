from __future__ import annotations

from types import SimpleNamespace

import pytest

from freetoken.server.reasoning_parser import ReasoningParser
from freetoken.server.generation import GenSpec, _make_reasoning_parser


def _stream(parser: ReasoningParser, chunks):
    reasoning, content = "", ""
    for chunk in chunks:
        r, c = parser.parse_stream_chunk(chunk)
        reasoning += r
        content += c
    fr, fc = parser.flush()
    reasoning += fr
    content += fc
    return reasoning, content


@pytest.mark.parametrize("kwargs", [{}, {"enable_thinking": True}, {"enable_thinking": False}])
@pytest.mark.parametrize("tools", [None, [{"type": "function", "function": {"name": "read"}}]])
@pytest.mark.parametrize("family", ["flint", "ricursive"])
def test_streaming_opens_reasoning_only_on_a_think_tag(kwargs, tools, family):
    spec = GenSpec(messages=[], sampling_params=SimpleNamespace(), chat_template_kwargs=kwargs, template_tools=tools)
    state = SimpleNamespace(config=SimpleNamespace(reasoning_parser=family))
    thought = "The literal <tool_call> here is a quotation."
    text = f"<think>{thought}</think>42"
    for size in (1, 3, 7, len(text)):
        parser = _make_reasoning_parser(spec, state)
        assert _stream(parser, [text[i:i+size] for i in range(0, len(text), size)]) == (thought, "42")
    parser = _make_reasoning_parser(spec, state)
    assert _stream(parser, ["A direct ", "answer."]) == ("", "A direct answer.")
    assert _make_reasoning_parser(spec, state).parse_non_stream("A direct answer.") == ("", "A direct answer.")


# --------------------------------------------------------------- gpt-oss harmony
ANALYSIS_FINAL = (
    "<|channel|>analysis<|message|>The user says hi. Greet back.<|end|>"
    "<|start|>assistant<|channel|>final<|message|>Hello! How can I help you today?"
)


def test_harmony_non_stream_splits_analysis_and_final():
    parser = ReasoningParser("gpt_oss")
    reasoning, content = parser.parse_non_stream(ANALYSIS_FINAL)
    assert reasoning == "The user says hi. Greet back."
    assert content == "Hello! How can I help you today?"
    assert "<|channel|>" not in content


def test_harmony_non_stream_analysis_only():
    parser = ReasoningParser("gpt_oss")
    reasoning, content = parser.parse_non_stream(
        "<|channel|>analysis<|message|>still thinking"
    )
    assert reasoning == "still thinking"
    assert content == ""


def test_harmony_non_stream_final_only():
    parser = ReasoningParser("gpt_oss")
    reasoning, content = parser.parse_non_stream(
        "<|channel|>final<|message|>Just the answer.<|return|>"
    )
    assert reasoning == ""
    assert content == "Just the answer."


def test_harmony_non_stream_preserves_commentary_tool_block_verbatim():
    text = (
        "<|channel|>analysis<|message|>need weather<|end|>"
        '<|start|>assistant<|channel|>commentary to=functions.get_weather '
        '<|message|>{"city":"Paris"}<|call|>'
    )
    parser = ReasoningParser("gpt_oss")
    reasoning, content = parser.parse_non_stream(text)
    assert reasoning == "need weather"
    # The whole commentary block (markers included) survives for the tool parser.
    assert content.startswith("<|channel|>commentary to=functions.get_weather")
    assert '{"city":"Paris"}' in content
    # The closing marker must be present verbatim so the tool parser sees it.
    assert content.endswith("<|call|>")


def test_harmony_non_stream_passthrough_when_no_channels():
    parser = ReasoningParser("gpt_oss")
    reasoning, content = parser.parse_non_stream("plain text, no channels")
    assert reasoning == ""
    assert content == "plain text, no channels"


def test_harmony_streaming_splits_marker_across_chunks():
    parser = ReasoningParser("gpt_oss")
    # Deliberately split inside the markers and bodies.
    chunks = [
        "<|chan",
        "nel|>analysis<|mess",
        "age|>think a<|e",
        "nd|><|start|>assistant<|channel|>fin",
        "al<|message|>Ans",
        "wer.",
    ]
    reasoning, content = _stream(parser, chunks)
    assert reasoning == "think a"
    assert content == "Answer."


# ---------------------------------------------------------------- think family
import pytest


@pytest.mark.parametrize("name", ["qwen3", "glm", "minimax"])
def test_think_non_stream_splits_reasoning(name):
    parser = ReasoningParser(name, force_reasoning=False)
    reasoning, content = parser.parse_non_stream("<think>weigh options</think>final answer")
    assert reasoning == "weigh options"
    assert content == "final answer"


@pytest.mark.parametrize("name", ["qwen3", "glm", "minimax"])
def test_think_implicit_only_closing_tag(name):
    # Implicit-think: template injected the opening <think>; output starts inside.
    parser = ReasoningParser(name, force_reasoning=True)
    reasoning, content = parser.parse_non_stream("reasoning here</think>the answer")
    assert reasoning == "reasoning here"
    assert content == "the answer"


@pytest.mark.parametrize("name", ["qwen3", "glm", "minimax"])
def test_think_no_reasoning_passthrough(name):
    parser = ReasoningParser(name, force_reasoning=False)
    reasoning, content = parser.parse_non_stream("just an answer")
    assert reasoning == ""
    assert content == "just an answer"


def test_qwen3_missing_think_closer_preserves_tool_block_for_tool_parser():
    parser = ReasoningParser("qwen3", force_reasoning=True)
    text = "I need a shell.<tool_call><function=run_command></function></tool_call>"
    reasoning, content = parser.parse_non_stream(text)
    assert reasoning == "I need a shell."
    assert content == "<tool_call><function=run_command></function></tool_call>"


def test_qwen3_closed_reasoning_keeps_literal_tool_marker_in_reasoning():
    parser = ReasoningParser("qwen3", force_reasoning=True)
    text = "Mention <tool_call> only as documentation.</think>Visible answer"
    reasoning, content = parser.parse_non_stream(text)
    assert reasoning == "Mention <tool_call> only as documentation."
    assert content == "Visible answer"


# ----------------------------------------------------------------------- qwen4
def test_qwen4_splits_explicit_think_block():
    parser = ReasoningParser("qwen4", force_reasoning=True)
    reasoning, content = parser.parse_non_stream("<think>Let me think.</think>The answer.")
    assert reasoning == "Let me think."
    assert content == "The answer."


def test_qwen4_thinking_off_leaves_the_whole_answer_as_content():
    # Thinking off pre-closes <think> in the prompt, so the model emits no think
    # tags at all; without force nothing may be mislabeled as reasoning.
    parser = ReasoningParser("qwen4", force_reasoning=False)
    assert parser.parse_non_stream("Just the answer.") == ("", "Just the answer.")


def test_qwen4_missing_think_closer_keeps_tool_markup_in_reasoning():
    # Strict protocol, the opposite of qwen3's recovery: without </think> the
    # tool block never reaches the tool-call parser.
    parser = ReasoningParser("qwen4", force_reasoning=True)
    text = "I need a shell.<tool_call>\n<function=run_command>\n</function>\n</tool_call>"
    reasoning, content = parser.parse_non_stream(text)
    assert content == ""
    assert "<tool_call>" in reasoning


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"enable_thinking": True},
        {"reasoning_effort": "high"},
        {"enable_thinking": True, "reasoning_effort": "low"},
    ],
)
def test_qwen4_force_reasoning_matches_thinking_on_prompt(kwargs):
    spec = GenSpec(messages=[], sampling_params=SimpleNamespace(), chat_template_kwargs=kwargs, template_tools=None)
    state = SimpleNamespace(config=SimpleNamespace(reasoning_parser="qwen4"))
    assert _make_reasoning_parser(spec, state).detector._in_reasoning is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enable_thinking": False},
        {"reasoning_effort": "off"},
        {"reasoning_effort": "none"},
        {"enable_thinking": False, "reasoning_effort": "off"},
    ],
)
def test_qwen4_force_reasoning_matches_thinking_off_prompt(kwargs):
    spec = GenSpec(messages=[], sampling_params=SimpleNamespace(), chat_template_kwargs=kwargs, template_tools=None)
    state = SimpleNamespace(config=SimpleNamespace(reasoning_parser="qwen4"))
    assert _make_reasoning_parser(spec, state).detector._in_reasoning is False


# ----------------------------------------------------------------------- gemma
def test_gemma_thought_split():
    parser = ReasoningParser("gemma4", force_reasoning=True)
    reasoning, content = parser.parse_non_stream("my private thought<channel|>visible answer")
    assert reasoning == "my private thought"
    assert content == "visible answer"


# ------------------------------------------------------- build_reasoning_parser
from types import SimpleNamespace

from freetoken.server.reasoning_parser import build_reasoning_parser


def test_build_reasoning_parser_returns_none_when_unset():
    assert build_reasoning_parser(SimpleNamespace(reasoning_parser=None), True) is None


def test_build_reasoning_parser_builds_named_parser():
    parser = build_reasoning_parser(SimpleNamespace(reasoning_parser="gpt_oss"), False)
    assert parser is not None
    reasoning, content = parser.parse_non_stream(ANALYSIS_FINAL)
    assert reasoning == "The user says hi. Greet back."
