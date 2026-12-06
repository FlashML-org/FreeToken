"""Unit tests for the reasoning-effort dialect layer (tokenizer/effort.py)."""
from __future__ import annotations

import pytest

from freetoken.core import SamplingParams
from freetoken.message import TokenizeMsg
from freetoken.tokenizer.effort import (
    EFFORT_SCALE,
    EffortProfile,
    KNOWN_REASONING_EFFORTS,
    effective_efforts,
    probe_effort_profile,
    probe_thinking_profile,
    quantize_effort,
    thinking_off_kwargs,
)
from freetoken.tokenizer.tokenize import TokenizeManager

QWEN38 = EffortProfile(
    supported=frozenset({"xhigh", "medium", "low"}), default="xhigh", consumes_effort=True
)
DSV4_OFFICIAL = EffortProfile(
    supported=frozenset({"low", "high", "max"}), default="low", consumes_effort=True
)
IGNORES = EffortProfile(supported=frozenset(KNOWN_REASONING_EFFORTS), default=None, consumes_effort=False)


def test_in_vocabulary_values_pass_through():
    for name in ("xhigh", "medium", "low"):
        assert quantize_effort(name, QWEN38) == name
    for name in ("low", "high", "max"):
        assert quantize_effort(name, DSV4_OFFICIAL) == name


def test_deepseek_dialect_high_lands_on_qwen_xhigh():
    # high (0.9) is nearer xhigh (0.99) than medium (0.7)
    assert quantize_effort("high", QWEN38) == "xhigh"


def test_openai_dialect_medium_drops_to_the_dsv4_default():
    # medium (0.7) is 0.2 from the nearest gear -- beyond the quantize
    # threshold, so nothing is sent and the encoder default (low) applies;
    # anything else would silently escalate OpenAI-default traffic to the
    # encoder's absolute-maximum "high" prompt. Matches vLLM's DSV4 mapping.
    assert quantize_effort("medium", DSV4_OFFICIAL) is None


def test_xhigh_lands_on_dsv4_high_never_max():
    # "max" is an extreme opt-in gear, reachable only by its own name
    # (vLLM's DSV4 rule) -- rounding must not enter it.
    assert quantize_effort("xhigh", DSV4_OFFICIAL) == "high"


def test_max_lands_on_qwen_xhigh():
    assert quantize_effort("max", QWEN38) == "xhigh"


def test_far_values_drop_instead_of_rounding():
    profile = EffortProfile(
        supported=frozenset({"low", "xhigh"}), default=None, consumes_effort=True
    )
    assert quantize_effort("minimal", profile) == "low"  # 0.1 away
    assert quantize_effort("medium", profile) is None  # 0.29 to the nearest gear


def test_unknown_and_non_string_values_drop_to_template_default():
    assert quantize_effort("banana", QWEN38) is None
    assert quantize_effort(3, QWEN38) is None
    assert quantize_effort(None, QWEN38) is None


def test_effort_ignoring_template_sends_nothing():
    assert quantize_effort("high", IGNORES) is None
    assert quantize_effort("xhigh", IGNORES) is None


# --------------------------------------------------------------------------- #
# Probe tests: fake render callables standing in for real templates/encoders.
# --------------------------------------------------------------------------- #
def _qwen38_render(kwargs, tools):
    # Validates unconditionally (enable_thinking undefined counts as on) and
    # renders a distinct effort preamble per gear, default xhigh.
    effort = kwargs.get("reasoning_effort", "xhigh")
    if effort not in ("xhigh", "medium", "low"):
        raise ValueError(f"Unexpected reasoning effort {effort}")
    preamble = {"xhigh": "think hard", "medium": "", "low": "think briefly"}[effort]
    return f"{preamble}|tools={bool(tools)}"


def test_probe_learns_the_qwen38_vocabulary():
    profile = probe_effort_profile(_qwen38_render)
    assert profile.supported == frozenset({"xhigh", "medium", "low"})
    assert profile.default == "xhigh"
    assert profile.consumes_effort
    assert profile.validates  # rejections observed -> the vocabulary is real


def _dsv4_render(kwargs, tools):
    # Grades effort only in thinking mode (tools force it); asserts on unknown
    # values there; "low" renders the empty preamble, matching the default.
    effort = kwargs.get("reasoning_effort") or "low"
    if not tools:
        return "chat prompt"
    assert effort in ("low", "high", "max"), f"Invalid reasoning effort: {effort}"
    preamble = {"low": "", "high": "absolute maximum", "max": "beyond maximum"}[effort]
    return f"{preamble}|thinking"


def test_probe_learns_the_dsv4_vocabulary_through_the_tools_round():
    profile = probe_effort_profile(_dsv4_render)
    assert profile.supported == frozenset({"low", "high", "max"})
    assert profile.default == "low"
    assert profile.consumes_effort
    assert profile.validates


def test_probe_marks_an_ignoring_template_as_not_consuming():
    profile = probe_effort_profile(lambda kwargs, tools: f"same|tools={bool(tools)}")
    assert not profile.consumes_effort
    assert not profile.validates
    assert profile.default is None


def test_probe_marks_an_interpolating_template_as_not_validating():
    # Grades effort (renders differ) but rejects nothing: consumes without a
    # trustworthy vocabulary.
    profile = probe_effort_profile(lambda kwargs, tools: f"p|{kwargs.get('reasoning_effort')}")
    assert profile.consumes_effort
    assert not profile.validates


def _inkling2_render(kwargs, tools):
    # Inkling 2's template: every known name maps onto a numeric level (default high, 0.9),
    # floats in [0, 0.99] pass through, any other string raises.
    levels = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
    effort = kwargs.get("reasoning_effort")
    if effort is None:
        effort = 0.9
    if isinstance(effort, str):
        if effort not in levels:
            raise ValueError(f"Unknown reasoning_effort: {effort}")
        effort = levels[effort]
    return f"Thinking effort level: {effort}|tools={bool(tools)}"


def test_probe_serves_every_gear_of_a_template_that_rejects_unknown_names():
    profile = probe_effort_profile(_inkling2_render)
    assert profile.validates
    for name in KNOWN_REASONING_EFFORTS:
        assert quantize_effort(name, profile) == name


def test_thinking_off_renders_the_none_gear_only_without_a_toggle():
    off = {"enable_thinking": False, "thinking_mode": "disabled"}
    inkling = probe_thinking_profile(_inkling2_render, probe_effort_profile(_inkling2_render))
    assert _inkling2_render(thinking_off_kwargs(off, inkling), None) == _inkling2_render({"reasoning_effort": 0.0}, None)

    def toggled(kwargs, tools):  # same gears, plus a thinking switch the template honors
        return f"{_inkling2_render(kwargs, tools)}|think={kwargs.get('enable_thinking', True)}"

    profile = probe_thinking_profile(toggled, probe_effort_profile(toggled))
    assert thinking_off_kwargs(off, profile) == off


class _Inkling2Tokenizer:
    chat_template = "inkling-shaped"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        return _inkling2_render(kwargs, kwargs.get("tools"))


def test_render_prompt_renders_thinking_off_as_the_none_gear():
    manager = TokenizeManager(_Inkling2Tokenizer())
    messages = [{"role": "user", "content": "hi"}]
    for kwargs in ({"enable_thinking": False}, {"enable_thinking": False, "reasoning_effort": None}):
        msg = TokenizeMsg(uid=0, text=messages, sampling_params=SamplingParams(), chat_template_kwargs=kwargs)
        assert manager.render_prompt(msg) == _inkling2_render({"reasoning_effort": 0.0}, None), kwargs


def test_probe_skips_rounds_whose_baseline_fails():
    def render(kwargs, tools):
        if tools:  # template rejects tools outright -- round is uninformative
            raise RuntimeError("no tools supported")
        return _qwen38_render(kwargs, tools)

    profile = probe_effort_profile(render)
    assert profile.supported == frozenset({"xhigh", "medium", "low"})
    assert profile.consumes_effort


def _numeric_render(kwargs, tools):
    if not tools and not kwargs.get("enable_thinking"):
        return "chat"
    effort = kwargs.get("reasoning_effort", "high")
    if isinstance(effort, str):
        effort = {"low": 50, "high": 75, "max": 100}[effort]
    if type(effort) is not int or not 1 <= effort <= 100:
        raise ValueError("invalid budget")
    return f"Reasoning Effort: {effort}"


def test_probe_preserves_validated_numeric_budgets():
    profile = probe_effort_profile(_numeric_render)
    assert profile.integer_range == (1, 100)
    assert profile.default == "high"
    for budget in range(1, 101):
        assert quantize_effort(budget, profile) == budget
    for bad in (0, 101, -1, True, False, 1.0, 1.5):
        with pytest.raises(ValueError, match="integer"):
            quantize_effort(bad, profile)


def test_numeric_capability_requires_validation_and_the_whole_range():
    assert probe_effort_profile(_dsv4_render).integer_range is None
    assert probe_effort_profile(lambda kw, tools: str(kw)).integer_range is None

    def holes(kwargs, tools):
        if kwargs.get("reasoning_effort") == 42:
            raise ValueError("unsupported")
        return _numeric_render(kwargs, tools)

    assert probe_effort_profile(holes).integer_range is None


# --------------------------------------------------------------------------- #
# Explicit "off" gear (Qwen4): validated templates that render it distinctly.
# --------------------------------------------------------------------------- #
def _qwen4_like_render(kwargs, tools):
    # Accepts only the checkpoint's vocabulary; "off" pre-closes the think block.
    effort = kwargs.get("reasoning_effort", "high")
    if effort not in ("xhigh", "high", "low", "off"):
        raise ValueError(f"Unexpected reasoning effort {effort}")
    if effort == "off":
        return "Reasoning effort is set to off.|think-closed"
    return f"Reasoning effort is set to {effort}.|think-open"


def test_probe_learns_an_explicit_off_gear():
    profile = probe_effort_profile(_qwen4_like_render)
    assert profile.validates
    assert profile.supported == frozenset({"xhigh", "high", "low"})
    assert profile.off_supported
    assert "off" in effective_efforts(profile)
    # "off" passes through; "none" is mapped to "off" by sanitize, never by quantize
    assert quantize_effort("off", profile) == "off"
    assert quantize_effort("none", profile) is None


def test_probe_ignores_off_for_non_validating_templates():
    # An interpolating template renders "off" distinctly but validates nothing:
    # preserving it would leak the literal string into the prompt.
    profile = probe_effort_profile(lambda kw, tools: f"effort={kw.get('reasoning_effort')}")
    assert not profile.validates
    assert not profile.off_supported
    assert "off" not in effective_efforts(profile)
    assert quantize_effort("off", profile) is None


class _Qwen4LikeTokenizer:
    chat_template = "qwen4-shaped"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        kwargs.pop("tools", None)
        return _qwen4_like_render(kwargs, kwargs.get("tools"))


def test_render_prompt_preserves_explicit_off_and_maps_none_to_off():
    manager = TokenizeManager(_Qwen4LikeTokenizer())
    messages = [{"role": "user", "content": "hi"}]
    want = _qwen4_like_render({"reasoning_effort": "off"}, None)
    for kwargs in ({"reasoning_effort": "off"}, {"reasoning_effort": "none"}, {"reasoning_effort": "Off"}):
        msg = TokenizeMsg(uid=0, text=messages, sampling_params=SamplingParams(), chat_template_kwargs=kwargs)
        assert manager.render_prompt(msg) == want, kwargs


def test_render_prompt_drops_off_without_an_off_gear():
    manager = TokenizeManager(_Inkling2Tokenizer())
    msg = TokenizeMsg(uid=0, text=[{"role": "user", "content": "hi"}], sampling_params=SamplingParams(),
                      chat_template_kwargs={"reasoning_effort": "off"})
    # unchanged behavior: no off gear, so the request renders the template default
    assert manager.render_prompt(msg) == _inkling2_render({}, None)
